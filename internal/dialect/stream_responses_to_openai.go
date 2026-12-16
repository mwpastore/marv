package dialect

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"time"
)

// responsesToOpenAIStream translates a Responses API event stream into Chat Completions
// chunks.
type responsesToOpenAIStream struct {
	responseModel string
	includeUsage  bool
	refusalAsText bool // see responsesToOpenAIResponse

	id      string
	model   string
	created int64

	sentRole  bool
	finished  bool
	wroteText bool // some message text was sent
	newText   bool // a later message started: separate its text from what was sent

	tools map[int]*responsesStreamTool // by output_index
	usage *openAIUsage
}

type responsesStreamTool struct {
	index    int // tool_calls index: output_index also counts reasoning and messages
	sentArgs bool
}

func newResponsesToOpenAIStream(responseModel string, includeUsage, refusalAsText bool) *responsesToOpenAIStream {
	return &responsesToOpenAIStream{
		responseModel: responseModel,
		includeUsage:  includeUsage,
		refusalAsText: refusalAsText,
		created:       time.Now().Unix(),
		tools:         map[int]*responsesStreamTool{},
	}
}

func (s *responsesToOpenAIStream) Feed(_ string, data []byte) ([][]byte, bool, error) {
	trimmed := bytes.TrimSpace(data)
	if s.finished || len(trimmed) == 0 || bytes.Equal(trimmed, []byte("[DONE]")) {
		return nil, false, nil
	}
	var ev struct {
		Type        string               `json:"type"`
		OutputIndex int                  `json:"output_index"`
		Delta       string               `json:"delta"`
		Arguments   string               `json:"arguments"`
		Item        *responsesOutputItem `json:"item"`
		Response    *responsesResponse   `json:"response"`
		// The `error` event carries its fields at the top level.
		Code    string `json:"code"`
		Message string `json:"message"`
	}
	if err := json.Unmarshal(trimmed, &ev); err != nil {
		return nil, false, fmt.Errorf("decode responses SSE event: %w", err)
	}
	if r := ev.Response; r != nil {
		if r.ID != "" {
			s.id = r.ID
		}
		if r.Model != "" {
			s.model = r.Model
		}
		if r.CreatedAt > 0 {
			s.created = int64(r.CreatedAt)
		}
		if r.Usage != nil {
			s.usage = r.Usage.toOpenAI()
		}
	}

	switch ev.Type {
	case "response.output_item.added":
		// The model has started, so the answer can be committed. Earlier events
		// (response.created, response.in_progress) arrive before it does any work. Only a
		// tool call is content by itself: reasoning and messages start empty.
		frames := s.role()
		if ev.Item == nil {
			return frames, false, nil
		}
		switch ev.Item.Type {
		case "message":
			s.newText = s.wroteText
		case "function_call":
			t := &responsesStreamTool{index: len(s.tools), sentArgs: ev.Item.Arguments != ""}
			s.tools[ev.OutputIndex] = t
			frames = append(frames, s.chunk(map[string]any{"tool_calls": []openAIToolCall{{
				Index:    &t.index,
				ID:       ev.Item.CallID,
				Type:     "function",
				Function: openAIFunctionCall{Name: ev.Item.Name, Arguments: ev.Item.Arguments},
			}}}, nil))
			return frames, true, nil
		}
		return frames, false, nil

	case "response.output_text.delta", "response.refusal.delta":
		if ev.Delta == "" {
			return nil, false, nil
		}
		frames := s.role()
		if ev.Type == "response.refusal.delta" && !s.refusalAsText {
			return append(frames, s.chunk(map[string]any{"refusal": ev.Delta}, nil)), true, nil
		}
		text := ev.Delta
		if s.newText {
			text, s.newText = messageSeparator+text, false
		}
		s.wroteText = true
		return append(frames, s.chunk(map[string]any{"content": text}, nil)), true, nil

	case "response.function_call_arguments.delta":
		return s.arguments(ev.OutputIndex, ev.Delta, true)
	case "response.function_call_arguments.done":
		return s.arguments(ev.OutputIndex, ev.Arguments, false)
	case "response.output_item.done":
		if ev.Item != nil && ev.Item.Type == "function_call" {
			return s.arguments(ev.OutputIndex, ev.Item.Arguments, false)
		}
		return nil, false, nil

	case "response.completed", "response.incomplete", "response.failed", "response.cancelled":
		r := ev.Response
		if r == nil {
			r = &responsesResponse{}
		}
		// The event decides, whatever status its response object carries.
		r.Status = ev.Type[len("response."):]
		if f := r.failure(); f != nil {
			return s.fail(f)
		}
		return s.finish(r.finishReason(len(s.tools) > 0)), false, nil

	case "error":
		f := &UpstreamError{Type: ev.Code, Message: ev.Message}
		if f.Type == "" {
			f.Type = "api_error"
		}
		if f.Message == "" {
			f.Message = "the upstream reported an error"
		}
		return s.fail(f)
	}
	return nil, false, nil
}

// arguments sends tool-call arguments. The .done events repeat the whole string, so they
// count only for a call whose arguments were never sent as deltas.
func (s *responsesToOpenAIStream) arguments(outputIndex int, args string, isDelta bool) ([][]byte, bool, error) {
	t := s.tools[outputIndex]
	if t == nil {
		return nil, false, fmt.Errorf("responses SSE: arguments for unknown output item %d", outputIndex)
	}
	if args == "" || (!isDelta && t.sentArgs) {
		return nil, false, nil
	}
	t.sentArgs = true
	return [][]byte{s.chunk(map[string]any{"tool_calls": []openAIToolCall{{
		Index: &t.index, Function: openAIFunctionCall{Arguments: args},
	}}}, nil)}, true, nil
}

func (s *responsesToOpenAIStream) role() [][]byte {
	if s.sentRole {
		return nil
	}
	s.sentRole = true
	return [][]byte{s.chunk(map[string]any{"role": "assistant"}, nil)}
}

func (s *responsesToOpenAIStream) finish(reason string) [][]byte {
	s.finished = true
	frames := append(s.role(), s.chunk(map[string]any{}, &reason))
	if s.includeUsage && s.usage != nil {
		frames = append(frames, formatOpenAISSE(s.envelope([]any{}, s.usage)))
	}
	return append(frames, []byte("data: [DONE]\n\n"))
}

func (s *responsesToOpenAIStream) fail(e *UpstreamError) ([][]byte, bool, error) {
	s.finished = true
	return openAIErrorFrames(e.Type, e.Message), false, e
}

func (s *responsesToOpenAIStream) Finish() ([][]byte, error) {
	if s.finished || !s.sentRole {
		return nil, nil
	}
	s.finished = true
	return openAIErrorFrames("api_error", "upstream stream ended before completion"), ErrStreamTruncated
}

func (s *responsesToOpenAIStream) Usage() (int, int, bool) {
	if s.usage == nil {
		return 0, 0, false
	}
	return s.usage.PromptTokens, s.usage.CompletionTokens, true
}

func (s *responsesToOpenAIStream) chunk(delta map[string]any, finishReason *string) []byte {
	return formatOpenAISSE(s.envelope([]any{map[string]any{
		"index": 0, "delta": delta, "finish_reason": finishReason,
	}}, nil))
}

func (s *responsesToOpenAIStream) envelope(choices []any, usage *openAIUsage) map[string]any {
	model := s.responseModel
	if model == "" {
		model = s.model
	}
	out := map[string]any{
		"id": s.id, "object": "chat.completion.chunk", "created": s.created, "model": model, "choices": choices,
	}
	if usage != nil {
		out["usage"] = usage
	}
	return out
}

// responsesToAnthropicStream composes responsesToOpenAIStream with the Chat Completions to
// Messages translator.
type responsesToAnthropicStream struct {
	chat *responsesToOpenAIStream
	msgs *openAIToAnthropicStream
}

func newResponsesToAnthropicStream(responseModel string) *responsesToAnthropicStream {
	return &responsesToAnthropicStream{
		chat: newResponsesToOpenAIStream(responseModel, true, true),
		msgs: newOpenAIToAnthropicStream(responseModel),
	}
}

func (s *responsesToAnthropicStream) Feed(eventName string, data []byte) ([][]byte, bool, error) {
	chunks, hasContent, err := s.chat.Feed(eventName, data)
	frames, convErr := s.convert(chunks)
	if err == nil {
		err = convErr
	}
	return frames, hasContent, err
}

// convert feeds Chat Completions frames through the Messages translator. An error frame
// comes back as an Anthropic error event plus an *UpstreamError.
func (s *responsesToAnthropicStream) convert(chunks [][]byte) ([][]byte, error) {
	var out [][]byte
	for _, c := range chunks {
		frames, _, err := s.msgs.Feed("", bytes.TrimPrefix(bytes.TrimSpace(c), []byte("data:")))
		out = append(out, frames...)
		if err != nil {
			return out, err
		}
	}
	return out, nil
}

func (s *responsesToAnthropicStream) Finish() ([][]byte, error) {
	chunks, err := s.chat.Finish()
	frames, convErr := s.convert(chunks)
	if err != nil {
		return frames, err
	}
	if convErr != nil && !errors.Is(convErr, ErrStreamTruncated) {
		return frames, convErr
	}
	return frames, nil
}

func (s *responsesToAnthropicStream) Usage() (int, int, bool) { return s.chat.Usage() }
