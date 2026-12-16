package dialect

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"strings"
)

// This file and stream_responses_to_openai.go let Chat Completions clients (and, through
// the Messages and TypeSafe translators, those clients too) use a model that is reached
// through the OpenAI Responses API: capabilities.chat_completions: false. The opposite
// direction does not exist: a /v1/responses client's request is relayed, never translated.

// minResponsesOutputTokens is the smallest max_output_tokens the Responses API accepts.
const minResponsesOutputTokens = 16

// maxResponsesID is the longest call_id and the longest user the Responses API accepts.
const maxResponsesID = 64

type responsesRequestOut struct {
	Model                string            `json:"model"`
	Input                []responsesItem   `json:"input"`
	Store                bool              `json:"store"` // always false, and always sent: the API's default is true
	Stream               bool              `json:"stream,omitempty"`
	StreamOptions        map[string]bool   `json:"stream_options,omitempty"`
	MaxOutputTokens      int               `json:"max_output_tokens,omitempty"`
	Temperature          *float64          `json:"temperature,omitempty"`
	TopP                 *float64          `json:"top_p,omitempty"`
	Tools                []responsesTool   `json:"tools,omitempty"`
	ToolChoice           any               `json:"tool_choice,omitempty"`
	ParallelToolCalls    *bool             `json:"parallel_tool_calls,omitempty"`
	Reasoning            map[string]string `json:"reasoning,omitempty"`
	Text                 map[string]any    `json:"text,omitempty"`
	User                 json.RawMessage   `json:"user,omitempty"`
	SafetyIdentifier     json.RawMessage   `json:"safety_identifier,omitempty"`
	PromptCacheKey       json.RawMessage   `json:"prompt_cache_key,omitempty"`
	PromptCacheRetention json.RawMessage   `json:"prompt_cache_retention,omitempty"`
	ServiceTier          json.RawMessage   `json:"service_tier,omitempty"`
	Metadata             json.RawMessage   `json:"metadata,omitempty"`

	// There is no include: reasoning.encrypted_content. OpenAI returns it without being
	// asked when store is false, and asking a model that does not reason is a 400.
}

// responsesItem is one input item: a message, a function_call, a function_call_output or
// the reasoning of an earlier turn.
// Items carry no IDs: with store: false there is nothing stored for an ID to name.
type responsesItem struct {
	Type      string `json:"type"`
	Role      string `json:"role,omitempty"`
	Content   any    `json:"content,omitempty"` // string or []responsesPart
	CallID    string `json:"call_id,omitempty"`
	Name      string `json:"name,omitempty"`
	Arguments string `json:"arguments,omitempty"`
	Output    any    `json:"output,omitempty"` // string or []responsesPart

	// A reasoning item. Its summary is required, and empty when sent back.
	EncryptedContent string    `json:"encrypted_content,omitempty"`
	Summary          *[]string `json:"summary,omitempty"`
}

type responsesPart struct {
	Type     string `json:"type"`
	Text     string `json:"text,omitempty"`
	Refusal  string `json:"refusal,omitempty"`
	ImageURL string `json:"image_url,omitempty"`
	Detail   string `json:"detail,omitempty"`
	FileID   string `json:"file_id,omitempty"`
	FileData string `json:"file_data,omitempty"`
	Filename string `json:"filename,omitempty"`
}

type responsesTool struct {
	Type        string          `json:"type"`
	Name        string          `json:"name"`
	Description string          `json:"description,omitempty"`
	Parameters  json.RawMessage `json:"parameters"`
	Strict      bool            `json:"strict"` // always sent: unset means false for Chat Completions but true here
}

// openAIRequestExtras are the Chat Completions fields only this translator reads.
type openAIRequestExtras struct {
	N                    *int            `json:"n"`
	Audio                json.RawMessage `json:"audio"`
	Modalities           []string        `json:"modalities"`
	Logprobs             *bool           `json:"logprobs"`
	TopLogprobs          *int            `json:"top_logprobs"`
	WebSearchOptions     json.RawMessage `json:"web_search_options"`
	Seed                 json.RawMessage `json:"seed"`
	PresencePenalty      *float64        `json:"presence_penalty"`
	FrequencyPenalty     *float64        `json:"frequency_penalty"`
	LogitBias            json.RawMessage `json:"logit_bias"`
	Prediction           json.RawMessage `json:"prediction"`
	Verbosity            string          `json:"verbosity"`
	User                 json.RawMessage `json:"user"`
	SafetyIdentifier     json.RawMessage `json:"safety_identifier"`
	PromptCacheKey       json.RawMessage `json:"prompt_cache_key"`
	PromptCacheRetention json.RawMessage `json:"prompt_cache_retention"`
	ServiceTier          json.RawMessage `json:"service_tier"`
	Metadata             json.RawMessage `json:"metadata"`
}

// refused returns the first requested feature that the Responses API lacks and that the
// client would notice missing from the answer, or "".
func (x *openAIRequestExtras) refused(stop []string) string {
	switch {
	case x.N != nil && *x.N > 1:
		return "n greater than 1"
	case len(stop) > 0:
		return "stop sequences"
	case jsonSet(x.Audio):
		return "audio output"
	case x.Logprobs != nil && *x.Logprobs, x.TopLogprobs != nil && *x.TopLogprobs > 0:
		return "logprobs"
	case jsonSet(x.WebSearchOptions):
		return "web_search_options"
	}
	for _, m := range x.Modalities {
		if m != "text" {
			return featureName(m) + " output"
		}
	}
	return ""
}

// dropped returns the requested tuning hints the Responses API does not take. Losing one
// changes how an answer is sampled, not what the client gets back.
func (x *openAIRequestExtras) dropped() []string {
	var out []string
	for _, f := range []struct {
		name string
		set  bool
	}{
		{"seed", jsonSet(x.Seed)},
		{"presence_penalty", x.PresencePenalty != nil && *x.PresencePenalty != 0},
		{"frequency_penalty", x.FrequencyPenalty != nil && *x.FrequencyPenalty != 0},
		{"logit_bias", jsonSet(x.LogitBias) && !bytes.Equal(bytes.TrimSpace(x.LogitBias), []byte("{}"))},
		{"prediction", jsonSet(x.Prediction)},
	} {
		if f.set {
			out = append(out, f.name)
		}
	}
	return out
}

// jsonSet reports whether a raw JSON field is present and not null.
func jsonSet(raw json.RawMessage) bool {
	t := bytes.TrimSpace(raw)
	return len(t) > 0 && !bytes.Equal(t, []byte("null"))
}

// openAIToResponsesRequest translates a Chat Completions request into a stateless
// (store: false) Responses API request.
func openAIToResponsesRequest(body []byte, upstreamModel string, opts *RequestOptions) ([]byte, error) {
	opts = opts.orEmpty()
	var in openAIRequest
	var extra openAIRequestExtras
	if err := json.Unmarshal(body, &in); err != nil {
		return nil, fmt.Errorf("decode openai request: %w", err)
	}
	if err := json.Unmarshal(body, &extra); err != nil {
		return nil, fmt.Errorf("decode openai request: %w", err)
	}
	if f := extra.refused(parseOpenAIStop(in.Stop)); f != "" {
		return nil, untranslatable("%s is not supported by the Responses API this model is served through", f)
	}
	if len(in.Functions) > 0 || jsonSet(in.FunctionCall) {
		return nil, untranslatable("the legacy functions and function_call fields have no Responses API equivalent; use tools")
	}
	if names := extra.dropped(); len(names) > 0 && opts.OnDroppedParams != nil {
		opts.OnDroppedParams(names)
	}

	out := responsesRequestOut{
		Model:                upstreamModel,
		Stream:               in.Stream,
		ParallelToolCalls:    in.ParallelToolCalls,
		User:                 responsesUser(extra.User),
		SafetyIdentifier:     extra.SafetyIdentifier,
		PromptCacheKey:       extra.PromptCacheKey,
		PromptCacheRetention: extra.PromptCacheRetention,
		ServiceTier:          extra.ServiceTier,
		Metadata:             extra.Metadata,
	}
	if in.Stream {
		// Padding against traffic analysis, which marv would only throw away.
		out.StreamOptions = map[string]bool{"include_obfuscation": false}
	}

	out.MaxOutputTokens = parseTolerantPositiveInt(in.MaxCompletionTokens)
	if out.MaxOutputTokens <= 0 {
		out.MaxOutputTokens = parseTolerantPositiveInt(in.MaxTokens)
	}
	if out.MaxOutputTokens > 0 {
		out.MaxOutputTokens = max(out.MaxOutputTokens, minResponsesOutputTokens)
	}

	// Reasoning models reject top_p even at its default, so a default is left out.
	if opts.SamplingParams == nil || *opts.SamplingParams {
		if in.Temperature != nil && *in.Temperature != 1 {
			out.Temperature = in.Temperature
		}
		if in.TopP != nil && *in.TopP != 1 {
			out.TopP = in.TopP
		}
	}

	if opts.Reasoning == nil || *opts.Reasoning {
		effort := strings.ToLower(strings.TrimSpace(in.ReasoningEffort))
		if effort == "" && in.Reasoning != nil {
			effort = strings.ToLower(strings.TrimSpace(in.Reasoning.Effort))
		}
		// Only a declared level set constrains the level: the client chose it for an
		// OpenAI model, so without one the upstream decides, as on passthrough.
		if len(opts.ThinkingLevels) > 0 {
			effort = mapThinkingLevel(opts, effort, nil)
		}
		reasoning := map[string]string{}
		if effort != "" {
			reasoning["effort"] = effort
		}
		if in.Reasoning != nil && in.Reasoning.Summary != "" && opts.ReasoningCarrier.usesBlocks() {
			reasoning["summary"] = in.Reasoning.Summary
		}
		if len(reasoning) > 0 {
			out.Reasoning = reasoning
		}
	}

	var err error
	if out.Text, err = responsesTextConfig(in.ResponseFormat, extra.Verbosity); err != nil {
		return nil, err
	}

	for _, t := range in.Tools {
		if t.Type != "" && t.Type != "function" {
			return nil, untranslatable("tool type %s cannot be translated to the Responses API", featureName(t.Type))
		}
		out.Tools = append(out.Tools, responsesTool{
			Type:        "function",
			Name:        t.Function.Name,
			Description: t.Function.Description,
			Parameters:  normalizeJSONObject(t.Function.Parameters, `{"type":"object","properties":{}}`),
			Strict:      t.Function.Strict != nil && *t.Function.Strict,
		})
	}
	if out.ToolChoice, err = responsesToolChoice(in.ToolChoice); err != nil {
		return nil, err
	}

	if out.Input, err = responsesInput(in.Messages, opts.ReasoningCarrier); err != nil {
		return nil, err
	}
	if len(out.Input) == 0 {
		return nil, untranslatable("the request has no non-empty messages")
	}
	return marshalNoEscapeHTML(out)
}

func responsesTextConfig(responseFormat json.RawMessage, verbosity string) (map[string]any, error) {
	text := map[string]any{}
	if verbosity != "" {
		text["verbosity"] = verbosity
	}
	if jsonSet(responseFormat) {
		var rf struct {
			Type       string `json:"type"`
			JSONSchema struct {
				Name        string          `json:"name"`
				Description string          `json:"description"`
				Schema      json.RawMessage `json:"schema"`
				Strict      *bool           `json:"strict"`
			} `json:"json_schema"`
		}
		if err := json.Unmarshal(responseFormat, &rf); err != nil {
			return nil, fmt.Errorf("decode response_format: %w", err)
		}
		switch rf.Type {
		case "", "text":
		case "json_object":
			text["format"] = map[string]any{"type": "json_object"}
		case "json_schema":
			f := map[string]any{
				"type":   "json_schema",
				"name":   rf.JSONSchema.Name,
				"schema": normalizeJSONObject(rf.JSONSchema.Schema, `{}`),
				"strict": rf.JSONSchema.Strict != nil && *rf.JSONSchema.Strict,
			}
			if rf.JSONSchema.Description != "" {
				f["description"] = rf.JSONSchema.Description
			}
			text["format"] = f
		default:
			return nil, untranslatable("response_format type %s has no Responses API equivalent", featureName(rf.Type))
		}
	}
	if len(text) == 0 {
		return nil, nil
	}
	return text, nil
}

func responsesToolChoice(raw json.RawMessage) (any, error) {
	if !jsonSet(raw) {
		return nil, nil
	}
	var mode string
	if json.Unmarshal(raw, &mode) == nil {
		return mode, nil
	}
	type namedTool struct {
		Type     string `json:"type"`
		Function struct {
			Name string `json:"name"`
		} `json:"function"`
	}
	var tc struct {
		namedTool
		AllowedTools struct {
			Mode  string      `json:"mode"`
			Tools []namedTool `json:"tools"`
		} `json:"allowed_tools"`
	}
	if err := json.Unmarshal(raw, &tc); err != nil {
		return nil, fmt.Errorf("decode tool_choice: %w", err)
	}
	fn := func(t namedTool) map[string]string {
		return map[string]string{"type": "function", "name": t.Function.Name}
	}
	switch tc.Type {
	case "function":
		return fn(tc.namedTool), nil
	case "allowed_tools":
		tools := make([]map[string]string, 0, len(tc.AllowedTools.Tools))
		for _, t := range tc.AllowedTools.Tools {
			if t.Type != "function" {
				return nil, untranslatable("tool_choice allows a tool of type %s, which cannot be translated to the Responses API", featureName(t.Type))
			}
			tools = append(tools, fn(t))
		}
		return map[string]any{"type": "allowed_tools", "mode": tc.AllowedTools.Mode, "tools": tools}, nil
	default:
		return nil, untranslatable("tool_choice type %s has no Responses API equivalent", featureName(tc.Type))
	}
}

func responsesInput(msgs []openAIMessage, carrier *ReasoningCarrier) ([]responsesItem, error) {
	items := make([]responsesItem, 0, len(msgs))
	for _, m := range msgs {
		switch m.Role {
		case "system", "developer", "user":
			content, err := responsesContent(m.Content, "input_text")
			if err != nil {
				return nil, fmt.Errorf("translate %s message content: %w", m.Role, err)
			}
			if content != nil {
				items = append(items, responsesItem{Type: "message", Role: m.Role, Content: content})
			}
		case "assistant":
			if m.FunctionCall != nil {
				return nil, untranslatable("a legacy function_call message has no Responses API equivalent; use tool_calls")
			}
			content, err := responsesContent(m.Content, "output_text")
			if err != nil {
				return nil, fmt.Errorf("translate assistant message content: %w", err)
			}
			if content == nil && m.Refusal != "" {
				content = []responsesPart{{Type: "refusal", Refusal: m.Refusal}}
			}
			if content != nil || len(m.ToolCalls) > 0 {
				for _, enc := range carrier.reasoningFor(m) {
					items = append(items, responsesItem{Type: "reasoning", EncryptedContent: enc, Summary: &[]string{}})
				}
			}
			if content != nil {
				items = append(items, responsesItem{Type: "message", Role: "assistant", Content: content})
			}
			for _, tc := range m.ToolCalls {
				if tc.Type != "" && tc.Type != "function" {
					return nil, untranslatable("tool call type %s cannot be translated to the Responses API", featureName(tc.Type))
				}
				args := tc.Function.Arguments
				if strings.TrimSpace(args) == "" {
					args = "{}"
				}
				items = append(items, responsesItem{
					Type: "function_call", CallID: responsesCallID(tc.ID), Name: tc.Function.Name, Arguments: args,
				})
			}
		case "tool":
			content, err := responsesContent(m.Content, "input_text")
			if err != nil {
				return nil, fmt.Errorf("translate tool message content: %w", err)
			}
			if content == nil {
				content = "" // a call must have an output, even an empty one
			}
			items = append(items, responsesItem{Type: "function_call_output", CallID: responsesCallID(m.ToolCallID), Output: content})
		default:
			return nil, untranslatable("message role %s has no Responses API equivalent", featureName(m.Role))
		}
	}
	return items, nil
}

// responsesContent converts message content: a string stays one, parts become Responses
// parts with text typed textType. Empty content is nil.
func responsesContent(raw json.RawMessage, textType string) (any, error) {
	if !jsonSet(raw) {
		return nil, nil
	}
	var s string
	if json.Unmarshal(raw, &s) == nil {
		if s == "" {
			return nil, nil
		}
		return s, nil
	}
	var parts []struct {
		openAIContentPart
		File struct {
			FileID   string `json:"file_id"`
			FileData string `json:"file_data"`
			Filename string `json:"filename"`
		} `json:"file"`
	}
	if err := json.Unmarshal(raw, &parts); err != nil {
		return nil, fmt.Errorf("decode content parts: %w", err)
	}
	var out []responsesPart
	for _, p := range parts {
		switch {
		case p.Type == "text":
			if p.Text != "" {
				out = append(out, responsesPart{Type: textType, Text: p.Text})
			}
		case p.Type == "refusal" && textType == "output_text":
			out = append(out, responsesPart{Type: "refusal", Refusal: p.Refusal})
		case p.Type == "image_url" && p.ImageURL != nil && textType == "input_text":
			out = append(out, responsesPart{Type: "input_image", ImageURL: p.ImageURL.URL, Detail: p.ImageURL.Detail})
		case p.Type == "file" && textType == "input_text":
			out = append(out, responsesPart{Type: "input_file", FileID: p.File.FileID, FileData: p.File.FileData, Filename: p.File.Filename})
		default:
			return nil, untranslatable("content part type %s has no Responses API equivalent here", featureName(p.Type))
		}
	}
	if len(out) == 0 {
		return nil, nil
	}
	return out, nil
}

// responsesCallID shortens a tool-call ID the Responses API would reject as too long. The
// same ID always maps to the same result, so a call and its output stay paired.
func responsesCallID(id string) string {
	if len(id) <= maxResponsesID {
		return id
	}
	sum := sha256.Sum256([]byte(id))
	return "call_" + hex.EncodeToString(sum[:16])
}

// responsesUser hashes a user ID the Responses API would reject as too long, such as the
// metadata.user_id Claude Code sends. The same user always maps to the same value.
func responsesUser(raw json.RawMessage) json.RawMessage {
	var user string
	if !jsonSet(raw) || json.Unmarshal(raw, &user) != nil || len(user) <= maxResponsesID {
		return raw
	}
	sum := sha256.Sum256([]byte(user))
	return json.RawMessage(`"` + hex.EncodeToString(sum[:]) + `"`)
}

// responsesResponse is the part of a Responses API response object marv reads.
type responsesResponse struct {
	ID        string  `json:"id"`
	CreatedAt float64 `json:"created_at"`
	Model     string  `json:"model"`
	Status    string  `json:"status"`
	Error     *struct {
		Code    string `json:"code"`
		Message string `json:"message"`
	} `json:"error"`
	IncompleteDetails *struct {
		Reason string `json:"reason"`
	} `json:"incomplete_details"`
	Output []responsesOutputItem `json:"output"`
	Usage  *responsesUsage       `json:"usage"`
}

type responsesOutputItem struct {
	Type      string          `json:"type"`
	CallID    string          `json:"call_id"`
	Name      string          `json:"name"`
	Arguments string          `json:"arguments"`
	Content   []responsesPart `json:"content"`

	// Reasoning items.
	EncryptedContent string          `json:"encrypted_content"`
	Summary          []responsesPart `json:"summary"`
}

// summaryText joins the parts of a reasoning item's summary.
func (i *responsesOutputItem) summaryText() string {
	parts := make([]string, 0, len(i.Summary))
	for _, p := range i.Summary {
		parts = append(parts, p.Text)
	}
	return strings.Join(parts, messageSeparator)
}

type responsesUsage struct {
	InputTokens        int `json:"input_tokens"`
	OutputTokens       int `json:"output_tokens"`
	InputTokensDetails struct {
		CachedTokens int `json:"cached_tokens"`
	} `json:"input_tokens_details"`
	OutputTokensDetails struct {
		ReasoningTokens int `json:"reasoning_tokens"`
	} `json:"output_tokens_details"`
}

func (u *responsesUsage) toOpenAI() *openAIUsage {
	if u == nil {
		return nil
	}
	out := &openAIUsage{
		PromptTokens:     u.InputTokens,
		CompletionTokens: u.OutputTokens,
		TotalTokens:      u.InputTokens + u.OutputTokens,
	}
	if n := u.InputTokensDetails.CachedTokens; n > 0 {
		out.PromptTokensDetails = &openAIPromptTokensDetails{CachedTokens: n}
	}
	if n := u.OutputTokensDetails.ReasoningTokens; n > 0 {
		out.CompletionTokensDetails = &openAICompletionTokensDetails{ReasoningTokens: n}
	}
	return out
}

// finishReason maps how a response ended to a Chat Completions finish_reason.
func (in *responsesResponse) finishReason(hasToolCalls bool) string {
	if in.Status == "incomplete" {
		if in.IncompleteDetails != nil && in.IncompleteDetails.Reason == "content_filter" {
			return "content_filter"
		}
		return "length" // cut short, whatever the limit was
	}
	if hasToolCalls {
		return "tool_calls"
	}
	return "stop"
}

// failure returns the error a failed or cancelled response reports, or nil.
func (in *responsesResponse) failure() *UpstreamError {
	if in.Status != "failed" && in.Status != "cancelled" {
		return nil
	}
	e := &UpstreamError{Type: "api_error", Message: "the upstream reported the response as " + in.Status}
	if in.Error != nil {
		if in.Error.Code != "" {
			e.Type = in.Error.Code
		}
		if in.Error.Message != "" {
			e.Message = in.Error.Message
		}
	}
	return e
}

// messageSeparator goes between the texts of two output messages: a model may write a
// commentary message before its final one, and Chat Completions has a single content.
const messageSeparator = "\n\n"

// TranslateResponsesAnswer translates a Responses API response object into clientDialect's
// answer. carrier, when not nil, is what takes its encrypted reasoning to the next turn.
func TranslateResponsesAnswer(clientDialect string, body []byte, responseModel string, carrier *ReasoningCarrier) ([]byte, error) {
	var in responsesResponse
	if err := json.Unmarshal(body, &in); err != nil {
		return nil, fmt.Errorf("decode responses body: %w", err)
	}
	switch clientDialect {
	case OpenAI:
		return in.toOpenAI(responseModel, false, carrier)
	case Anthropic:
		chat, err := in.toOpenAI(responseModel, true, nil)
		if err != nil {
			return nil, err
		}
		out, err := openAIToAnthropicResponse(chat, responseModel)
		if err != nil || !carrier.usesBlocks() {
			return out, err
		}
		return in.prependThinking(out, carrier)
	default:
		return nil, fmt.Errorf("unsupported response translation %q -> %q", Responses, clientDialect)
	}
}

// prependThinking adds a thinking block for each reasoning item to a translated Messages
// response.
func (in *responsesResponse) prependThinking(message []byte, carrier *ReasoningCarrier) ([]byte, error) {
	var content []any
	for _, item := range in.Output {
		if summary := item.summaryText(); item.Type == "reasoning" && (item.EncryptedContent != "" || summary != "") {
			content = append(content, map[string]string{"type": "thinking", "thinking": summary, "signature": carrier.sign(item.EncryptedContent)})
		}
	}
	if len(content) == 0 {
		return message, nil
	}
	var msg map[string]json.RawMessage
	var rest []any
	if err := json.Unmarshal(message, &msg); err != nil {
		return nil, err
	}
	if err := json.Unmarshal(msg["content"], &rest); err != nil {
		return nil, err
	}
	var err error
	if msg["content"], err = marshalNoEscapeHTML(append(content, rest...)); err != nil {
		return nil, err
	}
	return marshalNoEscapeHTML(msg)
}

// toOpenAI builds the Chat Completions response. refusalAsText puts a refusal in the content, for a client dialect
// whose translator does not read the refusal field.
func (in *responsesResponse) toOpenAI(responseModel string, refusalAsText bool, carrier *ReasoningCarrier) ([]byte, error) {
	if f := in.failure(); f != nil {
		return nil, f
	}
	if in.Status != "completed" && in.Status != "incomplete" {
		return nil, fmt.Errorf("%w: responses body has status %q", ErrMalformedResponse, in.Status)
	}

	msg := openAIResponseMsg{Role: "assistant"}
	var texts, refusals, reasoning []string
	for _, item := range in.Output {
		switch item.Type {
		case "reasoning":
			if item.EncryptedContent != "" {
				reasoning = append(reasoning, item.EncryptedContent)
			}
		case "message":
			var text strings.Builder
			for _, p := range item.Content {
				switch p.Type {
				case "output_text":
					text.WriteString(p.Text)
				case "refusal":
					refusals = append(refusals, p.Refusal)
				}
			}
			if text.Len() > 0 {
				texts = append(texts, text.String())
			}
		case "function_call":
			msg.ToolCalls = append(msg.ToolCalls, openAIToolCall{
				ID:       item.CallID,
				Type:     "function",
				Function: openAIFunctionCall{Name: item.Name, Arguments: item.Arguments},
			})
		}
	}
	carrier.record(reasoning, msg.ToolCalls)
	if refusal := strings.Join(refusals, messageSeparator); refusalAsText {
		texts = append(texts, refusals...)
	} else {
		msg.Refusal = refusal
	}
	if content := strings.Join(texts, messageSeparator); content != "" {
		msg.Content = &content
	}

	model := responseModel
	if model == "" {
		model = in.Model
	}
	return marshalNoEscapeHTML(openAIResponse{
		ID:      in.ID,
		Object:  "chat.completion",
		Created: int64(in.CreatedAt),
		Model:   model,
		Choices: []openAIChoice{{Message: msg, FinishReason: in.finishReason(len(msg.ToolCalls) > 0)}},
		Usage:   in.Usage.toOpenAI(),
	})
}
