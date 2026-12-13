package dialect

import (
	"bytes"
	"encoding/json"
)

// geminiDroppedRequestFields are the OpenAI Chat Completions request fields the
// Gemini API's OpenAI-compatibility layer rejects with 400 ("Invalid JSON payload
// received. Unknown name ..."). Every entry was confirmed by a live authenticated
// probe on 2026-12-13 (issue #112, superseding the community-report audit of the
// same date): each field 400s with the Unknown-name wording on gemini-flash-latest.
// Fields probed and found KNOWN are deliberately NOT dropped — presence_penalty
// ("Penalty is not enabled for this model") and n ("Multiple candidates is not
// enabled for this model") are model-gated capability 400s, and
// parallel_tool_calls, stop, user, modalities, audio, stream_options,
// service_tier, temperature, top_p and both max_tokens spellings are accepted;
// marv fails loud on those rather than scrubbing a field that works.
var geminiDroppedRequestFields = []string{
	"store",
	"logprobs",
	"top_logprobs",
	"seed",
	"frequency_penalty",
	"logit_bias",
	"prediction",
	"functions",
	"function_call",
	"prompt_cache_key",
}

// ScrubGeminiRequestFields removes the fields in geminiDroppedRequestFields from
// the top level of an OpenAI Chat Completions request body, so the Gemini
// compat layer does not 400 on an unknown-field error. It returns the body to
// send and the names of the fields it dropped; when nothing was dropped (or the
// body is not a JSON object) the input slice is returned unchanged. Values are
// never altered; the re-marshalled object may change key order and compact
// insignificant whitespace inside nested values, as EnsureGeminiThoughtSignatures
// does. Callers must apply this to a Gemini-engine upstream only.
func ScrubGeminiRequestFields(body []byte) ([]byte, []string) {
	var top map[string]json.RawMessage
	if json.Unmarshal(body, &top) != nil {
		return body, nil
	}
	var dropped []string
	for _, field := range geminiDroppedRequestFields {
		if _, present := top[field]; present {
			delete(top, field)
			dropped = append(dropped, field)
		}
	}
	if len(dropped) == 0 {
		return body, nil
	}
	out, err := marshalNoEscapeHTML(top)
	if err != nil {
		return body, nil
	}
	return out, dropped
}

// GeminiSkipThoughtSignature is the placeholder Gemini documents for a function
// call whose real thought signature is not available (history written by
// another model, or by a client that dropped the field). Gemini accepts it in
// place of a signature and skips validation for that call.
const GeminiSkipThoughtSignature = "skip_thought_signature_validator"

// EnsureGeminiThoughtSignatures makes an OpenAI Chat Completions request
// acceptable to the Gemini API's OpenAI-compatibility layer, which rejects a
// conversation with 400 when the first tool call of an assistant message has
// no thought signature (tool_calls[0].extra_content.google.thought_signature).
//
// Gemini returns that signature with the tool call, but it survives only if
// the client echoes extra_content back. Cross-dialect translation has nowhere
// to carry it, many OpenAI clients drop unknown fields, and a conversation
// routed here from another model never had one. For each such message the
// placeholder GeminiSkipThoughtSignature is added; a signature the client did
// send is left alone.
//
// It returns the body to send and how many placeholders were added. The body
// is returned unchanged (the same slice) when nothing was added or when it is
// not a request this function understands. Every value it does not touch is
// kept byte for byte; only the key order of the objects it rewrites changes.
func EnsureGeminiThoughtSignatures(body []byte) ([]byte, int) {
	var top map[string]json.RawMessage
	if json.Unmarshal(body, &top) != nil {
		return body, 0
	}
	var messages []json.RawMessage
	if json.Unmarshal(top["messages"], &messages) != nil {
		return body, 0
	}
	added := 0
	for i, raw := range messages {
		patched, ok := geminiSignFirstToolCall(raw)
		if !ok {
			continue
		}
		messages[i] = patched
		added++
	}
	if added == 0 {
		return body, 0
	}
	var err error
	if top["messages"], err = marshalNoEscapeHTML(messages); err != nil {
		return body, 0
	}
	out, err := marshalNoEscapeHTML(top)
	if err != nil {
		return body, 0
	}
	return out, added
}

// geminiSignFirstToolCall returns the assistant message with the placeholder
// signature on its first tool call, or ok=false when the message is not an
// assistant message with tool calls, already carries a signature there, or is
// not shaped as expected.
func geminiSignFirstToolCall(raw json.RawMessage) (json.RawMessage, bool) {
	var msg map[string]json.RawMessage
	if json.Unmarshal(raw, &msg) != nil {
		return nil, false
	}
	var role string
	if json.Unmarshal(msg["role"], &role) != nil || role != "assistant" {
		return nil, false
	}
	var calls []json.RawMessage
	if json.Unmarshal(msg["tool_calls"], &calls) != nil || len(calls) == 0 {
		return nil, false
	}
	var call map[string]json.RawMessage
	if json.Unmarshal(calls[0], &call) != nil || call == nil {
		return nil, false
	}
	// extra_content and extra_content.google may hold other fields: keep them.
	extra := map[string]json.RawMessage{}
	if rawExtra, present := call["extra_content"]; present && !isJSONNull(rawExtra) {
		if json.Unmarshal(rawExtra, &extra) != nil {
			return nil, false
		}
	}
	google := map[string]json.RawMessage{}
	if rawGoogle, present := extra["google"]; present && !isJSONNull(rawGoogle) {
		if json.Unmarshal(rawGoogle, &google) != nil {
			return nil, false
		}
	}
	var sig string
	if rawSig, present := google["thought_signature"]; present && json.Unmarshal(rawSig, &sig) == nil && sig != "" {
		return nil, false
	}
	google["thought_signature"] = json.RawMessage(`"` + GeminiSkipThoughtSignature + `"`)
	var err error
	if extra["google"], err = marshalNoEscapeHTML(google); err != nil {
		return nil, false
	}
	if call["extra_content"], err = marshalNoEscapeHTML(extra); err != nil {
		return nil, false
	}
	if calls[0], err = marshalNoEscapeHTML(call); err != nil {
		return nil, false
	}
	if msg["tool_calls"], err = marshalNoEscapeHTML(calls); err != nil {
		return nil, false
	}
	out, err := marshalNoEscapeHTML(msg)
	if err != nil {
		return nil, false
	}
	return out, true
}

func isJSONNull(raw json.RawMessage) bool {
	return bytes.Equal(bytes.TrimSpace(raw), []byte("null"))
}
