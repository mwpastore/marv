package dialect

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"io"
	"strings"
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

// GeminiToolCallFingerprint returns a stable fingerprint of a tool call's
// function name and arguments. The thought-signature store keeps it with each
// signature it records (issue #105): a restore whose call carries a different
// fingerprint — a client that reused the tool-call ID for a different call
// within the TTL — is a miss and takes the placeholder, so a signature is never
// attached to a call Gemini did not issue it for. JSON arguments are
// canonicalized before hashing (parsed and re-marshalled compact with sorted
// keys), so a client that re-serializes the arguments — compacting whitespace
// or reordering keys while preserving values — still matches the recorded
// call; unparseable arguments are hashed verbatim. Both the record and the
// restore end hash through this one function, so a fingerprint mismatch always
// means the calls genuinely differ — and a miss falls back to the placeholder
// exactly as an unknown call does, never a new failure mode.
func GeminiToolCallFingerprint(name, arguments string) string {
	sum := sha256.Sum256([]byte(name + "\x1e" + canonicalGeminiArguments(arguments)))
	return hex.EncodeToString(sum[:])
}

// canonicalGeminiArguments re-marshals JSON arguments compact with sorted map
// keys (encoding/json sorts map[string]any keys when marshalling), so
// insignificant whitespace and key order do not change the fingerprint. The
// input is returned unchanged when it does not parse or re-marshal.
func canonicalGeminiArguments(arguments string) string {
	// UseNumber keeps integer literals exact: the default any-decode rounds
	// every JSON number through float64, which would collide distinct values
	// beyond 2^53 (e.g. snowflake IDs) and defeat the fingerprint.
	dec := json.NewDecoder(strings.NewReader(arguments))
	dec.UseNumber()
	var val any
	if dec.Decode(&val) != nil {
		return arguments
	}
	// Trailing content after the first value means this is not a single JSON
	// document; keep the raw-string fallback rather than canonicalizing a
	// prefix of something else.
	if _, err := dec.Token(); err != io.EOF {
		return arguments
	}
	out, err := marshalNoEscapeHTML(val)
	if err != nil {
		return arguments
	}
	return string(out)
}

// GeminiSkipThoughtSignature is the placeholder Gemini documents for a function
// call whose real thought signature is not available (history written by
// another model, or by a client that dropped the field). Gemini accepts it in
// place of a signature and skips validation for that call.
const GeminiSkipThoughtSignature = "skip_thought_signature_validator"

// GeminiThoughtSignatureStats counts the assistant messages whose first tool
// call EnsureGeminiThoughtSignatures signed.
type GeminiThoughtSignatureStats struct {
	// Restored counts messages signed with a real signature the lookup returned.
	Restored int
	// Placeholder counts messages signed with GeminiSkipThoughtSignature because
	// the lookup had no signature for the tool call.
	Placeholder int
}

// Total is the number of messages signed, restored or placeholdered.
func (s GeminiThoughtSignatureStats) Total() int { return s.Restored + s.Placeholder }

// EnsureGeminiThoughtSignatures makes an OpenAI Chat Completions request
// acceptable to the Gemini API's OpenAI-compatibility layer, which rejects a
// conversation with 400 when the first tool call of an assistant message has
// no thought signature (tool_calls[0].extra_content.google.thought_signature).
//
// Gemini returns that signature with the tool call, but it survives only if
// the client echoes extra_content back. Cross-dialect translation has nowhere
// to carry it, many OpenAI clients drop unknown fields, and a conversation
// routed here from another model never had one. When lookup returns a real
// signature for the message's first tool-call ID — one the proxy recorded from
// an earlier Gemini answer — that signature is written instead; otherwise the
// placeholder GeminiSkipThoughtSignature is added. lookup receives the call's
// ID and the fingerprint of its function name and arguments
// (GeminiToolCallFingerprint), so an implementation can reject a recorded
// signature whose call no longer matches. A nil lookup always takes the
// placeholder. A signature the client did send is left alone.
//
// It returns the body to send and how many messages were signed, split into
// restored and placeholdered. The body is returned unchanged (the same slice)
// when nothing was signed or when it is not a request this function
// understands. Every value it does not touch is kept byte for byte; only the
// key order of the objects it rewrites changes.
func EnsureGeminiThoughtSignatures(body []byte, lookup func(toolCallID, fingerprint string) (string, bool)) ([]byte, GeminiThoughtSignatureStats) {
	var top map[string]json.RawMessage
	if json.Unmarshal(body, &top) != nil {
		return body, GeminiThoughtSignatureStats{}
	}
	var messages []json.RawMessage
	if json.Unmarshal(top["messages"], &messages) != nil {
		return body, GeminiThoughtSignatureStats{}
	}
	var stats GeminiThoughtSignatureStats
	for i, raw := range messages {
		patched, source := geminiSignFirstToolCall(raw, lookup)
		if source == geminiSigNone {
			continue
		}
		messages[i] = patched
		if source == geminiSigRestored {
			stats.Restored++
		} else {
			stats.Placeholder++
		}
	}
	if stats.Total() == 0 {
		return body, GeminiThoughtSignatureStats{}
	}
	var err error
	if top["messages"], err = marshalNoEscapeHTML(messages); err != nil {
		return body, GeminiThoughtSignatureStats{}
	}
	out, err := marshalNoEscapeHTML(top)
	if err != nil {
		return body, GeminiThoughtSignatureStats{}
	}
	return out, stats
}

// How geminiSignFirstToolCall signed a message: nothing, a restored real
// signature, or the placeholder.
const (
	geminiSigNone = iota
	geminiSigRestored
	geminiSigPlaceholder
)

// geminiSignFirstToolCall returns the assistant message with a thought
// signature on its first tool call — the one lookup returned for the call's ID
// when it has one, else the placeholder — or geminiSigNone when the message is
// not an assistant message with tool calls, already carries a signature there,
// or is not shaped as expected.
func geminiSignFirstToolCall(raw json.RawMessage, lookup func(toolCallID, fingerprint string) (string, bool)) (json.RawMessage, int) {
	var msg map[string]json.RawMessage
	if json.Unmarshal(raw, &msg) != nil {
		return nil, geminiSigNone
	}
	var role string
	if json.Unmarshal(msg["role"], &role) != nil || role != "assistant" {
		return nil, geminiSigNone
	}
	var calls []json.RawMessage
	if json.Unmarshal(msg["tool_calls"], &calls) != nil || len(calls) == 0 {
		return nil, geminiSigNone
	}
	var call map[string]json.RawMessage
	if json.Unmarshal(calls[0], &call) != nil || call == nil {
		return nil, geminiSigNone
	}
	// extra_content and extra_content.google may hold other fields: keep them.
	extra := map[string]json.RawMessage{}
	if rawExtra, present := call["extra_content"]; present && !isJSONNull(rawExtra) {
		if json.Unmarshal(rawExtra, &extra) != nil {
			return nil, geminiSigNone
		}
	}
	google := map[string]json.RawMessage{}
	if rawGoogle, present := extra["google"]; present && !isJSONNull(rawGoogle) {
		if json.Unmarshal(rawGoogle, &google) != nil {
			return nil, geminiSigNone
		}
	}
	var sig string
	if rawSig, present := google["thought_signature"]; present && json.Unmarshal(rawSig, &sig) == nil && sig != "" {
		return nil, geminiSigNone
	}
	// A real signature recorded from an earlier Gemini answer wins over the
	// placeholder; only the FIRST tool call's ID is looked up, which is the one
	// Gemini validates (the signature rides on the first call of a turn). The
	// call's function name and arguments travel with the ID as a fingerprint, so
	// a stored signature for a different call under the same ID is a miss.
	source := geminiSigPlaceholder
	sig = GeminiSkipThoughtSignature
	if lookup != nil {
		var id string
		if rawID, present := call["id"]; present && json.Unmarshal(rawID, &id) == nil && id != "" {
			var fn struct {
				Name      string `json:"name"`
				Arguments string `json:"arguments"`
			}
			if rawFn, present := call["function"]; present {
				_ = json.Unmarshal(rawFn, &fn)
			}
			if real, ok := lookup(id, GeminiToolCallFingerprint(fn.Name, fn.Arguments)); ok && real != "" {
				sig, source = real, geminiSigRestored
			}
		}
	}
	rawSig, err := marshalNoEscapeHTML(sig)
	if err != nil {
		return nil, geminiSigNone
	}
	google["thought_signature"] = rawSig
	if extra["google"], err = marshalNoEscapeHTML(google); err != nil {
		return nil, geminiSigNone
	}
	if call["extra_content"], err = marshalNoEscapeHTML(extra); err != nil {
		return nil, geminiSigNone
	}
	if calls[0], err = marshalNoEscapeHTML(call); err != nil {
		return nil, geminiSigNone
	}
	if msg["tool_calls"], err = marshalNoEscapeHTML(calls); err != nil {
		return nil, geminiSigNone
	}
	out, err := marshalNoEscapeHTML(msg)
	if err != nil {
		return nil, geminiSigNone
	}
	return out, source
}

func isJSONNull(raw json.RawMessage) bool {
	return bytes.Equal(bytes.TrimSpace(raw), []byte("null"))
}
