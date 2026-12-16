package dialect

import (
	"bytes"
	"encoding/json"
	"strings"
)

// The Responses API returns a model's reasoning encrypted, for the client to send back with
// the results of the tool calls it led to. A client of another dialect does not know the
// item, so marv carries it for them:
//
//   - a Messages client gets it as the signature of a thinking block, which such clients
//     return unmodified. The signature says it is marv's and for which provider;
//   - a Chat Completions client has no field that comes back, so the proxy remembers it by
//     tool call (ReasoningCarrier.Record and Lookup).
//
// It only ever improves an answer. One that is missing, or that is for another provider, is
// left out, and the upstream ignores one made by another of its models.

// carriedSignaturePrefix starts the signature of every thinking block marv made. What
// follows is the ReasoningCarrier.Tag, a dot and the encrypted reasoning.
const carriedSignaturePrefix = "marv.reasoning.1."

// ReasoningCarrier says how encrypted reasoning travels between a Responses API upstream
// and one client. Nil means it does not.
type ReasoningCarrier struct {
	// Tag names the provider the reasoning is for, in thinking block signatures.
	Tag string
	// Record and Lookup, when set, replace the thinking blocks: Record gets the reasoning
	// of an answer with tool calls, under the first call's ID and fingerprint (see
	// GeminiToolCallFingerprint), and Lookup returns it for the same call in a later
	// request.
	Record func(callID, fingerprint string, reasoning []string)
	Lookup func(callID, fingerprint string) []string
}

// usesBlocks reports whether reasoning travels in thinking blocks.
func (c *ReasoningCarrier) usesBlocks() bool { return c != nil && c.Lookup == nil }

func (c *ReasoningCarrier) sign(encrypted string) string {
	return carriedSignaturePrefix + c.Tag + "." + encrypted
}

// open returns the encrypted reasoning in a thinking block's signature, or "" when marv
// did not make it or made it for another provider.
func (c *ReasoningCarrier) open(signature string) string {
	if !c.usesBlocks() {
		return ""
	}
	encrypted, ok := strings.CutPrefix(signature, carriedSignaturePrefix+c.Tag+".")
	if !ok {
		return ""
	}
	return encrypted
}

// reasoningFor returns the reasoning to send back before an assistant message's text and
// tool calls.
func (c *ReasoningCarrier) reasoningFor(m openAIMessage) []string {
	switch {
	case c == nil:
		return nil
	case c.usesBlocks():
		return m.MarvReasoning
	case len(m.ToolCalls) == 0:
		return nil
	}
	tc := m.ToolCalls[0]
	return c.Lookup(tc.ID, GeminiToolCallFingerprint(tc.Function.Name, tc.Function.Arguments))
}

// record hands an answer's reasoning to Record, when there is a tool call to file it under.
func (c *ReasoningCarrier) record(reasoning []string, calls []openAIToolCall) {
	if c == nil || c.Record == nil || len(reasoning) == 0 || len(calls) == 0 || calls[0].ID == "" {
		return
	}
	c.Record(calls[0].ID, GeminiToolCallFingerprint(calls[0].Function.Name, calls[0].Function.Arguments), reasoning)
}

// DropResponsesReasoning removes every reasoning item from a translated Responses API
// request, for a retry after the upstream refused one. It reports whether there were any.
func DropResponsesReasoning(body []byte) ([]byte, bool) {
	var req map[string]json.RawMessage
	var input []json.RawMessage
	if json.Unmarshal(body, &req) != nil || json.Unmarshal(req["input"], &input) != nil {
		return body, false
	}
	kept := make([]json.RawMessage, 0, len(input))
	for _, raw := range input {
		var item struct {
			Type string `json:"type"`
		}
		if json.Unmarshal(raw, &item) != nil || item.Type != "reasoning" {
			kept = append(kept, raw)
		}
	}
	if len(kept) == len(input) {
		return body, false
	}
	var err error
	if req["input"], err = marshalNoEscapeHTML(kept); err != nil {
		return body, false
	}
	out, err := marshalNoEscapeHTML(req)
	if err != nil {
		return body, false
	}
	return out, true
}

// IsRefusedResponsesReasoning reports whether an upstream error body says it could not use
// a reasoning item that was sent back.
func IsRefusedResponsesReasoning(body []byte) bool {
	var env struct {
		Error struct {
			Code string `json:"code"`
		} `json:"error"`
	}
	return json.Unmarshal(body, &env) == nil && env.Error.Code == "invalid_encrypted_content"
}

// StripCarriedReasoning removes the thinking blocks marv made from an Anthropic Messages
// request that is about to go to an Anthropic upstream, which would reject their signatures.
// Everything else keeps its exact bytes, and a request without such blocks is returned as
// it is. It reports how many blocks were removed.
func StripCarriedReasoning(body []byte) ([]byte, int) {
	if !mayHoldCarriedReasoning(body) {
		return body, 0
	}
	var req struct {
		Messages json.RawMessage `json:"messages"`
	}
	var msgs []json.RawMessage
	if json.Unmarshal(body, &req) != nil || json.Unmarshal(req.Messages, &msgs) != nil {
		return body, 0
	}
	removed := 0
	kept := make([][]byte, 0, len(msgs))
	for _, raw := range msgs {
		msg, n, empty := stripCarriedBlocks(raw)
		removed += n
		if !empty {
			kept = append(kept, msg)
		}
	}
	if removed == 0 {
		return body, 0
	}
	return bytes.Replace(body, req.Messages, joinJSONArray(kept), 1), removed
}

// mayHoldCarriedReasoning is a cheap check that rules out nearly every body. A client may
// write any character of the prefix as a \u escape.
func mayHoldCarriedReasoning(raw []byte) bool {
	return bytes.Contains(raw, []byte(carriedSignaturePrefix)) ||
		(bytes.Contains(raw, []byte(`\u`)) && bytes.Contains(raw, []byte(`"signature"`)))
}

// stripCarriedBlocks removes marv's thinking blocks from one message. empty reports that
// nothing else was in it: Anthropic rejects a message without content.
func stripCarriedBlocks(raw json.RawMessage) (msg []byte, removed int, empty bool) {
	var m struct {
		Content json.RawMessage `json:"content"`
	}
	var blocks []json.RawMessage
	if !mayHoldCarriedReasoning(raw) || json.Unmarshal(raw, &m) != nil || json.Unmarshal(m.Content, &blocks) != nil {
		return raw, 0, false
	}
	kept := make([][]byte, 0, len(blocks))
	for _, b := range blocks {
		var hdr struct {
			Type      string `json:"type"`
			Signature string `json:"signature"`
		}
		if json.Unmarshal(b, &hdr) == nil && hdr.Type == "thinking" && strings.HasPrefix(hdr.Signature, carriedSignaturePrefix) {
			removed++
			continue
		}
		kept = append(kept, b)
	}
	if removed == 0 {
		return raw, 0, false
	}
	return bytes.Replace(raw, m.Content, joinJSONArray(kept), 1), removed, len(kept) == 0
}

func joinJSONArray(elems [][]byte) []byte {
	out := append([]byte{'['}, bytes.Join(elems, []byte{','})...)
	return append(out, ']')
}
