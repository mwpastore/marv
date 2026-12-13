package dialect

import (
	"bytes"
	"encoding/json"
	"strings"
	"testing"
)

// geminiToolCallSignatures returns, per assistant message with tool calls, the
// thought signature on each of its tool calls ("" when absent).
func geminiToolCallSignatures(t *testing.T, body []byte) [][]string {
	t.Helper()
	var req struct {
		Messages []struct {
			Role      string `json:"role"`
			ToolCalls []struct {
				ExtraContent struct {
					Google struct {
						ThoughtSignature string `json:"thought_signature"`
					} `json:"google"`
				} `json:"extra_content"`
			} `json:"tool_calls"`
		} `json:"messages"`
	}
	if err := json.Unmarshal(body, &req); err != nil {
		t.Fatalf("result is not valid JSON: %v\n%s", err, body)
	}
	var out [][]string
	for _, m := range req.Messages {
		if m.Role != "assistant" || len(m.ToolCalls) == 0 {
			continue
		}
		var sigs []string
		for _, tc := range m.ToolCalls {
			sigs = append(sigs, tc.ExtraContent.Google.ThoughtSignature)
		}
		out = append(out, sigs)
	}
	return out
}

func TestEnsureGeminiThoughtSignaturesAddsPlaceholderToFirstCallOnly(t *testing.T) {
	body := []byte(`{"model":"gemini-4-neon","temperature":0.10,"messages":[
		{"role":"user","content":"weather in <Paris> & Rome?"},
		{"role":"assistant","content":null,"tool_calls":[
			{"id":"call_1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}},
			{"id":"call_2","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Rome\"}"}}]},
		{"role":"tool","tool_call_id":"call_1","content":"18C"},
		{"role":"tool","tool_call_id":"call_2","content":"21C"},
		{"role":"assistant","tool_calls":[
			{"id":"call_3","type":"function","function":{"name":"get_weather","arguments":"{}"}}]},
		{"role":"tool","tool_call_id":"call_3","content":"9C"}]}`)

	out, added := EnsureGeminiThoughtSignatures(body)
	if added != 2 {
		t.Fatalf("expected 2 placeholders, got %d", added)
	}
	got := geminiToolCallSignatures(t, out)
	want := [][]string{{GeminiSkipThoughtSignature, ""}, {GeminiSkipThoughtSignature}}
	if len(got) != len(want) {
		t.Fatalf("unexpected signatures: %v", got)
	}
	for i := range want {
		if strings.Join(got[i], "|") != strings.Join(want[i], "|") {
			t.Fatalf("message %d: got %v, want %v", i, got[i], want[i])
		}
	}
	// Untouched values survive byte for byte: number spelling, HTML characters,
	// tool-call arguments.
	for _, keep := range []string{`"temperature":0.10`, `weather in <Paris> & Rome?`, `"arguments":"{\"city\":\"Rome\"}"`, `"id":"call_1"`} {
		if !bytes.Contains(out, []byte(keep)) {
			t.Fatalf("expected %q to survive, got %s", keep, out)
		}
	}
}

func TestEnsureGeminiThoughtSignaturesKeepsRealSignatureAndSiblingFields(t *testing.T) {
	signed := []byte(`{"model":"m","messages":[{"role":"assistant","tool_calls":[
		{"id":"call_1","type":"function","function":{"name":"f","arguments":"{}"},
		 "extra_content":{"google":{"thought_signature":"REAL"}}}]}]}`)
	out, added := EnsureGeminiThoughtSignatures(signed)
	if added != 0 || &out[0] != &signed[0] {
		t.Fatalf("a signed request must be returned unchanged (added=%d)", added)
	}

	// extra_content present without a signature: its other fields are kept.
	partial := []byte(`{"model":"m","messages":[{"role":"assistant","tool_calls":[
		{"id":"call_1","type":"function","function":{"name":"f","arguments":"{}"},
		 "extra_content":{"other":1,"google":{"keep":true,"thought_signature":""}}}]}]}`)
	out, added = EnsureGeminiThoughtSignatures(partial)
	if added != 1 {
		t.Fatalf("expected 1 placeholder, got %d", added)
	}
	for _, keep := range []string{`"other":1`, `"keep":true`, `"thought_signature":"` + GeminiSkipThoughtSignature + `"`} {
		if !bytes.Contains(out, []byte(keep)) {
			t.Fatalf("expected %q in %s", keep, out)
		}
	}
}

func TestEnsureGeminiThoughtSignaturesLeavesOtherRequestsAlone(t *testing.T) {
	for name, body := range map[string]string{
		"no tool calls":            `{"model":"m","messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"hello"}]}`,
		"empty tool calls":         `{"model":"m","messages":[{"role":"assistant","tool_calls":[]}]}`,
		"null tool calls":          `{"model":"m","messages":[{"role":"assistant","tool_calls":null}]}`,
		"no messages":              `{"model":"m","input":"embed me"}`,
		"not json":                 `not json`,
		"messages not a list":      `{"model":"m","messages":"oops"}`,
		"tool call not an object":  `{"model":"m","messages":[{"role":"assistant","tool_calls":["x"]}]}`,
		"extra_content wrong type": `{"model":"m","messages":[{"role":"assistant","tool_calls":[{"id":"c","extra_content":"x"}]}]}`,
	} {
		in := []byte(body)
		out, added := EnsureGeminiThoughtSignatures(in)
		if added != 0 || !bytes.Equal(out, in) {
			t.Fatalf("%s: expected the body unchanged, got added=%d %s", name, added, out)
		}
	}
}
