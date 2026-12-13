package dialect

import (
	"bytes"
	"encoding/json"
	"slices"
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

// Issue #112: Gemini's OpenAI-compatibility layer 400s on unknown top-level
// request fields; the ten live-probe-confirmed fields are dropped, nothing else.
func TestScrubGeminiRequestFieldsDropsOnlyTheAuditedFields(t *testing.T) {
	body := []byte(`{"model":"gemini-4-neon","messages":[{"role":"user","content":"hi"}],
		"store":false,"logprobs":true,"top_logprobs":3,"seed":42,"frequency_penalty":0.5,
		"logit_bias":{"1":2},"prediction":{"type":"content"},
		"functions":[{"name":"f"}],"function_call":"auto","prompt_cache_key":"pk",
		"temperature":0.7,"top_p":0.9,"stream":true,"stream_options":{"include_usage":true},
		"tools":[{"type":"function","function":{"name":"f"}}],"tool_choice":"auto",
		"response_format":{"type":"json_schema","json_schema":{"name":"n"}},
		"max_completion_tokens":100,"reasoning_effort":"low","service_tier":"default","n":1,
		"presence_penalty":0.5,"parallel_tool_calls":true,"stop":["x"],"user":"u",
		"modalities":["text"],"audio":{"voice":"v"},"max_tokens":10}`)
	out, dropped := ScrubGeminiRequestFields(body)
	want := []string{"store", "logprobs", "top_logprobs", "seed", "frequency_penalty",
		"logit_bias", "prediction", "functions", "function_call", "prompt_cache_key"}
	// The dropped set is what matters; the order it is reported in (list order,
	// not body order) only affects the debug log's readability, so a
	// behaviour-neutral reordering of geminiDroppedRequestFields must not break
	// this test.
	if len(dropped) != len(want) {
		t.Fatalf("dropped = %v, want %v", dropped, want)
	}
	for _, f := range want {
		if !slices.Contains(dropped, f) {
			t.Fatalf("dropped = %v, missing %v", dropped, f)
		}
	}
	var top map[string]json.RawMessage
	if err := json.Unmarshal(out, &top); err != nil {
		t.Fatalf("result is not valid JSON: %v\n%s", err, out)
	}
	for _, f := range want {
		if _, present := top[f]; present {
			t.Errorf("field %q should have been dropped, body: %s", f, out)
		}
	}
	// Safe fields pass through with their values intact. The live probe (2026-12-13)
	// confirmed presence_penalty and n are KNOWN fields (model-gated 400s, not
	// unknown-name) and parallel_tool_calls, stop, user, modalities, audio and the
	// legacy max_tokens are accepted — none may be scrubbed.
	for _, keep := range []string{`"model":"gemini-4-neon"`, `"temperature":0.7`, `"top_p":0.9`,
		`"stream":true`, `"stream_options":{"include_usage":true}`, `"tool_choice":"auto"`,
		`"response_format":{"type":"json_schema","json_schema":{"name":"n"}}`,
		`"max_completion_tokens":100`, `"reasoning_effort":"low"`, `"service_tier":"default"`, `"n":1`,
		`"presence_penalty":0.5`, `"parallel_tool_calls":true`, `"stop":["x"]`, `"user":"u"`,
		`"modalities":["text"]`, `"audio":{"voice":"v"}`, `"max_tokens":10`} {
		if !bytes.Contains(out, []byte(keep)) {
			t.Errorf("safe field %s missing from scrubbed body: %s", keep, out)
		}
	}
	var msgs []json.RawMessage
	if json.Unmarshal(top["messages"], &msgs) != nil || len(msgs) != 1 {
		t.Errorf("messages should be untouched: %s", out)
	}
}

func TestScrubGeminiRequestFieldsLeavesCleanBodyUnchanged(t *testing.T) {
	// Fields the live probe (2026-12-13) confirmed KNOWN to the compat layer are
	// not scrubbed: a vendor 400 on them must surface, not be masked (fail-loud
	// rule) — presence_penalty and n are model-gated, the rest are accepted.
	for _, body := range []string{
		`{"model":"gemini-4-neon","messages":[{"role":"user","content":"hi"}],"temperature":0.7}`,
		`{"model":"m","messages":[],"presence_penalty":0.5,"parallel_tool_calls":true,"stop":["x"],"user":"u","modalities":["text"],"audio":{"voice":"v"},"n":1,"max_tokens":10,"service_tier":"flex"}`,
	} {
		in := []byte(body)
		out, dropped := ScrubGeminiRequestFields(in)
		if len(dropped) != 0 || !bytes.Equal(out, in) {
			t.Fatalf("expected the body unchanged, got dropped=%v out=%s", dropped, out)
		}
	}
}

func TestScrubGeminiRequestFieldsIgnoresUnparseableBodies(t *testing.T) {
	in := []byte(`not json`)
	out, dropped := ScrubGeminiRequestFields(in)
	if len(dropped) != 0 || !bytes.Equal(out, in) {
		t.Fatalf("expected the body unchanged, got dropped=%v out=%s", dropped, out)
	}
}
