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

	out, stats := EnsureGeminiThoughtSignatures(body, nil)
	if stats.Placeholder != 2 || stats.Restored != 0 {
		t.Fatalf("expected 2 placeholders, got %+v", stats)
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
	out, stats := EnsureGeminiThoughtSignatures(signed, nil)
	if stats.Total() != 0 || &out[0] != &signed[0] {
		t.Fatalf("a signed request must be returned unchanged (%+v)", stats)
	}

	// extra_content present without a signature: its other fields are kept.
	partial := []byte(`{"model":"m","messages":[{"role":"assistant","tool_calls":[
		{"id":"call_1","type":"function","function":{"name":"f","arguments":"{}"},
		 "extra_content":{"other":1,"google":{"keep":true,"thought_signature":""}}}]}]}`)
	out, stats = EnsureGeminiThoughtSignatures(partial, nil)
	if stats.Placeholder != 1 || stats.Restored != 0 {
		t.Fatalf("expected 1 placeholder, got %+v", stats)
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
		out, stats := EnsureGeminiThoughtSignatures(in, nil)
		if stats.Total() != 0 || !bytes.Equal(out, in) {
			t.Fatalf("%s: expected the body unchanged, got %+v %s", name, stats, out)
		}
	}
}

// Issue #105: when the store knows the real signature Gemini issued for a
// tool call, the first tool call is signed with it; a lookup miss falls back
// to the placeholder exactly as before.
func TestEnsureGeminiThoughtSignaturesRestoresRealSignature(t *testing.T) {
	body := []byte(`{"model":"m","messages":[
		{"role":"assistant","tool_calls":[
			{"id":"call_1","type":"function","function":{"name":"f","arguments":"{}"}},
			{"id":"call_2","type":"function","function":{"name":"f","arguments":"{}"}}]},
		{"role":"tool","tool_call_id":"call_1","content":"ok"}]}`)

	// Hit: the real signature replaces the placeholder on the first call only.
	// The lookup also receives the fingerprint of the first call's function name
	// and arguments, so a stored signature for a different call under the same
	// ID can be rejected.
	var asked []string
	var askedFP []string
	lookup := func(id, fp string) (string, bool) {
		asked = append(asked, id)
		askedFP = append(askedFP, fp)
		if id == "call_1" {
			return "REALSIG", true
		}
		return "", false
	}
	out, stats := EnsureGeminiThoughtSignatures(body, lookup)
	if stats.Restored != 1 || stats.Placeholder != 0 {
		t.Fatalf("expected 1 restored, got %+v", stats)
	}
	if len(asked) != 1 || asked[0] != "call_1" {
		t.Fatalf("only the first tool call's ID may be looked up, got %v", asked)
	}
	if len(askedFP) != 1 || askedFP[0] != GeminiToolCallFingerprint("f", "{}") {
		t.Fatalf("the lookup must receive the first call's function fingerprint, got %v", askedFP)
	}
	sigs := geminiToolCallSignatures(t, out)
	if len(sigs) != 1 || sigs[0][0] != "REALSIG" || sigs[0][1] != "" {
		t.Fatalf("first call must carry the real signature and the second none, got %v", sigs)
	}

	// Miss: the placeholder is added, unchanged from the no-lookup behaviour.
	out, stats = EnsureGeminiThoughtSignatures(body, func(string, string) (string, bool) { return "", false })
	if stats.Restored != 0 || stats.Placeholder != 1 {
		t.Fatalf("expected 1 placeholder on a miss, got %+v", stats)
	}
	sigs = geminiToolCallSignatures(t, out)
	if len(sigs) != 1 || sigs[0][0] != GeminiSkipThoughtSignature {
		t.Fatalf("a miss must fall back to the placeholder, got %v", sigs)
	}

	// A hit whose signature is empty counts as a miss.
	_, stats = EnsureGeminiThoughtSignatures(body, func(string, string) (string, bool) { return "", true })
	if stats.Restored != 0 || stats.Placeholder != 1 {
		t.Fatalf("an empty signature must fall back to the placeholder, got %+v", stats)
	}

	// A signature needing JSON escaping is written as valid, un-HTML-escaped JSON.
	raw := `a"b<c>&d`
	out, stats = EnsureGeminiThoughtSignatures(body, func(string, string) (string, bool) { return raw, true })
	if stats.Restored != 1 {
		t.Fatalf("expected 1 restored, got %+v", stats)
	}
	if bytes.Contains(out, []byte(`\u003c`)) || bytes.Contains(out, []byte(`\u0026`)) {
		t.Fatalf("a restored signature must not be HTML-escaped: %s", out)
	}
	sigs = geminiToolCallSignatures(t, out)
	if len(sigs) != 1 || sigs[0][0] != raw {
		t.Fatalf("the escaped signature must round-trip, got %v", sigs)
	}

	// A tool call without an ID cannot be looked up: placeholder.
	idless := []byte(`{"model":"m","messages":[{"role":"assistant","tool_calls":[
		{"type":"function","function":{"name":"f","arguments":"{}"}}]}]}`)
	called := false
	_, stats = EnsureGeminiThoughtSignatures(idless, func(string, string) (string, bool) { called = true; return "X", true })
	if called || stats.Restored != 0 || stats.Placeholder != 1 {
		t.Fatalf("an ID-less tool call must take the placeholder without a lookup, called=%v stats=%+v", called, stats)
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

// Issue #105 (follow-up): clients re-serialize tool-call arguments —
// compacting whitespace or reordering keys while preserving values (as
// anthropic_to_openai's json.Compact does) — so the fingerprint canonicalizes
// JSON arguments before hashing: key order and insignificant whitespace must
// not change it, while different values still do. Unparseable arguments are
// hashed verbatim.
func TestGeminiToolCallFingerprintCanonicalizesArguments(t *testing.T) {
	if GeminiToolCallFingerprint("f", `{"b":1,"a":2}`) != GeminiToolCallFingerprint("f", `{"a":2,"b":1}`) {
		t.Fatal("key order must not change the fingerprint")
	}
	if GeminiToolCallFingerprint("f", `{"b":1,"a":2}`) != GeminiToolCallFingerprint("f", "{\n  \"a\": 2, \"b\": 1\n}") {
		t.Fatal("insignificant whitespace must not change the fingerprint")
	}
	if GeminiToolCallFingerprint("f", `{"a":2}`) == GeminiToolCallFingerprint("f", `{"a":3}`) {
		t.Fatal("different argument values must still fingerprint differently")
	}
	if GeminiToolCallFingerprint("f", `{"a":2}`) == GeminiToolCallFingerprint("g", `{"a":2}`) {
		t.Fatal("a different function name must still fingerprint differently")
	}
	// Unparseable arguments hash verbatim: identical garbage matches, different
	// garbage does not.
	if GeminiToolCallFingerprint("f", `not json`) != GeminiToolCallFingerprint("f", `not json`) {
		t.Fatal("identical unparseable arguments must match")
	}
	if GeminiToolCallFingerprint("f", `not json`) == GeminiToolCallFingerprint("f", `not json!`) {
		t.Fatal("different unparseable arguments must not collide")
	}
	// Integer literals beyond float64 precision must not collapse onto each
	// other (json.Unmarshal into any would round both to the same float64).
	if GeminiToolCallFingerprint("f", `{"id":9007199254740993}`) == GeminiToolCallFingerprint("f", `{"id":9007199254740992}`) {
		t.Fatal("distinct large integers must not fingerprint identically")
	}
	// Number literals keep their exact value across whitespace and key order.
	if GeminiToolCallFingerprint("f", `{"id":9007199254740993}`) != GeminiToolCallFingerprint("f", `{ "id": 9007199254740993 }`) {
		t.Fatal("large integers must survive canonicalization")
	}
	// Trailing content after a JSON value is not canonicalized: it hashes raw,
	// so only byte-identical inputs match.
	if GeminiToolCallFingerprint("f", `{"a":2} trailing`) != GeminiToolCallFingerprint("f", `{"a":2} trailing`) {
		t.Fatal("identical trailing-content inputs must match")
	}
	if GeminiToolCallFingerprint("f", `{"a":2} trailing`) == GeminiToolCallFingerprint("f", `{"a":2}trailing`) {
		t.Fatal("trailing content must fall back to the raw string, not be canonicalized")
	}
}
