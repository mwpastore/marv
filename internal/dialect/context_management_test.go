package dialect

import (
	"encoding/json"
	"errors"
	"strings"
	"testing"
)

// WI-14 (issue #151): the translated OpenAI->Anthropic path carries the client's
// context_management ask across instead of dropping it, validates it strictly, and
// keeps clear_thinking first in edits after any rewrite.

func TestTranslateRequestCarriesContextManagement(t *testing.T) {
	body := []byte(`{
		"model": "virtual/coder",
		"messages": [{"role": "user", "content": "Hi"}],
		"context_management": {"edits": [
			{"type": "clear_tool_uses_20250919", "trigger": {"type": "input_tokens", "value": 60000}, "keep": {"type": "tool_uses", "value": 3}},
			{"type": "clear_thinking_20251015", "keep": {"type": "thinking_turns", "value": 1}}
		]}
	}`)
	out, err := TranslateRequest(OpenAI, Anthropic, body, "claude-opus-5-5", nil)
	if err != nil {
		t.Fatalf("TranslateRequest: %v", err)
	}
	var sent struct {
		ContextManagement struct {
			Edits []struct {
				Type string `json:"type"`
			} `json:"edits"`
		} `json:"context_management"`
	}
	if err := json.Unmarshal(out, &sent); err != nil {
		t.Fatalf("decode translated body: %v", err)
	}
	if len(sent.ContextManagement.Edits) != 2 {
		t.Fatalf("expected both edits carried, got %+v", sent.ContextManagement.Edits)
	}
	// clear_thinking must lead even though the client listed it second.
	if sent.ContextManagement.Edits[0].Type != clearThinkingEditType {
		t.Fatalf("clear_thinking must stay first after rewrite, got %q first", sent.ContextManagement.Edits[0].Type)
	}
	if sent.ContextManagement.Edits[1].Type != "clear_tool_uses_20250919" {
		t.Fatalf("unexpected second edit: %q", sent.ContextManagement.Edits[1].Type)
	}
	// The edited values themselves must survive verbatim, not be coerced.
	if !strings.Contains(string(out), `"value":60000`) || !strings.Contains(string(out), `"value":3`) {
		t.Fatalf("trigger/keep values not carried verbatim: %s", out)
	}
}

func TestTranslateRequestCarriesKeepAllString(t *testing.T) {
	// Documented alternative shape: clear_thinking_20251015 takes keep: "all"
	// (keep all thinking blocks). It must reach the upstream intact, not be
	// refused as a non-object keep.
	body := []byte(`{
		"model": "virtual/coder",
		"messages": [{"role": "user", "content": "Hi"}],
		"context_management": {"edits": [{"type": "clear_thinking_20251015", "keep": "all"}]}
	}`)
	out, err := TranslateRequest(OpenAI, Anthropic, body, "claude-opus-5-5", nil)
	if err != nil {
		t.Fatalf("TranslateRequest: %v", err)
	}
	if !strings.Contains(string(out), `"keep":"all"`) {
		t.Fatalf(`keep: "all" not carried intact: %s`, out)
	}
}

func TestTranslateRequestEmptyEditsMarshalAsArray(t *testing.T) {
	// An empty edits list must forward as [], never as null: a nil slice would
	// marshal to "edits": null and Anthropic rejects it.
	body := []byte(`{
		"model": "virtual/coder",
		"messages": [{"role": "user", "content": "Hi"}],
		"context_management": {"edits": []}
	}`)
	out, err := TranslateRequest(OpenAI, Anthropic, body, "claude-opus-5-5", nil)
	if err != nil {
		t.Fatalf("TranslateRequest: %v", err)
	}
	if !strings.Contains(string(out), `"edits":[]`) {
		t.Fatalf(`empty edits must marshal as [], got: %s`, out)
	}
	if strings.Contains(string(out), `"edits":null`) {
		t.Fatalf(`empty edits marshalled as null: %s`, out)
	}
}

func TestTranslateRequestCarriesUnknownContextManagementKeys(t *testing.T) {
	// Unknown top-level keys of the context_management object pass through to the
	// forwarded body untouched; only "edits" is validated and reordered.
	body := []byte(`{
		"model": "virtual/coder",
		"messages": [{"role": "user", "content": "Hi"}],
		"context_management": {"edits": [{"type": "compact_20260112"}], "future_scope": "session"}
	}`)
	out, err := TranslateRequest(OpenAI, Anthropic, body, "claude-opus-5-5", nil)
	if err != nil {
		t.Fatalf("TranslateRequest: %v", err)
	}
	if !strings.Contains(string(out), `"future_scope":"session"`) {
		t.Fatalf("unknown context_management key not carried through: %s", out)
	}
}

func TestTranslateRequestCarriesCompactEdit(t *testing.T) {
	// Until the WI-15 context_editing capability exists, all three strategies are
	// mappable for an Anthropic upstream, including compact_20260112.
	body := []byte(`{
		"model": "virtual/coder",
		"messages": [{"role": "user", "content": "Hi"}],
		"context_management": {"edits": [{"type": "compact_20260112"}]}
	}`)
	out, err := TranslateRequest(OpenAI, Anthropic, body, "claude-opus-5-5", nil)
	if err != nil {
		t.Fatalf("TranslateRequest: %v", err)
	}
	if !strings.Contains(string(out), `"compact_20260112"`) {
		t.Fatalf("compact_20260112 not carried: %s", out)
	}
}

func TestTranslateRequestRefusesMalformedContextManagement(t *testing.T) {
	cases := []struct {
		name       string
		cm         string
		wantSubstr []string
	}{
		{
			name:       "bad trigger value type",
			cm:         `{"edits": [{"type": "clear_tool_uses_20250919", "trigger": {"type": "input_tokens", "value": "many"}}]}`,
			wantSubstr: []string{"clear_tool_uses_20250919", "trigger.value"},
		},
		{
			name:       "keep missing value",
			cm:         `{"edits": [{"type": "clear_thinking_20251015", "keep": {"type": "thinking_turns"}}]}`,
			wantSubstr: []string{"clear_thinking_20251015", "keep.value"},
		},
		{
			name:       "unknown edit type",
			cm:         `{"edits": [{"type": "clear_something_20991231"}]}`,
			wantSubstr: []string{"clear_something_20991231"},
		},
		{
			name:       "edits not an array",
			cm:         `{"edits": {"type": "compact_20260112"}}`,
			wantSubstr: []string{"edits"},
		},
		{
			// {"type": "all"} is NOT a documented keep shape; only the bare string
			// "all" is accepted. Objects still require a numeric value.
			name:       "keep object type all without numeric value",
			cm:         `{"edits": [{"type": "clear_thinking_20251015", "keep": {"type": "all"}}]}`,
			wantSubstr: []string{"clear_thinking_20251015", "keep.value"},
		},
		{
			// json.Unmarshal("null", &float64) succeeds, so the numeric check must
			// go through *float64 to reject an explicit null value.
			name:       "trigger value null",
			cm:         `{"edits": [{"type": "clear_tool_uses_20250919", "trigger": {"type": "input_tokens", "value": null}}]}`,
			wantSubstr: []string{"clear_tool_uses_20250919", "trigger.value"},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			body := []byte(`{"model": "virtual/coder", "messages": [{"role": "user", "content": "Hi"}], "context_management": ` + tc.cm + `}`)
			_, err := TranslateRequest(OpenAI, Anthropic, body, "claude-opus-5-5", nil)
			if err == nil {
				t.Fatalf("expected a named refusal, got nil error")
			}
			if !errors.Is(err, ErrUntranslatable) {
				t.Fatalf("malformed-edit refusal must be ErrUntranslatable, got %T: %v", err, err)
			}
			for _, sub := range tc.wantSubstr {
				if !strings.Contains(err.Error(), sub) {
					t.Fatalf("error %q does not name %q", err, sub)
				}
			}
		})
	}
}

func TestTranslateRequestWithoutContextManagementUntouched(t *testing.T) {
	// Regression: a request that sends none of these fields behaves byte-identically
	// to before WI-14 — no context_management key appears in the translated body.
	body := []byte(`{"model": "virtual/coder", "messages": [{"role": "user", "content": "Hi"}]}`)
	out, err := TranslateRequest(OpenAI, Anthropic, body, "claude-opus-5-5", nil)
	if err != nil {
		t.Fatalf("TranslateRequest: %v", err)
	}
	if strings.Contains(string(out), "context_management") {
		t.Fatalf("unexpected context_management in translated body: %s", out)
	}
}

func TestRequestAsksContextManagement(t *testing.T) {
	if RequestAsksContextManagement([]byte(`{"messages":[]}`)) {
		t.Fatal("no context_management: expected false")
	}
	if RequestAsksContextManagement([]byte(`{"context_management": null}`)) {
		t.Fatal("null context_management: expected false")
	}
	if !RequestAsksContextManagement([]byte(`{"context_management": {"edits": []}}`)) {
		t.Fatal("present context_management: expected true")
	}
}

func TestAppliedEditsRelayGatedOnClientAsk(t *testing.T) {
	anthResp := []byte(`{
		"id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
		"content": [{"type": "text", "text": "Hello"}],
		"stop_reason": "end_turn", "stop_sequence": null,
		"usage": {"input_tokens": 1234, "output_tokens": 5},
		"context_management": {"applied_edits": [{"type": "clear_tool_uses_20250919", "cleared_tool_uses": 2}]}
	}`)

	// Client asked: the report goes in the body under the same Anthropic key.
	asked, err := TranslateResponseWithAsk(Anthropic, OpenAI, anthResp, "virtual/coder", true)
	if err != nil {
		t.Fatalf("TranslateResponseWithAsk: %v", err)
	}
	var out struct {
		ContextManagement struct {
			AppliedEdits []struct {
				Type string `json:"type"`
			} `json:"applied_edits"`
		} `json:"context_management"`
	}
	if err := json.Unmarshal(asked, &out); err != nil {
		t.Fatalf("decode: %v", err)
	}
	if len(out.ContextManagement.AppliedEdits) != 1 || out.ContextManagement.AppliedEdits[0].Type != "clear_tool_uses_20250919" {
		t.Fatalf("applied_edits not relayed in body: %s", asked)
	}

	// Client did not ask: strict SDK validators must not see an unknown top-level key.
	unasked, err := TranslateResponseWithAsk(Anthropic, OpenAI, anthResp, "virtual/coder", false)
	if err != nil {
		t.Fatalf("TranslateResponseWithAsk: %v", err)
	}
	if strings.Contains(string(unasked), "context_management") {
		t.Fatalf("applied_edits leaked into body for a client that did not ask: %s", unasked)
	}

	// The report is still extractable for the header/decision-record path.
	applied, ok := AppliedContextEdits(anthResp)
	if !ok || !strings.Contains(string(applied), "clear_tool_uses_20250919") {
		t.Fatalf("AppliedContextEdits: ok=%v applied=%s", ok, applied)
	}
	if _, ok := AppliedContextEdits([]byte(`{"type":"message","content":[],"usage":{}}`)); ok {
		t.Fatal("absent report must not be an error, but must report ok=false")
	}
}
func TestStreamTranslatorCapturesAppliedEdits(t *testing.T) {
	// The OpenAI stream protocol has no slot for the report; the translator must at
	// least capture it so the proxy can name it in the log and decision record.
	tr, err := NewStreamTranslator(Anthropic, OpenAI, "virtual/coder", false)
	if err != nil {
		t.Fatalf("NewStreamTranslator: %v", err)
	}
	events := [][]byte{
		[]byte(`{"type":"message_start","message":{"id":"msg_1","model":"claude-opus-5-5","usage":{"input_tokens":10,"output_tokens":0}}}`),
		[]byte(`{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}`),
		[]byte(`{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hi"}}`),
		[]byte(`{"type":"content_block_stop","index":0}`),
		[]byte(`{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":3},"context_management":{"applied_edits":[{"type":"clear_thinking_20251015"}]}}`),
		[]byte(`{"type":"message_stop"}`),
	}
	for _, ev := range events {
		if _, _, err := tr.Feed("", ev); err != nil {
			t.Fatalf("Feed: %v", err)
		}
	}
	rep, ok := tr.(interface {
		ContextReport() (json.RawMessage, bool)
	})
	if !ok {
		t.Fatal("stream translator does not expose ContextReport")
	}
	applied, has := rep.ContextReport()
	if !has || !strings.Contains(string(applied), "clear_thinking_20251015") {
		t.Fatalf("ContextReport: has=%v applied=%s", has, applied)
	}
}
