package control

import (
	"encoding/json"
	"testing"

	"github.com/mwpastore/marv/internal/telemetry"
)

// The decision summary carries the context-management fields verbatim, so
// control-plane consumers can see who performed the editing (context_source),
// what the emulation pass cleared, and the client's :clear-stale ratchet.
func TestSanitizeDecisionsCarriesContextFields(t *testing.T) {
	rec := telemetry.DecisionRecord{
		RequestID:          "r1",
		ContextManagement:  "emulated;cleared=2;tokens=900",
		ContextSource:      telemetry.ContextSourceEmulated,
		ClearStale:         true,
		ClearedToolUses:    2,
		ClearedInputTokens: 900,
		CacheReadTokens:    1234,
	}
	out := sanitizeDecisions([]telemetry.DecisionRecord{rec})
	if len(out) != 1 {
		t.Fatalf("want 1 summary, got %d", len(out))
	}
	got := out[0]
	if got.ContextSource != telemetry.ContextSourceEmulated || got.ClearedToolUses != 2 ||
		got.ClearedInputTokens != 900 || got.CacheReadTokens != 1234 || !got.ClearStale {
		t.Errorf("summary lost context fields: %+v", got)
	}
	// The fields survive JSON encoding under their documented names.
	raw, err := json.Marshal(got)
	if err != nil {
		t.Fatal(err)
	}
	var back map[string]any
	if err := json.Unmarshal(raw, &back); err != nil {
		t.Fatal(err)
	}
	for _, key := range []string{"context_source", "clear_stale", "cleared_tool_uses", "cleared_input_tokens", "cache_read_tokens"} {
		if _, ok := back[key]; !ok {
			t.Errorf("summary JSON missing %q: %s", key, raw)
		}
	}
}
