package catalog

import (
	"slices"
	"testing"

	"github.com/mwpastore/marv/internal/config"
)

// Discovery maps Anthropic's capabilities.context_management states object onto
// the context_editing capability (issue #152). The shape was verified against
// the live Models API on 2026-12-21; the discriminating case is
// compact_20260112 stated false on claude-opus-4-5-20251101 and
// claude-haiku-4-5-20251001 while everything else is true: a per-strategy
// false resolves to stated unsupported (the strategy is simply absent from the
// set), never unknown, and the mapped set outranks the provider default.
func TestParseModelsResponseContextManagement(t *testing.T) {
	body := []byte(`{"data":[
	  {"id":"full","capabilities":{"context_management":{"supported":true,
	     "clear_tool_uses_20250919":{"supported":true},
	     "clear_thinking_20251015":{"supported":true},
	     "compact_20260112":{"supported":true}}}},
	  {"id":"no-compact","capabilities":{"context_management":{"supported":true,
	     "clear_tool_uses_20250919":{"supported":true},
	     "clear_thinking_20251015":{"supported":true},
	     "compact_20260112":{"supported":false}}}},
	  {"id":"gate-false","capabilities":{"context_management":{"supported":false,
	     "clear_tool_uses_20250919":{"supported":true}}}},
	  {"id":"gate-true-no-strategies","capabilities":{"context_management":{"supported":true}}},
	  {"id":"gate-unstated","capabilities":{"context_management":{"clear_tool_uses_20250919":{"supported":true}}}},
	  {"id":"malformed-member","capabilities":{"context_management":{"supported":true,
	     "clear_tool_uses_20250919":{"supported":true},
	     "clear_thinking_20251015":7,
	     "compact_20260112":{"supported":"yes"}}}},
	  {"id":"foreign-object","capabilities":{"context_management":7}},
	  {"id":"absent"}
	],"has_more":false}`)

	models, _, _, err := parseModelsResponse(body)
	if err != nil {
		t.Fatalf("parseModelsResponse: %v", err)
	}
	allThree := []string{config.ContextEditingClearToolUses, config.ContextEditingClearThinking, config.ContextEditingCompact}
	cases := []struct {
		id   string
		want *[]string // nil = must stay unknown
	}{
		{"full", &allThree},
		// The discriminating live case: compact stated false drops out of the
		// set; the remaining strategies are stated, so the set is stated too.
		{"no-compact", ptr([]string{config.ContextEditingClearToolUses, config.ContextEditingClearThinking})},
		// The overall gate stated false is vendor knowledge: a stated-empty
		// set, never unknown, whatever the strategy members say.
		{"gate-false", ptr([]string{})},
		// Gate stated true with no strategy member stated: unknown, like
		// effort.supported=true with no per-level flags.
		{"gate-true-no-strategies", nil},
		// An unstated gate leaves the field unknown even with a strategy stated.
		{"gate-unstated", nil},
		// A malformed member degrades only what that member states: the two
		// well-formed strategies still map.
		{"malformed-member", ptr([]string{config.ContextEditingClearToolUses})},
		{"foreign-object", nil},
		{"absent", nil},
	}
	for _, tc := range cases {
		m, ok := models[tc.id]
		if !ok {
			t.Fatalf("%s missing from parsed list", tc.id)
		}
		got := m.capabilities
		var gotSet *[]string
		if got != nil {
			gotSet = got.ContextEditing
		}
		if tc.want == nil {
			if gotSet != nil {
				t.Errorf("%s: context_editing = %v, want unknown (nil)", tc.id, *gotSet)
			}
			continue
		}
		if gotSet == nil || !slices.Equal(*gotSet, *tc.want) {
			t.Errorf("%s: context_editing = %v, want %v", tc.id, gotSet, *tc.want)
		}
	}
}

// The mapped set carries discovery provenance and outranks the provider
// default (the anthropic all-three default), while a per-model override still
// outranks discovery — the same chain hosted_tools resolves through.
func TestResolveCapsContextEditingPrecedence(t *testing.T) {
	discovered := &config.Capabilities{ContextEditing: ptr([]string{config.ContextEditingClearToolUses})}
	pCfg := &config.ProviderConfig{
		DefaultCapabilities: &config.Capabilities{
			ContextEditing: ptr([]string{config.ContextEditingClearToolUses, config.ContextEditingClearThinking, config.ContextEditingCompact}),
		},
	}

	caps, prov := resolveCaps(pCfg, "m", "m", discovered)
	if !slices.Equal(*caps.ContextEditing, []string{config.ContextEditingClearToolUses}) {
		t.Fatalf("discovery must outrank the provider default: %v", *caps.ContextEditing)
	}
	if s := prov.Source("context_editing"); s == nil || s.Kind != config.SourceDiscovery {
		t.Fatalf("provenance = %+v, want discovery", s)
	}

	pCfg.Models = map[string]*config.ModelOverrideCfg{
		"m": {Capabilities: &config.Capabilities{ContextEditing: ptr([]string{config.ContextEditingCompact})}},
	}
	caps, prov = resolveCaps(pCfg, "m", "m", discovered)
	if !slices.Equal(*caps.ContextEditing, []string{config.ContextEditingCompact}) {
		t.Fatalf("per-model config must win: %v", *caps.ContextEditing)
	}
	if s := prov.Source("context_editing"); s == nil || s.Kind != config.SourceModelConfig {
		t.Fatalf("provenance = %+v, want model_config", s)
	}

	// No discovery: the provider default stands with its own provenance.
	caps, prov = resolveCaps(pCfg, "other", "other", nil)
	if !slices.Equal(*caps.ContextEditing, []string{config.ContextEditingClearToolUses, config.ContextEditingClearThinking, config.ContextEditingCompact}) {
		t.Fatalf("provider default must stand: %v", *caps.ContextEditing)
	}
	if s := prov.Source("context_editing"); s == nil || s.Kind != config.SourceProviderDefault {
		t.Fatalf("provenance = %+v, want provider_default", s)
	}
}

// A context_editing capability never prunes: CheckCapabilities ignores it in
// every direction, so an unknown, stated-empty or populated set cannot reject
// or move a route (the fail-open property issue #152 relies on; the named 400
// for an edit no candidate can serve is the context-management path's own
// behaviour, WI-14/16, not a capability check).
func TestContextEditingNeverPrunes(t *testing.T) {
	req := RequestCapabilities{HasTools: true, HasImages: true, HasStructuredOutput: true, EstimatedInputTokens: 1000}
	for _, set := range []*[]string{nil, ptr([]string{}), ptr([]string{config.ContextEditingClearToolUses, config.ContextEditingClearThinking, config.ContextEditingCompact})} {
		caps := &config.Capabilities{ContextEditing: set}
		if err := CheckCapabilities(caps, req); err != nil {
			t.Errorf("context_editing %v must never reject: %v", set, err)
		}
	}
}
