package config

import (
	"reflect"
	"slices"
	"testing"
)

func contextEditingPtr(v ...string) *[]string {
	out := slices.Clone(v)
	if out == nil {
		out = []string{}
	}
	return &out
}

// The context_editing capability validates like hosted_tools: every entry must
// name a strategy in the closed set, accepted values are normalized in place
// (trimmed, lowercased, deduplicated, canonically ordered), and a rejected
// entry leaves the field as written.
func TestContextEditingValidation(t *testing.T) {
	cases := []struct {
		name   string
		in     []string
		reject bool
		got    *[]string
	}{
		{
			name: "canonical order regardless of declaration order",
			in:   []string{"compact", " Clear_Tool_Uses ", "clear_thinking", "compact"},
			got:  contextEditingPtr(ContextEditingClearToolUses, ContextEditingClearThinking, ContextEditingCompact),
		},
		{
			name: "stated-empty survives as a non-nil pointer to a non-nil slice",
			in:   []string{},
			got:  contextEditingPtr(),
		},
		{
			name:   "unknown strategy is rejected",
			in:     []string{"clear_tool_uses", "summarize"},
			reject: true,
		},
		{
			name:   "wire-string spelling is not a strategy name",
			in:     []string{"clear_tool_uses_20250919"},
			reject: true,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			caps := &Capabilities{ContextEditing: contextEditingPtr(tc.in...)}
			errs := ValidateCapabilities("test", caps)
			if tc.reject {
				if len(errs) == 0 {
					t.Fatalf("want a rejection, got none (value %v)", *caps.ContextEditing)
				}
				// A rejected field is left exactly as written.
				if !slices.Equal(*caps.ContextEditing, tc.in) {
					t.Fatalf("rejected value was mutated: %v, want %v", *caps.ContextEditing, tc.in)
				}
				return
			}
			if len(errs) != 0 {
				t.Fatalf("unexpected errors: %v", errs)
			}
			if caps.ContextEditing == nil || *caps.ContextEditing == nil || !reflect.DeepEqual(*caps.ContextEditing, *tc.got) {
				t.Fatalf("normalized set = %v, want %v", caps.ContextEditing, *tc.got)
			}
		})
	}
}

// The provider named anthropic defaults to all three strategies; every other
// provider name stays unset (unknown). An operator declaration wins, including
// a stated-empty list (a gateway that strips a strategy).
func TestContextEditingProviderDefault(t *testing.T) {
	yfML := "version: 2\nserver:\n  allow_anonymous: true\nproviders:\n" +
		"  anthropic:\n    keys: [\"k\"]\n" +
		"  openai:\n    keys: [\"k\"]\n" +
		"  stated:\n    endpoint: { base_url: https://example.test }\n    keys: [\"k\"]\n    default_capabilities: { context_editing: [clear_tool_uses] }\n" +
		"  empty:\n    endpoint: { base_url: https://example.test }\n    keys: [\"k\"]\n    default_capabilities: { context_editing: [] }\n" +
		"  other:\n    endpoint: { base_url: https://example.test }\n    keys: [\"k\"]\n    default_capabilities: { tools: true }\n"
	cfg, err := Load([]byte(yfML), LoadOptions{})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	allThree := []string{ContextEditingClearToolUses, ContextEditingClearThinking, ContextEditingCompact}
	if got := cfg.Providers["anthropic"].DefaultCapabilities.ContextEditing; got == nil || !slices.Equal(*got, allThree) {
		t.Errorf("anthropic default context_editing = %v, want %v", got, allThree)
	}
	if got := cfg.Providers["openai"].DefaultCapabilities; got != nil && got.ContextEditing != nil {
		t.Errorf("openai must stay unset, got %v", *got.ContextEditing)
	}
	if got := cfg.Providers["stated"].DefaultCapabilities.ContextEditing; got == nil || !slices.Equal(*got, []string{ContextEditingClearToolUses}) {
		t.Errorf("operator declaration must win, got %v", got)
	}
	if got := cfg.Providers["empty"].DefaultCapabilities.ContextEditing; got == nil || len(*got) != 0 {
		t.Errorf("stated-empty must win over the default, got %v", got)
	}
	if got := cfg.Providers["other"].DefaultCapabilities; got != nil && got.ContextEditing != nil {
		t.Errorf("a non-anthropic provider with other defaults must stay unset, got %v", *got.ContextEditing)
	}
	// The injected slice must not alias the shared providerDefaults table.
	(*cfg.Providers["anthropic"].DefaultCapabilities.ContextEditing)[0] = "tampered"
	fresh, err := Load([]byte("version: 2\nserver:\n  allow_anonymous: true\nproviders:\n  anthropic:\n    keys: [\"k\"]\n"), LoadOptions{})
	if err != nil {
		t.Fatalf("reload: %v", err)
	}
	if got := fresh.Providers["anthropic"].DefaultCapabilities.ContextEditing; !slices.Equal(*got, allThree) {
		t.Errorf("the injected default aliases the providerDefaults table: %v", *got)
	}
}

// Merge, clone and the provenance chain treat context_editing exactly like
// hosted_tools: a non-nil pointer (including stated-empty) overrides, nil
// stays unknown, and every copy is deep.
func TestContextEditingMergeAndClone(t *testing.T) {
	base := &Capabilities{ContextEditing: contextEditingPtr(ContextEditingClearToolUses, ContextEditingCompact)}
	merged := base.Merge(&Capabilities{ContextEditing: contextEditingPtr(ContextEditingClearThinking)})
	if !slices.Equal(*merged.ContextEditing, []string{ContextEditingClearThinking}) {
		t.Fatalf("override must replace the set: %v", *merged.ContextEditing)
	}
	(*merged.ContextEditing)[0] = "tampered"
	if (*base.ContextEditing)[0] != ContextEditingClearToolUses {
		t.Fatalf("Merge aliased the base slice: %v", *base.ContextEditing)
	}
	kept := base.Merge(&Capabilities{})
	if !slices.Equal(*kept.ContextEditing, *base.ContextEditing) {
		t.Fatalf("unset override must keep the base set: %v", *kept.ContextEditing)
	}
	statedEmpty := &Capabilities{ContextEditing: contextEditingPtr()}
	if got := statedEmpty.Merge(nil).ContextEditing; got == nil || len(*got) != 0 {
		t.Fatalf("stated-empty must survive Merge(nil): %v", got)
	}
	cloned := cloneCapabilities(&Capabilities{ContextEditing: base.ContextEditing})
	if !slices.Equal(*cloned.ContextEditing, *base.ContextEditing) {
		t.Fatalf("clone lost the set: %v", *cloned.ContextEditing)
	}
	(*cloned.ContextEditing)[0] = "tampered"
	if (*base.ContextEditing)[0] != ContextEditingClearToolUses {
		t.Fatalf("clone aliased the original slice: %v", *base.ContextEditing)
	}
	if (&Capabilities{ContextEditing: contextEditingPtr()}).SetFields()[0] != "context_editing" {
		t.Fatalf("stated-empty must count as set")
	}
}

// The full precedence chain: embedded table < provider default_capabilities <
// discovery < per-model config, with per-value provenance, exactly like
// hosted_tools. (The chain itself lives in catalog.resolveCaps; this pins the
// config-side merge the chain is built from.)
func TestContextEditingPrecedenceChain(t *testing.T) {
	providerDefault := &Capabilities{ContextEditing: contextEditingPtr(ContextEditingClearToolUses, ContextEditingClearThinking, ContextEditingCompact)}
	discovered := &Capabilities{ContextEditing: contextEditingPtr(ContextEditingClearToolUses, ContextEditingClearThinking)}
	perModel := &Capabilities{ContextEditing: contextEditingPtr(ContextEditingCompact)}

	prov := CapabilityProvenance{}
	caps, prov := (*Capabilities)(nil).MergeTraced(prov, providerDefault, CapabilitySource{Kind: SourceProviderDefault})
	caps, prov = caps.MergeTraced(prov, discovered, CapabilitySource{Kind: SourceDiscovery})
	caps, prov = caps.MergeTraced(prov, perModel, CapabilitySource{Kind: SourceModelConfig})
	if !slices.Equal(*caps.ContextEditing, []string{ContextEditingCompact}) {
		t.Fatalf("per-model config must win: %v", *caps.ContextEditing)
	}
	if s := prov.Source("context_editing"); s == nil || s.Kind != SourceModelConfig {
		t.Fatalf("provenance = %+v, want model_config", s)
	}
	// Without the per-model override, discovery outranks the provider default.
	caps2, prov2 := (*Capabilities)(nil).MergeTraced(nil, providerDefault, CapabilitySource{Kind: SourceProviderDefault})
	caps2, prov2 = caps2.MergeTraced(prov2, discovered, CapabilitySource{Kind: SourceDiscovery})
	if !slices.Equal(*caps2.ContextEditing, []string{ContextEditingClearToolUses, ContextEditingClearThinking}) {
		t.Fatalf("discovery must outrank the provider default: %v", *caps2.ContextEditing)
	}
	if s := prov2.Source("context_editing"); s == nil || s.Kind != SourceDiscovery {
		t.Fatalf("provenance = %+v, want discovery", s)
	}
}
