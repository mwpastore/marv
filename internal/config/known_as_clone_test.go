package config

import "testing"

// TestClonePreservesKnownAs checks Clone keeps the known_as identity hint on
// model override entries (the composite literal in clone.go would silently
// drop a field added without copying it).
func TestClonePreservesKnownAs(t *testing.T) {
	cfg := &Config{
		Providers: map[string]*ProviderConfig{
			"azure": {
				Models: map[string]*ModelOverrideCfg{
					"az-deployment-7f3a": {
						Capabilities: &Capabilities{Vision: boolPtrTrue()},
						KnownAs:      "claude-opus-5-5",
					},
					"no-hint": {Capabilities: &Capabilities{Tools: boolPtrTrue()}},
				},
			},
		},
	}
	cloned := cfg.Clone()
	m := cloned.Providers["azure"].Models["az-deployment-7f3a"]
	if m == nil || m.KnownAs != "claude-opus-5-5" {
		t.Fatalf("Clone must preserve KnownAs, got %+v", m)
	}
	if m.Capabilities == nil || m.Capabilities.Vision == nil || !*m.Capabilities.Vision {
		t.Fatalf("Clone must deep-copy capabilities, got %+v", m.Capabilities)
	}
	// Mutating the clone must not touch the original (deep-copy guarantee).
	cloned.Providers["azure"].Models["az-deployment-7f3a"].KnownAs = "changed"
	if cfg.Providers["azure"].Models["az-deployment-7f3a"].KnownAs != "claude-opus-5-5" {
		t.Fatalf("clone must not alias the original entry")
	}
	if nh := cloned.Providers["azure"].Models["no-hint"]; nh == nil || nh.KnownAs != "" {
		t.Fatalf("unset KnownAs must clone as empty, got %+v", nh)
	}
}

func boolPtrTrue() *bool { b := true; return &b }
