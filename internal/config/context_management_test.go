package config

import "testing"

// WI-16 (issue #153): the opt-in surface defaults to off everywhere — the
// owner's call on the reopened default is pending (design section 10), so off
// is the safe value. The `:clear-stale` client modifier is a one-way ratchet:
// it may move allow → on and can never move off → on.
func TestResolveContextManagementDefaultsOffAndRatchet(t *testing.T) {
	cases := []struct {
		name       string
		cfg        *ContextManagementCfg
		providerLo bool
		clearStale bool
		wantMode   string
		wantCol    string
		wantGate   int
		wantFloorT int
	}{
		{"unset is off", nil, false, false, ContextManagementModeOff, ContextColumnManaged, 85, 0},
		{"explicit off", &ContextManagementCfg{Mode: ContextManagementModeOff}, false, false, ContextManagementModeOff, ContextColumnManaged, 85, 0},
		{"allow stays allow", &ContextManagementCfg{Mode: ContextManagementModeAllow}, false, false, ContextManagementModeAllow, ContextColumnManaged, 85, 0},
		{"on stays on", &ContextManagementCfg{Mode: ContextManagementModeOn}, true, false, ContextManagementModeOn, ContextColumnLocal, 0, 2000},
		{"modifier moves allow to on", &ContextManagementCfg{Mode: ContextManagementModeAllow}, false, true, ContextManagementModeOn, ContextColumnManaged, 85, 0},
		{"modifier never moves off to on", &ContextManagementCfg{Mode: ContextManagementModeOff}, false, true, ContextManagementModeOff, ContextColumnManaged, 85, 0},
		{"local provider derives local column", nil, true, false, ContextManagementModeOff, ContextColumnLocal, 0, 2000},
		{"column override wins", &ContextManagementCfg{Mode: ContextManagementModeOn, Defaults: &ContextEmulateDefaults{Column: ContextColumnManaged}}, true, false, ContextManagementModeOn, ContextColumnManaged, 85, 0},
		{"per-route economics override", &ContextManagementCfg{Mode: ContextManagementModeOn, Defaults: &ContextEmulateDefaults{KeepRecent: intPtr(5), FloorTokens: intPtr(50)}}, false, false, ContextManagementModeOn, ContextColumnManaged, 85, 50},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := ResolveContextManagement(tc.cfg, tc.providerLo, tc.clearStale)
			if got.Mode != tc.wantMode {
				t.Errorf("mode = %q, want %q", got.Mode, tc.wantMode)
			}
			if got.Column != tc.wantCol {
				t.Errorf("column = %q, want %q", got.Column, tc.wantCol)
			}
			if got.GatePct != tc.wantGate {
				t.Errorf("gate = %d, want %d", got.GatePct, tc.wantGate)
			}
			if got.FloorTokens != tc.wantFloorT {
				t.Errorf("floor tokens = %d, want %d", got.FloorTokens, tc.wantFloorT)
			}
		})
	}
	// Keep_recent override survives resolution.
	got := ResolveContextManagement(&ContextManagementCfg{Mode: ContextManagementModeOn, Defaults: &ContextEmulateDefaults{KeepRecent: intPtr(5)}}, false, false)
	if got.KeepRecent != 5 {
		t.Errorf("keep recent = %d, want 5", got.KeepRecent)
	}
}

func TestValidateContextManagement(t *testing.T) {
	if errs := ValidateContextManagement("p", nil); len(errs) != 0 {
		t.Fatalf("nil cfg must validate: %v", errs)
	}
	bad := &ContextManagementCfg{Mode: "sometimes"}
	if errs := ValidateContextManagement("p", bad); len(errs) == 0 {
		t.Fatal("unknown mode must fail validation")
	}
	badCol := &ContextManagementCfg{Mode: ContextManagementModeOn, Defaults: &ContextEmulateDefaults{Column: "cloud"}}
	if errs := ValidateContextManagement("p", badCol); len(errs) == 0 {
		t.Fatal("unknown column must fail validation")
	}
	badPct := &ContextManagementCfg{Mode: ContextManagementModeOn, Defaults: &ContextEmulateDefaults{TargetPct: intPtr(150)}}
	if errs := ValidateContextManagement("p", badPct); len(errs) == 0 {
		t.Fatal("out-of-range percent must fail validation")
	}
}

func TestMergeContextManagement(t *testing.T) {
	base := &ContextManagementCfg{Mode: ContextManagementModeAllow, Defaults: &ContextEmulateDefaults{KeepRecent: intPtr(2)}}
	merged := MergeContextManagement(base, &ContextManagementCfg{Mode: ContextManagementModeOn})
	if merged.Mode != ContextManagementModeOn {
		t.Errorf("mode = %q, want on", merged.Mode)
	}
	if merged.Defaults == nil || *merged.Defaults.KeepRecent != 2 {
		t.Errorf("base defaults must survive: %+v", merged.Defaults)
	}
	// Merging must not alias the base's backing arrays.
	if merged == base {
		t.Error("merge must return a new config")
	}
}
