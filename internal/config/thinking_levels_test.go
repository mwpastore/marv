package config

import (
	"encoding/json"
	"reflect"
	"slices"
	"strings"
	"testing"

	yaml "go.yaml.in/yaml/v4"
)

// thinkingLevelsPtr builds the Capabilities.ThinkingLevels pointer form: a
// call with no arguments yields the stated-empty shape (pointer to a non-nil
// empty slice), which is how "the model states it accepts no levels" is
// spelled in tests and configs (issue #73).
func thinkingLevelsPtr(levels ...string) *[]string {
	v := []string{}
	if len(levels) > 0 {
		v = levels
	}
	return &v
}

func thinkingLevelsCfg(levels string) []byte {
	return []byte(`
version: 2
server:
  allow_anonymous: true
providers:
  p:
    endpoint:
      base_url: http://127.0.0.1:1
    keys: ["k"]
    passthrough: ["m"]
    default_capabilities:
      thinking_levels: [` + levels + `]
    models:
      m:
        capabilities:
          thinking_levels: [` + levels + `]
`)
}

func TestThinkingLevelsValidation(t *testing.T) {
	t.Run("valid levels load and are preserved", func(t *testing.T) {
		cfg, err := Load(thinkingLevelsCfg("low, medium, xhigh"), LoadOptions{})
		if err != nil {
			t.Fatalf("valid thinking_levels rejected: %v", err)
		}
		got := cfg.Providers["p"].Models["m"].Capabilities.ThinkingLevels
		if got == nil || len(*got) != 3 || (*got)[0] != "low" || (*got)[2] != "xhigh" {
			t.Fatalf("thinking_levels not preserved: %v", got)
		}
	})

	t.Run("unknown level name is rejected", func(t *testing.T) {
		_, err := Load(thinkingLevelsCfg("low, ultra"), LoadOptions{})
		if err == nil || !strings.Contains(err.Error(), "unknown thinking level") ||
			!strings.Contains(err.Error(), "models.m.capabilities") {
			t.Fatalf("want unknown-thinking-level error naming the field, got: %v", err)
		}
	})

	// An explicit empty list states the model accepts no thinking levels
	// (issue #73): legal, and it stays a stated-empty set, not unknown.
	t.Run("empty list is accepted as stated-empty", func(t *testing.T) {
		cfg, err := Load(thinkingLevelsCfg(""), LoadOptions{})
		if err != nil {
			t.Fatalf("explicit empty thinking_levels rejected: %v", err)
		}
		for _, caps := range []*Capabilities{
			cfg.Providers["p"].DefaultCapabilities,
			cfg.Providers["p"].Models["m"].Capabilities,
		} {
			if caps.ThinkingLevels == nil || *caps.ThinkingLevels == nil {
				t.Fatalf("stated-empty must survive as a non-nil pointer to a non-nil slice, got %v", caps.ThinkingLevels)
			}
			if len(*caps.ThinkingLevels) != 0 {
				t.Fatalf("stated-empty must hold no levels, got %q", *caps.ThinkingLevels)
			}
		}
	})

	// A none-only set declares no usable level; it normalizes onto the
	// stated-empty form (owner decision).
	t.Run("none-only set normalizes to stated-empty", func(t *testing.T) {
		cfg, err := Load(thinkingLevelsCfg("none"), LoadOptions{})
		if err != nil {
			t.Fatalf("none-only thinking_levels rejected: %v", err)
		}
		got := cfg.Providers["p"].Models["m"].Capabilities.ThinkingLevels
		if got == nil || *got == nil || len(*got) != 0 {
			t.Fatalf("none-only set must normalize to stated-empty, got %v", got)
		}
	})

	t.Run("valid sets are normalized in place", func(t *testing.T) {
		cfg, err := Load(thinkingLevelsCfg("XHIGH, ' low ', xhigh, Medium"), LoadOptions{})
		if err != nil {
			t.Fatalf("mixed-case/duplicate levels should load after normalization: %v", err)
		}
		got := cfg.Providers["p"].Models["m"].Capabilities.ThinkingLevels
		if got == nil || len(*got) != 3 || (*got)[0] != "low" || (*got)[1] != "medium" || (*got)[2] != "xhigh" {
			t.Fatalf("loaded levels not normalized/sorted: %q", got)
		}
		def := cfg.Providers["p"].DefaultCapabilities.ThinkingLevels
		if def == nil || len(*def) != 3 || (*def)[0] != "low" || (*def)[2] != "xhigh" {
			t.Fatalf("default_capabilities levels not normalized: %q", def)
		}
	})
}

func TestThinkingLevelsMergeClones(t *testing.T) {
	yes := true
	base := &Capabilities{Reasoning: &yes, ThinkingLevels: &[]string{"low", "high"}}
	override := &Capabilities{ThinkingLevels: &[]string{"medium"}}
	merged := base.Merge(override)
	if merged.ThinkingLevels == nil || len(*merged.ThinkingLevels) != 1 || (*merged.ThinkingLevels)[0] != "medium" {
		t.Fatalf("override must replace the level set: %v", merged.ThinkingLevels)
	}
	(*merged.ThinkingLevels)[0] = "tampered"
	if (*override.ThinkingLevels)[0] != "medium" || (*base.ThinkingLevels)[0] != "low" {
		t.Fatal("Merge must deep-copy the thinking_levels slice")
	}
	// A nil override keeps the base levels but never aliases their backing array:
	// mutating the result must not corrupt the base.
	got := base.Merge(&Capabilities{})
	if got.ThinkingLevels == nil || len(*got.ThinkingLevels) != 2 {
		t.Fatalf("unset override must keep the base levels: %v", got.ThinkingLevels)
	}
	(*got.ThinkingLevels)[0] = "tampered"
	if (*base.ThinkingLevels)[0] != "low" {
		t.Fatal("Merge aliased the base slice when the override left thinking_levels unset")
	}

	// A stated-empty override (pointer to empty) is a set value: it replaces
	// the base set and records provenance like any other override, so an
	// operator's explicit "no levels" is never swallowed (issue #73).
	statedEmpty := &Capabilities{ThinkingLevels: &[]string{}}
	kept := base.Merge(statedEmpty)
	if kept.ThinkingLevels == nil || len(*kept.ThinkingLevels) != 0 {
		t.Fatalf("stated-empty override must replace the base set, got %v", kept.ThinkingLevels)
	}
	if _, p := kept.MergeTraced(nil, statedEmpty, CapabilitySource{Kind: SourceModelConfig}); len(p) != 1 {
		t.Fatalf("stated-empty override must record provenance for thinking_levels, got %+v", p)
	}
	// The stated-empty result must not alias the override's slice.
	(*kept.ThinkingLevels) = append(*kept.ThinkingLevels, "tampered")
	if len(*statedEmpty.ThinkingLevels) != 0 {
		t.Fatalf("Merge aliased the stated-empty override slice: %v", *statedEmpty.ThinkingLevels)
	}

	// A stated-empty BASE is a set value too: Merge(nil) and an unset override
	// keep it stated-empty (the base arm must not collapse it to unknown), and
	// a populated override still wins over it.
	for name, m := range map[string]*Capabilities{
		"nil override":   statedEmpty.Merge(nil),
		"empty override": statedEmpty.Merge(&Capabilities{}),
	} {
		if m.ThinkingLevels == nil || *m.ThinkingLevels == nil || len(*m.ThinkingLevels) != 0 {
			t.Fatalf("%s: stated-empty base must survive stated-empty, got %v", name, m.ThinkingLevels)
		}
	}
	rev := statedEmpty.Merge(&Capabilities{ThinkingLevels: &[]string{"low"}})
	if rev.ThinkingLevels == nil || len(*rev.ThinkingLevels) != 1 || (*rev.ThinkingLevels)[0] != "low" {
		t.Fatalf("populated override must win over a stated-empty base, got %v", rev.ThinkingLevels)
	}

	// Clone keeps stated-empty distinct from unknown and never aliases the
	// source: the stated-empty clone gets its own pointer and slice, so
	// mutating it cannot reach back into the original.
	cloned := cloneCapabilities(base)
	if cloned.ThinkingLevels == nil || len(*cloned.ThinkingLevels) != 2 {
		t.Fatalf("Clone lost the base levels: %v", cloned.ThinkingLevels)
	}
	sc := cloneCapabilities(statedEmpty)
	if sc.ThinkingLevels == nil || len(*sc.ThinkingLevels) != 0 {
		t.Fatalf("Clone must preserve stated-empty, got %v", sc.ThinkingLevels)
	}
	if sc.ThinkingLevels == statedEmpty.ThinkingLevels {
		t.Fatal("Clone must not alias the stated-empty pointer")
	}
	*sc.ThinkingLevels = append(*sc.ThinkingLevels, "tampered")
	if len(*statedEmpty.ThinkingLevels) != 0 {
		t.Fatalf("Clone aliased the stated-empty slice: %v", *statedEmpty.ThinkingLevels)
	}
	unknown := cloneCapabilities(&Capabilities{})
	if unknown.ThinkingLevels != nil {
		t.Fatalf("Clone of an unknown set must stay nil, got %v", *unknown.ThinkingLevels)
	}
}

// Stated-empty round-trips through both wire formats: a pointer to an empty
// slice marshals as [] (never omitted, never null) and decodes back as a
// non-nil pointer to an empty slice, while nil stays unknown (omitted/absent).
func TestThinkingLevelsStatedEmptyRoundTrip(t *testing.T) {
	statedEmpty := &Capabilities{ThinkingLevels: &[]string{}}

	b, err := json.Marshal(statedEmpty)
	if err != nil {
		t.Fatal(err)
	}
	if got := string(b); !strings.Contains(got, `"thinking_levels":[]`) {
		t.Fatalf("stated-empty must marshal as []: %s", got)
	}
	var decoded Capabilities
	if err := json.Unmarshal([]byte(`{"thinking_levels":[]}`), &decoded); err != nil {
		t.Fatal(err)
	}
	if decoded.ThinkingLevels == nil {
		t.Fatal(`JSON [] must decode as stated-empty (non-nil pointer), got nil`)
	}
	if len(*decoded.ThinkingLevels) != 0 {
		t.Fatalf(`JSON [] must decode to an empty slice, got %q`, *decoded.ThinkingLevels)
	}
	nilJSON, _ := json.Marshal(&Capabilities{})
	if got := string(nilJSON); strings.Contains(got, "thinking_levels") {
		t.Fatalf("nil must be omitted from JSON, got %s", got)
	}

	yb, err := yaml.Marshal(statedEmpty)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(yb), "thinking_levels: []") {
		t.Fatalf("stated-empty must marshal as []: %q", string(yb))
	}
	var ydec Capabilities
	if err := yaml.Unmarshal([]byte("thinking_levels: []\n"), &ydec); err != nil {
		t.Fatal(err)
	}
	if ydec.ThinkingLevels == nil {
		t.Fatal("YAML [] must decode as stated-empty (non-nil pointer), got nil")
	}
	if len(*ydec.ThinkingLevels) != 0 {
		t.Fatalf("YAML [] must decode to an empty slice, got %q", *ydec.ThinkingLevels)
	}
	nyb, _ := yaml.Marshal(&Capabilities{})
	if got := string(nyb); strings.Contains(got, "thinking_levels") {
		t.Fatalf("nil must be omitted from YAML, got %q", got)
	}

	// A populated set round-trips through both wire formats with order and
	// content intact.
	pop := &Capabilities{ThinkingLevels: &[]string{"medium", "xhigh"}}
	pb, err := json.Marshal(pop)
	if err != nil {
		t.Fatal(err)
	}
	var pdec Capabilities
	if err := json.Unmarshal(pb, &pdec); err != nil {
		t.Fatal(err)
	}
	if pdec.ThinkingLevels == nil || !slices.Equal(*pdec.ThinkingLevels, []string{"medium", "xhigh"}) {
		t.Fatalf("JSON round-trip lost the populated set: %v", pdec.ThinkingLevels)
	}
	pyb, err := yaml.Marshal(pop)
	if err != nil {
		t.Fatal(err)
	}
	var pydec Capabilities
	if err := yaml.Unmarshal(pyb, &pydec); err != nil {
		t.Fatal(err)
	}
	if pydec.ThinkingLevels == nil || !slices.Equal(*pydec.ThinkingLevels, []string{"medium", "xhigh"}) {
		t.Fatalf("YAML round-trip lost the populated set: %v", pydec.ThinkingLevels)
	}
}

// A stated-empty set marshals as [] — never null, never omitted — at every
// canonical producer: the validator (both spellings), Merge's base and
// override arms, and Clone. A pointer whose slice is nil is still a set
// value, so it too lands on []: the same no-null invariant hosted_tools
// pins in request_forms_test.go.
func TestThinkingLevelsStatedEmptyMarshalsAsEmptyArray(t *testing.T) {
	explicit := &Capabilities{ThinkingLevels: &[]string{}}
	if errs := ValidateCapabilityLevels("p", explicit); len(errs) != 0 {
		t.Fatalf("explicit empty set rejected: %v", errs)
	}
	noneOnly := &Capabilities{ThinkingLevels: &[]string{"NONE"}}
	if errs := ValidateCapabilityLevels("p", noneOnly); len(errs) != 0 {
		t.Fatalf("none-only set rejected: %v", errs)
	}
	var nilSlice []string
	for name, c := range map[string]*Capabilities{
		"validator explicit empty": explicit,
		"validator none-only":      noneOnly,
		"merge base":               (&Capabilities{ThinkingLevels: &nilSlice}).Merge(nil),
		"merge override":           (&Capabilities{}).Merge(&Capabilities{ThinkingLevels: &nilSlice}),
		"clone":                    cloneCapabilities(&Capabilities{ThinkingLevels: &nilSlice}),
	} {
		if c.ThinkingLevels == nil || *c.ThinkingLevels == nil {
			t.Fatalf("%s: stated-empty lost its set value", name)
		}
		if b, err := json.Marshal(c); err != nil || string(b) != `{"thinking_levels":[]}` {
			t.Fatalf("%s: marshals as %s (%v), want {\"thinking_levels\":[]}", name, b, err)
		}
	}
}

// Validation is side-effect free on failure: an in-memory struct that fails
// keeps its raw pointer, so re-validating it reproduces the same errors
// instead of silently passing.
func TestValidateCapabilityLevelsSideEffectFreeOnFailure(t *testing.T) {
	raw := []string{"LOW", "ultra"}
	bad := &Capabilities{ThinkingLevels: &raw}
	if errs := ValidateCapabilityLevels("p", bad); len(errs) != 1 {
		t.Fatalf("unknown level: want one error, got %v", errs)
	}
	if !reflect.DeepEqual(*bad.ThinkingLevels, raw) {
		t.Fatalf("failed validation mutated the set: %q", *bad.ThinkingLevels)
	}
	if again := ValidateCapabilityLevels("p", bad); len(again) != 1 {
		t.Fatalf("second validation must fail identically, got: %v", again)
	}

	// Both stated-empty spellings are accepted and land on one value.
	empty := &Capabilities{ThinkingLevels: &[]string{}}
	if errs := ValidateCapabilityLevels("p", empty); len(errs) != 0 {
		t.Fatalf("explicit empty set rejected: %v", errs)
	}
	if empty.ThinkingLevels == nil || len(*empty.ThinkingLevels) != 0 {
		t.Fatalf("explicit empty set must stay stated-empty: %v", empty.ThinkingLevels)
	}
	noneOnly := &Capabilities{ThinkingLevels: &[]string{"NONE"}}
	if errs := ValidateCapabilityLevels("p", noneOnly); len(errs) != 0 {
		t.Fatalf("none-only set rejected: %v", errs)
	}
	if noneOnly.ThinkingLevels == nil || len(*noneOnly.ThinkingLevels) != 0 {
		t.Fatalf("none-only set must normalize to stated-empty: %v", noneOnly.ThinkingLevels)
	}
	if again := ValidateCapabilityLevels("p", noneOnly); len(again) != 0 {
		t.Fatalf("stated-empty must re-validate cleanly, got: %v", again)
	}

	okCaps := &Capabilities{ThinkingLevels: &[]string{" XHIGH ", "low", "xhigh"}}
	if errs := ValidateCapabilityLevels("p", okCaps); len(errs) != 0 {
		t.Fatalf("valid set rejected: %v", errs)
	}
	if want := []string{"low", "xhigh"}; !reflect.DeepEqual(*okCaps.ThinkingLevels, want) {
		t.Fatalf("accepted set not normalized in place: %q", *okCaps.ThinkingLevels)
	}
}

// A mixed set keeps "none" alongside real levels (pre-existing behavior): only
// a fully none-only or empty set folds onto stated-empty.
func TestValidateCapabilityLevelsMixedNoneKept(t *testing.T) {
	caps := &Capabilities{ThinkingLevels: &[]string{"none", "LOW"}}
	if errs := ValidateCapabilityLevels("p", caps); len(errs) != 0 {
		t.Fatalf("mixed none+level set rejected: %v", errs)
	}
	if want := []string{"none", "low"}; !reflect.DeepEqual(*caps.ThinkingLevels, want) {
		t.Fatalf("mixed set not normalized in place: %q", *caps.ThinkingLevels)
	}
}
