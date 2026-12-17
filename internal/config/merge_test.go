package config

import (
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

const mergeBase = `
version: 2
server:
  allow_anonymous: true
  listen: ":8080"
providers:
  p:
    endpoint:
      base_url: http://127.0.0.1:1
    keys: ["${env.BASE_KEY}"]
    discover: true
    gpu_pool: big
    passthrough: ["m", "n"]
    default_capabilities: &caps
      vision: true
      context_window: 8192
      thinking_levels: [low, medium, high]
    models:
      m:
        capabilities: *caps
  q:
    endpoint:
      base_url: http://127.0.0.1:2
    keys: ["k"]
    passthrough: ["x"]
`

// writeConfigs writes each body to its own file in a temp dir and returns the paths.
func writeConfigs(t *testing.T, bodies ...string) []string {
	t.Helper()
	dir := t.TempDir()
	paths := make([]string, len(bodies))
	for i, b := range bodies {
		paths[i] = filepath.Join(dir, "config"+string(rune('a'+i))+".yaml")
		if err := os.WriteFile(paths[i], []byte(b), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	return paths
}

func envLookup(vars map[string]string) func(string) (string, bool) {
	return func(name string) (string, bool) {
		v, ok := vars[name]
		return v, ok
	}
}

func TestLoadFilesMergeRules(t *testing.T) {
	probed := `
providers:
  p:
    discover: false
    gpu_pool: ""
    passthrough: ["o"]
    default_capabilities:
      vision: false
      context_window: 0
    models:
      m:
        capabilities:
          thinking_levels: [xhigh]
      added:
        capabilities:
          tools: true
`
	cfg, err := LoadFiles(writeConfigs(t, mergeBase, probed), LoadOptions{LookupEnv: envLookup(map[string]string{"BASE_KEY": "secret"})})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	p := cfg.Providers["p"]

	// Untouched values from the first file survive the deep merge.
	if p.Endpoint.BaseURL != "http://127.0.0.1:1" || !reflect.DeepEqual(p.Keys, []string{"secret"}) {
		t.Fatalf("base values lost: base_url=%q keys=%v", p.Endpoint.BaseURL, p.Keys)
	}
	if q := cfg.Providers["q"]; q == nil || q.Endpoint.BaseURL != "http://127.0.0.1:2" {
		t.Fatalf("provider only in the first file lost: %+v", q)
	}
	if cfg.Server.Listen != ":8080" || !cfg.Server.AllowAnonymous {
		t.Fatalf("server section lost: %+v", cfg.Server)
	}

	// An explicit false, "" and 0 override.
	if p.Discover {
		t.Error("discover: false in the later file must beat true")
	}
	if p.GPUPool != "" {
		t.Errorf(`gpu_pool: "" in the later file must beat %q`, p.GPUPool)
	}
	dc := p.DefaultCapabilities
	if dc.Vision == nil || *dc.Vision {
		t.Errorf("vision: false in the later file must beat true, got %v", dc.Vision)
	}
	if dc.ContextWindow == nil || *dc.ContextWindow != 0 {
		t.Errorf("context_window: 0 in the later file must beat 8192, got %v", dc.ContextWindow)
	}
	// ...and a key the later file leaves out keeps the earlier value.
	if dc.ThinkingLevels == nil || !reflect.DeepEqual(*dc.ThinkingLevels, []string{"low", "medium", "high"}) {
		t.Errorf("default thinking_levels changed: %v", dc.ThinkingLevels)
	}

	// Lists replace whole, never append.
	if !reflect.DeepEqual(p.Passthrough, []string{"o"}) {
		t.Errorf("passthrough = %v, want [o]", p.Passthrough)
	}
	mc := p.Models["m"].Capabilities
	if mc.ThinkingLevels == nil || !reflect.DeepEqual(*mc.ThinkingLevels, []string{"xhigh"}) {
		t.Errorf("model thinking_levels = %v, want [xhigh]", mc.ThinkingLevels)
	}
	// The alias in the first file was resolved there: the model got a copy of the
	// anchored mapping, unaffected by the later file's changes to the anchor's own path.
	if mc.Vision == nil || !*mc.Vision || mc.ContextWindow == nil || *mc.ContextWindow != 8192 {
		t.Errorf("aliased capabilities were not kept from the first file: %+v", mc)
	}
	if a := p.Models["added"]; a == nil || a.Capabilities.Tools == nil || !*a.Capabilities.Tools {
		t.Errorf("model only in the later file missing: %+v", a)
	}
}

func TestLoadFilesThreeFilesLaterWins(t *testing.T) {
	cfg, err := LoadFiles(writeConfigs(t, mergeBase,
		"server:\n  listen: \":9000\"\n",
		"server:\n  listen: \":9001\"\n",
	), LoadOptions{LookupEnv: envLookup(map[string]string{"BASE_KEY": "s"})})
	if err != nil {
		t.Fatal(err)
	}
	if cfg.Server.Listen != ":9001" {
		t.Fatalf("listen = %q, want the last file's", cfg.Server.Listen)
	}
}

func TestLoadFilesEnvExpansionPerFile(t *testing.T) {
	second := `
providers:
  q:
    keys: ["${env.SECOND_KEY} $${env.NOT_LOOKED_UP}"]
`
	looked := map[string]int{}
	lookup := func(name string) (string, bool) {
		looked[name]++
		switch name {
		case "BASE_KEY":
			return "one", true
		case "SECOND_KEY":
			return "two", true
		}
		return "", false
	}
	paths := writeConfigs(t, mergeBase, second)
	cfg, err := LoadFiles(paths, LoadOptions{LookupEnv: lookup})
	if err != nil {
		t.Fatal(err)
	}
	if got := cfg.Providers["p"].Keys[0]; got != "one" {
		t.Errorf("first file's reference: %q", got)
	}
	if got, want := cfg.Providers["q"].Keys[0], "two ${env.NOT_LOOKED_UP}"; got != want {
		t.Errorf("second file: got %q, want %q", got, want)
	}
	if looked["NOT_LOOKED_UP"] != 0 {
		t.Error("an escaped reference must not be looked up")
	}

	// A missing variable in the second file names that file and the line.
	_, err = LoadFiles(paths, LoadOptions{LookupEnv: envLookup(map[string]string{"BASE_KEY": "one"})})
	if err == nil || !strings.Contains(err.Error(), paths[1]) || !strings.Contains(err.Error(), "line 4") || !strings.Contains(err.Error(), "SECOND_KEY") {
		t.Fatalf("want an error naming %s, line 4 and SECOND_KEY, got %v", paths[1], err)
	}

	// Placeholders from any file mark the config.
	cfg, err = LoadFiles(paths, LoadOptions{LookupEnv: envLookup(map[string]string{"BASE_KEY": "one"}), AllowMissingEnv: true})
	if err != nil {
		t.Fatal(err)
	}
	if !cfg.HasPlaceholderEnv {
		t.Error("a placeholder in the second file must set HasPlaceholderEnv")
	}
}

func TestLoadFilesErrorsNameTheFile(t *testing.T) {
	env := LoadOptions{LookupEnv: envLookup(map[string]string{"BASE_KEY": "s"})}
	cases := []struct {
		name, second, want string
	}{
		{"unknown field", "providers:\n  p:\n    disover: false\n", "field disover not found"},
		{"type error", "providers:\n  p:\n    discover: [nope]\n", "line 3"},
		{"bad yaml", "providers:\n  p: [\n", "parse yaml"},
		{"alias across files", "providers:\n  q:\n    default_capabilities: *caps\n", "caps"},
		{"different version", "version: 3\n", "differs from the first config file"},
		{"not a mapping", "- a\n- b\n", "line 1: a config file must be a mapping"},
		{"scalar root", "hello\n", "line 1: a config file must be a mapping"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			paths := writeConfigs(t, mergeBase, tc.second)
			_, err := LoadFiles(paths, env)
			if err == nil {
				t.Fatal("expected an error")
			}
			if !strings.Contains(err.Error(), paths[1]) || strings.Contains(err.Error(), paths[0]) {
				t.Errorf("error must name only the second file %s: %v", paths[1], err)
			}
			if !strings.Contains(err.Error(), tc.want) {
				t.Errorf("error %q does not mention %q", err, tc.want)
			}
		})
	}

	// A single file's errors name it too.
	paths := writeConfigs(t, "version: 2\nbogus: 1\n")
	if _, err := LoadFiles(paths, env); err == nil || !strings.Contains(err.Error(), paths[0]) {
		t.Fatalf("single-file error must name the file: %v", err)
	}
}

func TestLoadFilesVersion(t *testing.T) {
	env := LoadOptions{LookupEnv: envLookup(map[string]string{"BASE_KEY": "s"})}
	// The same version, however it is spelled, may be repeated.
	for _, later := range []string{"version: 2\n", "version: 0x2\n", "version: +2\n", ""} {
		if _, err := LoadFiles(writeConfigs(t, mergeBase, later), env); err != nil {
			t.Errorf("later file %q: %v", later, err)
		}
	}

	paths := writeConfigs(t, mergeBase, "version: 3\n")
	_, err := LoadFiles(paths, env)
	if err == nil || !strings.Contains(err.Error(), "line 1: version 3 differs from the first config file's 2") || !strings.Contains(err.Error(), paths[1]) {
		t.Errorf("want a version mismatch naming the second file, got %v", err)
	}

	paths = writeConfigs(t, mergeBase, "server:\n  listen: \":1\"\nversion:\n")
	_, err = LoadFiles(paths, env)
	if err == nil || !strings.Contains(err.Error(), "line 3: version is empty") || !strings.Contains(err.Error(), paths[1]) {
		t.Errorf("want an empty-version error naming the second file, got %v", err)
	}

	noVersion := strings.Replace(mergeBase, "version: 2\n", "", 1)
	nullVersion := strings.Replace(mergeBase, "version: 2\n", "version:\n", 1)
	for name, first := range map[string]string{"missing": noVersion, "null": nullVersion} {
		paths := writeConfigs(t, first, "version: 2\n")
		_, err := LoadFiles(paths, env)
		if err == nil || !strings.Contains(err.Error(), "version must be set in the first config file") || !strings.Contains(err.Error(), paths[0]) {
			t.Errorf("%s: want a missing-version error naming the first file, got %v", name, err)
		}
	}
}

// Aliases that expand far beyond the file's own size are refused before they are copied,
// including through Scope, which takes its node whole and so escapes go-yaml's own guard.
func TestLoadFilesAliasExpansionBudget(t *testing.T) {
	var b strings.Builder
	b.WriteString(mergeBase + "routing:\n  rules:\n    - target: p/m\n      scope: &keys [")
	for i := 0; i < 1000; i++ {
		if i > 0 {
			b.WriteString(", ")
		}
		b.WriteString("k")
	}
	b.WriteString("]\n")
	for i := 0; i < 1000; i++ {
		b.WriteString("    - {target: p/m, scope: *keys}\n")
	}
	paths := writeConfigs(t, b.String(), "")
	_, err := LoadFiles(paths, LoadOptions{LookupEnv: envLookup(map[string]string{"BASE_KEY": "s"})})
	if err == nil || !strings.Contains(err.Error(), "aliases expand to too many nodes") || !strings.Contains(err.Error(), paths[0]) {
		t.Fatalf("want the alias budget refusal naming the first file, got %v", err)
	}
}

// `<<` merge keys resolve within their file, with YAML's precedence, before the files merge.
func TestLoadFilesMergeKeysResolvePerFile(t *testing.T) {
	base := strings.Replace(mergeBase, `    models:
      m:
        capabilities: *caps`, `    models:
      m:
        capabilities:
          <<: *caps
          vision: false`, 1)
	second := `
providers:
  p:
    models:
      m:
        capabilities:
          tools: true
`
	cfg, err := LoadFiles(writeConfigs(t, base, second), LoadOptions{LookupEnv: envLookup(map[string]string{"BASE_KEY": "s"})})
	if err != nil {
		t.Fatal(err)
	}
	mc := cfg.Providers["p"].Models["m"].Capabilities
	if mc.Vision == nil || *mc.Vision {
		t.Errorf("a key beside << must beat the merged one: vision=%v", mc.Vision)
	}
	if mc.ContextWindow == nil || *mc.ContextWindow != 8192 || mc.ThinkingLevels == nil || len(*mc.ThinkingLevels) != 3 {
		t.Errorf("merged keys missing: %+v", mc)
	}
	if mc.Tools == nil || !*mc.Tools {
		t.Errorf("later file's key missing: %+v", mc)
	}
}
