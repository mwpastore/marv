package catalog

import (
	"bytes"
	"context"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/mwpastore/marv/internal/config"
)

// loadKnownAsConfig parses a config YAML and fails the test on error.
func loadKnownAsConfig(t *testing.T, rawYAML string) *config.Config {
	t.Helper()
	cfg, err := config.Load([]byte(rawYAML), config.LoadOptions{})
	if err != nil {
		t.Fatalf("load config: %v", err)
	}
	return cfg
}

// assertTableSeededUnderHint checks that field's provenance came from the
// embedded table under the known_as hint.
func assertTableSeededUnderHint(t *testing.T, e *ModelEntry, field, hint string) {
	t.Helper()
	src := e.CapSources.Source(field)
	if src == nil || src.Kind != config.SourceEmbeddedTable {
		t.Fatalf("field %q: expected embedded_table provenance, got %+v", field, src)
	}
	if src.Via != hint {
		t.Fatalf("field %q: expected Via %q, got %q", field, hint, src.Via)
	}
	if e.KnownAs != hint {
		t.Fatalf("expected ModelEntry.KnownAs %q, got %q", hint, e.KnownAs)
	}
}

// TestKnownAsDiscoveredModel covers the discovered-model ModelEntry path: a
// private deployment name plus a known_as hint seeds the embedded table under
// the hint, and the entry carries the hint.
func TestKnownAsDiscoveredModel(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Write([]byte(`{"data":[{"id":"az-deployment-7f3a"}]}`))
	}))
	defer srv.Close()

	cfg := loadKnownAsConfig(t, `
version: 2
virtual_keys:
  k1: { name: test, key: vk-1 }
providers:
  azure:
    endpoint:
      dialects: [openai]
      base_url: `+srv.URL+`
    local: false
    keys: ["k"]
    passthrough:
      - "az-deployment-7f3a"
    models:
      az-deployment-7f3a:
        known_as: claude-opus-5-5
`)
	cat, err := New(cfg, nil)
	if err != nil {
		t.Fatalf("new catalog: %v", err)
	}
	cat.RefreshAll(context.Background())

	e, ok := cat.Get("azure/az-deployment-7f3a")
	if !ok {
		t.Fatalf("entry missing")
	}
	if e.UpstreamID != "az-deployment-7f3a" {
		t.Fatalf("upstream ID must stay the deployment name, got %q", e.UpstreamID)
	}
	assertTableSeededUnderHint(t, e, "vision", "claude-opus-5-5")
	if e.Capabilities == nil || e.Capabilities.Vision == nil || !*e.Capabilities.Vision {
		t.Fatalf("expected table-seeded vision=true, got %+v", e.Capabilities)
	}
}

// TestKnownAsMatchedAlias covers the alias one-match path: a hint on the
// `as`-keyed entry is harmless when the alias already matched (the table
// lookup runs under the hint, whose rules the matched model shares).
func TestKnownAsMatchedAlias(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Write([]byte(`{"data":[{"id":"claude-opus-5-5"}]}`))
	}))
	defer srv.Close()

	cfg := loadKnownAsConfig(t, `
version: 2
virtual_keys:
  k1: { name: test, key: vk-1 }
providers:
  anthropic:
    endpoint:
      dialects: [anthropic]
      base_url: `+srv.URL+`
    local: false
    keys: ["k"]
    passthrough:
      - "claude-*"
    aliases:
      - match: "claude-opus-*"
        as: "opus"
    models:
      opus:
        known_as: claude-opus-5-5
`)
	cat, err := New(cfg, nil)
	if err != nil {
		t.Fatalf("new catalog: %v", err)
	}
	cat.RefreshAll(context.Background())

	e, ok := cat.Get("anthropic/opus")
	if !ok || e.UpstreamID != "claude-opus-5-5" {
		t.Fatalf("unexpected aliased entry: %+v", e)
	}
	assertTableSeededUnderHint(t, e, "vision", "claude-opus-5-5")
}

// TestKnownAsUnmatchedAlias covers the alias no-match path: with no upstream
// match, the hint alone drives the embedded table lookup.
func TestKnownAsUnmatchedAlias(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Write([]byte(`{"data":[]}`))
	}))
	defer srv.Close()

	cfg := loadKnownAsConfig(t, `
version: 2
virtual_keys:
  k1: { name: test, key: vk-1 }
providers:
  anthropic:
    endpoint:
      dialects: [anthropic]
      base_url: `+srv.URL+`
    local: false
    keys: ["k"]
    passthrough:
      - "claude-*"
    aliases:
      - match: "gpt-*"
        as: "gpt-5.6-terra"
    models:
      gpt-5.6-terra:
        known_as: gpt-5.6-terra
`)
	cat, err := New(cfg, nil)
	if err != nil {
		t.Fatalf("new catalog: %v", err)
	}
	cat.RefreshAll(context.Background())

	e, ok := cat.Get("anthropic/gpt-5.6-terra")
	if !ok {
		t.Fatalf("entry missing")
	}
	assertTableSeededUnderHint(t, e, "vision", "gpt-5.6-terra")
}

// TestKnownAsEnsureTrackedPassthrough covers the ensureTracked path: an exact
// passthrough entry absent from the provider's list still resolves its table
// capabilities under the hint.
func TestKnownAsEnsureTrackedPassthrough(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Write([]byte(`{"data":[{"id":"other-model"}]}`))
	}))
	defer srv.Close()

	cfg := loadKnownAsConfig(t, `
version: 2
virtual_keys:
  k1: { name: test, key: vk-1 }
providers:
  openai:
    endpoint:
      dialects: [openai]
      base_url: `+srv.URL+`
    local: false
    keys: ["k"]
    passthrough:
      - "az-deployment-9x"
    models:
      az-deployment-9x:
        known_as: claude-sonnet-5-5
`)
	cat, err := New(cfg, nil)
	if err != nil {
		t.Fatalf("new catalog: %v", err)
	}
	cat.RefreshAll(context.Background())

	e, ok := cat.Get("openai/az-deployment-9x")
	if !ok {
		t.Fatalf("entry missing")
	}
	assertTableSeededUnderHint(t, e, "vision", "claude-sonnet-5-5")
}

// TestKnownAsVariantChain covers the variant chain walk: a hint on the base is
// inherited by the variant, and an inner (more specific) entry overrides it.
func TestKnownAsVariantChain(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Write([]byte(`{"data":[{"id":"az-dep-a"},{"id":"az-dep-a:free"},{"id":"az-dep-b"},{"id":"az-dep-b:free"}]}`))
	}))
	defer srv.Close()

	cfg := loadKnownAsConfig(t, `
version: 2
virtual_keys:
  k1: { name: test, key: vk-1 }
providers:
  azure:
    endpoint:
      dialects: [openai]
      base_url: `+srv.URL+`
    local: false
    keys: ["k"]
    passthrough:
      - "az-dep-*"
    models:
      az-dep-a:
        known_as: claude-opus-5-5
      az-dep-b:
        known_as: claude-haiku-5-5
      az-dep-b:free:
        known_as: gpt-5.6-luna
`)
	cat, err := New(cfg, nil)
	if err != nil {
		t.Fatalf("new catalog: %v", err)
	}
	cat.RefreshAll(context.Background())

	// Base entry keeps its own hint.
	baseA, ok := cat.Get("azure/az-dep-a")
	if !ok {
		t.Fatalf("base entry az-dep-a missing")
	}
	assertTableSeededUnderHint(t, baseA, "vision", "claude-opus-5-5")

	// Variant of az-dep-a inherits the base's hint (no variant entry of its own).
	vA, ok := cat.Get("azure/az-dep-a:free")
	if !ok {
		t.Fatalf("variant entry az-dep-a:free missing")
	}
	assertTableSeededUnderHint(t, vA, "vision", "claude-opus-5-5")

	// Inner entry overrides the base hint.
	vB, ok := cat.Get("azure/az-dep-b:free")
	if !ok {
		t.Fatalf("variant entry az-dep-b:free missing")
	}
	assertTableSeededUnderHint(t, vB, "vision", "gpt-5.6-luna")
}

// TestKnownAsResolveCapsOnlyRealTarget covers the caps-only real target path:
// a virtual model's capabilities_from on an untracked real model with a hint.
// The capabilities_from target is deliberately NOT routed, exposed, or aliased
// (mirroring the simple_caps_only_unrouted fixture), so resolution must go
// through resolveCapsOnlyRealTarget rather than the tracked-entry branch.
func TestKnownAsResolveCapsOnlyRealTarget(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Write([]byte(`{"data":[{"id":"az-deployment-c"},{"id":"az-deployment-r"}]}`))
	}))
	defer srv.Close()

	cfg := loadKnownAsConfig(t, `
version: 2
virtual_keys:
  k1: { name: test, key: vk-1 }
providers:
  azure:
    endpoint:
      dialects: [openai]
      base_url: `+srv.URL+`
    local: false
    keys: ["k"]
    models:
      az-deployment-c:
        known_as: claude-opus-5-5
virtual_providers:
  virtual:
    models:
      smart:
        type: simple
        capabilities_from: azure/az-deployment-c
        route:
          target: azure/az-deployment-r
`)
	cat, err := New(cfg, nil)
	if err != nil {
		t.Fatalf("new catalog: %v", err)
	}
	cat.RefreshAll(context.Background())

	// The caps-only target must stay untracked: no catalog entry, no health
	// enrollment. A tracked entry here would mean the test exercised the
	// routed-target branch instead of resolveCapsOnlyRealTarget.
	if _, ok := cat.Get("azure/az-deployment-c"); ok {
		t.Fatalf("caps-only target azure/az-deployment-c must not be tracked")
	}

	e, ok := cat.Get("virtual/smart")
	if !ok {
		t.Fatalf("virtual entry missing")
	}
	if e.CapabilitiesFrom != "azure/az-deployment-c" {
		t.Fatalf("expected CapabilitiesFrom azure/az-deployment-c, got %q", e.CapabilitiesFrom)
	}
	if e.Capabilities == nil || e.Capabilities.Vision == nil || !*e.Capabilities.Vision {
		t.Fatalf("expected vision from the hinted table lookup, got %+v", e.Capabilities)
	}
	src := e.CapSources.Source("vision")
	if src == nil || src.Kind != config.SourceEmbeddedTable || src.Via != "claude-opus-5-5" {
		t.Fatalf("expected embedded_table via known_as provenance, got %+v", src)
	}
}

// TestKnownAsTableMissFailsOpen checks that a hint matching no table rule
// neither falls back to the deployment ID nor blocks anything: the entry's own
// name IS a table model here, but the hint replaces the lookup key, so the
// miss wins and the fields stay unknown (fail open).
func TestKnownAsTableMissFailsOpen(t *testing.T) {
	cfg := loadKnownAsConfig(t, `
version: 2
virtual_keys:
  k1: { name: test, key: vk-1 }
providers:
  azure:
    endpoint:
      dialects: [openai]
      base_url: http://127.0.0.1:1/v1
    local: false
    keys: ["k"]
    passthrough:
      - "claude-opus-5-5"
    models:
      claude-opus-5-5:
        known_as: not-a-real-model-at-all
`)
	caps, prov := resolveCaps(cfg.Providers["azure"], "claude-opus-5-5", "claude-opus-5-5", nil)
	if caps != nil && len(caps.SetFields()) > 0 {
		t.Fatalf("expected no table values on a hint miss (no fallback to the deployment ID), got %+v", caps)
	}
	if len(prov) != 0 {
		t.Fatalf("expected no provenance on a hint miss, got %+v", prov)
	}
	// Sanity: without the hint the same name seeds from the table.
	pCfg := cfg.Providers["azure"]
	pCfg.Models["claude-opus-5-5"].KnownAs = ""
	caps2, _ := resolveCaps(pCfg, "claude-opus-5-5", "claude-opus-5-5", nil)
	if caps2 == nil || caps2.Vision == nil {
		t.Fatalf("sanity: plain table lookup should seed vision, got %+v", caps2)
	}
}

// TestKnownAsAliasCollision covers the alias-collision call site: two
// discovered IDs matching one alias pattern with a known_as hint on the
// `as`-keyed entry. The ambiguous entry still carries the hint and the
// table lookup runs under it.
func TestKnownAsAliasCollision(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Write([]byte(`{"data":[{"id":"claude-opus-5-5"},{"id":"claude-opus-4-5"}]}`))
	}))
	defer srv.Close()

	cfg := loadKnownAsConfig(t, `
version: 2
virtual_keys:
  k1: { name: test, key: vk-1 }
providers:
  anthropic:
    endpoint:
      dialects: [anthropic]
      base_url: `+srv.URL+`
    local: false
    keys: ["k"]
    aliases:
      - match: "claude-opus-*"
        as: "opus"
    models:
      opus:
        known_as: claude-opus-5-5
`)
	cat, err := New(cfg, nil)
	if err != nil {
		t.Fatalf("new catalog: %v", err)
	}
	cat.RefreshAll(context.Background())

	e, ok := cat.Get("anthropic/opus")
	if !ok {
		t.Fatalf("alias entry anthropic/opus missing")
	}
	if e.Status != StatusAmbiguous {
		t.Fatalf("expected ambiguous status for the collision, got %q", e.Status)
	}
	if e.KnownAs != "claude-opus-5-5" {
		t.Fatalf("expected KnownAs claude-opus-5-5 on the collision entry, got %q", e.KnownAs)
	}
	src := e.CapSources.Source("vision")
	if src == nil || src.Kind != config.SourceEmbeddedTable || src.Via != "claude-opus-5-5" {
		t.Fatalf("expected embedded_table via known_as provenance on the collision entry, got %+v", src)
	}
}

// TestKnownAsEmbeddedTableOff pins the embedded-off combination: a provider
// with embedded_capabilities: false keeps the known_as hint on the entry
// (the dialect name rules still see it) but seeds no table values and never
// warns about the hint.
func TestKnownAsEmbeddedTableOff(t *testing.T) {
	var logBuf bytes.Buffer
	logger := slog.New(slog.NewTextHandler(&logBuf, &slog.HandlerOptions{Level: slog.LevelWarn}))
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Write([]byte(`{"data":[{"id":"az-deployment-7f3a"}]}`))
	}))
	defer srv.Close()

	cfg := loadKnownAsConfig(t, `
version: 2
virtual_keys:
  k1: { name: test, key: vk-1 }
providers:
  azure:
    endpoint:
      dialects: [openai]
      base_url: `+srv.URL+`
    local: false
    keys: ["k"]
    embedded_capabilities: false
    passthrough:
      - "az-deployment-7f3a"
    models:
      az-deployment-7f3a:
        known_as: claude-opus-5-5
`)
	cat, err := New(cfg, logger)
	if err != nil {
		t.Fatalf("new catalog: %v", err)
	}
	cat.RefreshAll(context.Background())

	e, ok := cat.Get("azure/az-deployment-7f3a")
	if !ok {
		t.Fatalf("entry missing")
	}
	if e.KnownAs != "claude-opus-5-5" {
		t.Fatalf("expected KnownAs claude-opus-5-5 even with the table off, got %q", e.KnownAs)
	}
	if e.Capabilities != nil && len(e.Capabilities.SetFields()) > 0 {
		t.Fatalf("expected no table values with embedded_capabilities off, got %+v", e.Capabilities)
	}
	if len(e.CapSources) != 0 {
		t.Fatalf("expected no provenance with embedded_capabilities off, got %+v", e.CapSources)
	}
	if strings.Contains(logBuf.String(), "matches no embedded capability table rule") {
		t.Fatalf("a table-off provider must not warn about the hint:\n%s", logBuf.String())
	}
}

// TestKnownAsValidationRejectsGlobs checks that glob characters in known_as
// are rejected at config validation.
func TestKnownAsValidationRejectsGlobs(t *testing.T) {
	_, err := config.Load([]byte(`
version: 2
virtual_keys:
  k1: { name: test, key: vk-1 }
providers:
  azure:
    endpoint:
      dialects: [openai]
      base_url: http://127.0.0.1:1/v1
    local: false
    keys: ["k"]
    models:
      az-deployment-x:
        known_as: claude-*-5
`), config.LoadOptions{})
	if err == nil || !strings.Contains(err.Error(), "known_as") {
		t.Fatalf("expected load to reject glob characters in known_as, got %v", err)
	}
	// A plain literal hint validates clean.
	if _, err := config.Load([]byte(strings.Replace(yamlLiteralHint, "claude-*-5", "claude-opus-5-5", 1)), config.LoadOptions{}); err != nil {
		t.Fatalf("literal known_as should validate: %v", err)
	}
}

const yamlLiteralHint = `
version: 2
virtual_keys:
  k1: { name: test, key: vk-1 }
providers:
  azure:
    endpoint:
      dialects: [openai]
      base_url: http://127.0.0.1:1/v1
    local: false
    keys: ["k"]
    models:
      az-deployment-x:
        known_as: claude-*-5
`

// TestKnownAsNoRuleWarningDedupes checks the rebuild-time warning fires at
// most once per (provider, model name, hint) when a hint matches no table rule.
func TestKnownAsNoRuleWarningDedupes(t *testing.T) {
	var logBuf bytes.Buffer
	logger := slog.New(slog.NewTextHandler(&logBuf, &slog.HandlerOptions{Level: slog.LevelWarn}))
	cfg := loadKnownAsConfig(t, `
version: 2
virtual_keys:
  k1: { name: test, key: vk-1 }
providers:
  azure:
    endpoint:
      dialects: [openai]
      base_url: http://127.0.0.1:1/v1
    local: false
    keys: ["k"]
    passthrough:
      - "az-deployment-x"
    models:
      az-deployment-x:
        known_as: not-a-real-model-at-all
`)
	cat, err := New(cfg, logger)
	if err != nil {
		t.Fatalf("new catalog: %v", err)
	}
	for range 3 {
		cat.rebuildEntries()
	}
	if n := strings.Count(logBuf.String(), "matches no embedded capability table rule"); n != 1 {
		t.Fatalf("expected exactly 1 deduplicated warning, got %d:\n%s", n, logBuf.String())
	}
	// A CHANGED bad hint must warn again: the dedup key includes the hint, so
	// each distinct hint gets exactly one warning.
	cfg.Providers["azure"].Models["az-deployment-x"].KnownAs = "another-bogus-hint"
	cat.rebuildEntries()
	if n := strings.Count(logBuf.String(), "matches no embedded capability table rule"); n != 2 {
		t.Fatalf("expected a second warning for the changed hint, got %d:\n%s", n, logBuf.String())
	}
	cat.rebuildEntries()
	if n := strings.Count(logBuf.String(), "matches no embedded capability table rule"); n != 2 {
		t.Fatalf("expected the changed hint to dedupe on rebuild, got %d:\n%s", n, logBuf.String())
	}
	// A hint that matches a table rule must stay silent.
	logBuf.Reset()
	cat2Cfg := loadKnownAsConfig(t, `
version: 2
virtual_keys:
  k1: { name: test, key: vk-1 }
providers:
  azure:
    endpoint:
      dialects: [openai]
      base_url: http://127.0.0.1:1/v1
    local: false
    keys: ["k"]
    passthrough:
      - "az-deployment-x"
    models:
      az-deployment-x:
        known_as: claude-opus-5-5
`)
	cat2, err := New(cat2Cfg, logger)
	if err != nil {
		t.Fatalf("new catalog2: %v", err)
	}
	cat2.rebuildEntries()
	if strings.Contains(logBuf.String(), "matches no embedded capability table rule") {
		t.Fatalf("a hint matching a table rule must not warn:\n%s", logBuf.String())
	}
}
