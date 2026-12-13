package config

import (
	"reflect"
	"strings"
	"testing"
)

// TestProviderNameDefaults covers the base URLs, dialects, and injected
// dialect_base_urls that follow from a provider's name: the five original
// defaults plus the OpenAI-compatible hosted APIs (xai, groq, mistral, deepseek,
// cerebras, together, fireworks). DeepSeek and Fireworks also serve the
// Anthropic Messages API (#109), so they default dialects [openai, anthropic],
// and only deepseek has an injected per-dialect base.
func TestProviderNameDefaults(t *testing.T) {
	names := []string{"anthropic", "openai", "openrouter", "google", "typesafe",
		"xai", "groq", "mistral", "deepseek", "cerebras", "together", "fireworks"}
	yfML := "version: 2\nserver:\n  allow_anonymous: true\nproviders:\n"
	for _, n := range names {
		yfML += "  \"" + n + "\":\n    keys: [\"k\"]\n"
	}
	cfg, err := Load([]byte(yfML), LoadOptions{})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	want := map[string]struct {
		base     string
		dialects []string
		// dbURLs is the expected endpoint.dialect_base_urls after defaulting: nil for
		// every name without a dialectBaseURLs default (no injection), and deepseek's
		// injected anthropic entry for that name.
		dbURLs map[string]string
	}{
		"anthropic":  {"https://api.anthropic.com", []string{"anthropic"}, nil},
		"openai":     {"https://api.openai.com", []string{"openai"}, nil},
		"openrouter": {"https://openrouter.ai/api", []string{"openai"}, nil},
		"google":     {GeminiDefaultBaseURL, []string{"openai"}, nil},
		"typesafe":   {"https://api.typesafe.ai", []string{DialectTypeSafe}, nil},
		"xai":        {"https://api.x.ai", []string{"openai"}, nil},
		"groq":       {"https://api.groq.com/openai", []string{"openai"}, nil},
		"mistral":    {"https://api.mistral.ai", []string{"openai"}, nil},
		"deepseek": {"https://api.deepseek.com", []string{"openai", "anthropic"},
			map[string]string{"anthropic": "https://api.deepseek.com/anthropic"}},
		"cerebras":  {"https://api.cerebras.ai", []string{"openai"}, nil},
		"together":  {"https://api.together.xyz", []string{"openai"}, nil},
		"fireworks": {"https://api.fireworks.ai/inference", []string{"openai", "anthropic"}, nil},
	}
	if len(want) != len(names) {
		t.Fatalf("test table out of sync: %d names, %d expectations", len(names), len(want))
	}
	// The expectations must cover the REAL table: a thirteenth providerDefaults
	// entry with no expectation here would otherwise ship untested (the len
	// check above only compares the two test-side lists).
	for n := range providerDefaults {
		if _, ok := want[n]; !ok {
			t.Fatalf("providerDefaults has %q but the expectation table does not", n)
		}
	}
	for _, n := range names {
		p := cfg.Providers[n]
		if p == nil {
			t.Fatalf("%s: provider missing", n)
		}
		w := want[n]
		if p.Endpoint.BaseURL != w.base {
			t.Errorf("%s: base_url = %q, want %q", n, p.Endpoint.BaseURL, w.base)
		}
		if !reflect.DeepEqual(p.Endpoint.Dialects, w.dialects) {
			t.Errorf("%s: dialects = %v, want %v", n, p.Endpoint.Dialects, w.dialects)
		}
		if !reflect.DeepEqual(p.Endpoint.DialectBaseURLs, w.dbURLs) {
			t.Errorf("%s: dialect_base_urls = %v, want %v", n, p.Endpoint.DialectBaseURLs, w.dbURLs)
		}
	}
}

// TestProviderNameDefaultsDoNotOverrideExplicitConfig checks that a named
// provider still honours explicit endpoint settings (the defaults only fill
// gaps, and the two defaults are independent of each other).
func TestProviderNameDefaultsDoNotOverrideExplicitConfig(t *testing.T) {
	cfg, err := Load([]byte(`
version: 2
server:
  allow_anonymous: true
providers:
  openai:
    endpoint:
      base_url: https://gateway.example.com/openai
      dialects: [openai, anthropic]
    keys: ["k"]
`), LoadOptions{})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	p := cfg.Providers["openai"]
	if p.Endpoint.BaseURL != "https://gateway.example.com/openai" {
		t.Errorf("explicit base_url overridden: %q", p.Endpoint.BaseURL)
	}
	if !reflect.DeepEqual(p.Endpoint.Dialects, []string{"openai", "anthropic"}) {
		t.Errorf("explicit dialects overridden: %v", p.Endpoint.Dialects)
	}

	// Explicit dialects only: the base URL must still default from the name.
	cfg, err = Load([]byte(`
version: 2
server:
  allow_anonymous: true
providers:
  groq:
    endpoint:
      dialects: [openai, anthropic]
    keys: ["k"]
`), LoadOptions{})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	p = cfg.Providers["groq"]
	if p.Endpoint.BaseURL != "https://api.groq.com/openai" {
		t.Errorf("base_url not defaulted with explicit dialects: %q", p.Endpoint.BaseURL)
	}

	// Explicit base URL only: the dialects must still default from the name.
	cfg, err = Load([]byte(`
version: 2
server:
  allow_anonymous: true
providers:
  groq:
    endpoint:
      base_url: https://gateway.example.com/groq
    keys: ["k"]
`), LoadOptions{})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	p = cfg.Providers["groq"]
	if p.Endpoint.BaseURL != "https://gateway.example.com/groq" {
		t.Errorf("explicit base_url overridden: %q", p.Endpoint.BaseURL)
	}
	if !reflect.DeepEqual(p.Endpoint.Dialects, []string{"openai"}) {
		t.Errorf("dialects not defaulted with explicit base_url: %v", p.Endpoint.Dialects)
	}
	// The new names authenticate with bearer on the OpenAI wire.
	if got := p.AuthStyleFor("openai"); got != AuthStyleBearer {
		t.Errorf("AuthStyleFor(openai) = %q, want %q", got, AuthStyleBearer)
	}
}

// TestLocalProviderCannotUseCloudNameDefault checks that local: true under a
// name-defaulted provider is rejected (the name would resolve to the cloud URL
// while the privacy machinery trusts the local claim), and that stating an own
// base_url is the way out.
func TestLocalProviderCannotUseCloudNameDefault(t *testing.T) {
	load := func(yfML string) error {
		_, err := Load([]byte("version: 2\nserver:\n  allow_anonymous: true\nproviders:\n"+yfML), LoadOptions{})
		return err
	}
	err := load("  together:\n    local: true\n    keys: [\"k\"]\n")
	if err == nil || !strings.Contains(err.Error(), "must state its own endpoint.base_url") {
		t.Errorf("expected the local/cloud-name rejection, got %v", err)
	}
	// An explicit own base_url on the same name is fine, even local.
	if err := load("  together:\n    local: true\n    endpoint:\n      base_url: https://gateway.lab.home.arpa/together\n    keys: [\"k\"]\n"); err != nil {
		t.Errorf("explicit own base_url should be accepted, got %v", err)
	}
	// A name outside the table keeps the old behaviour (base_url required).
	if err := load("  my-gateway:\n    local: true\n    keys: [\"k\"]\n"); err == nil || !strings.Contains(err.Error(), "base_url is required") {
		t.Errorf("expected the missing-base_url rejection, got %v", err)
	}
}

func TestNormalizeBaseURLTrailingV1(t *testing.T) {
	for _, c := range []struct{ in, want string }{
		{"https://api.openai.com", "https://api.openai.com"},
		{"https://api.openai.com/v1", "https://api.openai.com"},
		{"https://api.openai.com/v1/", "https://api.openai.com"},
		{"https://host/v1", "https://host"},
		{"https://openrouter.ai/api/v1", "https://openrouter.ai/api"},
		// Groq and Fireworks serve the OpenAI-compatible API under a path
		// prefix; only the trailing /v1 is trimmed.
		{"https://api.groq.com/openai/v1", "https://api.groq.com/openai"},
		{"https://api.fireworks.ai/inference/v1", "https://api.fireworks.ai/inference"},
		// Azure OpenAI's v1 form: https://<res>.openai.azure.com/openai/v1
		{"https://x.openai.azure.com/openai/v1/", "https://x.openai.azure.com/openai"},
		{"http://127.0.0.1:8080", "http://127.0.0.1:8080"},
		{"https://api.example.com/v1/v1", "https://api.example.com/v1"},
		{"", ""},
		// Behaviours the rework exists for beyond trimming: query and fragment
		// survive, case is not folded, whitespace collapses, and a bare "/v1"
		// path collapses to the host.
		{"https://api.example.com/v1?x=1", "https://api.example.com?x=1"},
		{"https://api.example.com/v1#frag", "https://api.example.com#frag"},
		{"https://api.example.com/V1", "https://api.example.com/V1"},
		{"   ", ""},
		// Schemeless host:port parses as scheme:opaque with no Path, so it
		// passes through untrimmed (validation rejects it as not http(s)).
		{"localhost:8080/v1", "localhost:8080/v1"},
		// A slash before the query hides "/v1" from the suffix check, so this
		// pre-existing form is not trimmed (same behaviour before the rework).
		{"https://api.example.com/v1/?x=1", "https://api.example.com/v1/?x=1"},
	} {
		if got := NormalizeBaseURL(c.in); got != c.want {
			t.Errorf("NormalizeBaseURL(%q) = %q, want %q", c.in, got, c.want)
		}
	}
}
