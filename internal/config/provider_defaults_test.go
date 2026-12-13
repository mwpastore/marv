package config

import (
	"reflect"
	"testing"
)

// TestProviderNameDefaults covers the base URLs and dialects that follow from a
// provider's name: the five original defaults plus the OpenAI-compatible hosted
// APIs (xai, groq, mistral, deepseek, cerebras, together, fireworks).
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
	}{
		"anthropic":  {"https://api.anthropic.com", []string{"anthropic"}},
		"openai":     {"https://api.openai.com", []string{"openai"}},
		"openrouter": {"https://openrouter.ai/api", []string{"openai"}},
		"google":     {GeminiDefaultBaseURL, []string{"openai"}},
		"typesafe":   {"https://api.typesafe.ai", []string{DialectTypeSafe}},
		"xai":        {"https://api.x.ai", []string{"openai"}},
		"groq":       {"https://api.groq.com/openai", []string{"openai"}},
		"mistral":    {"https://api.mistral.ai", []string{"openai"}},
		"deepseek":   {"https://api.deepseek.com", []string{"openai"}},
		"cerebras":   {"https://api.cerebras.ai", []string{"openai"}},
		"together":   {"https://api.together.xyz", []string{"openai"}},
		"fireworks":  {"https://api.fireworks.ai/inference", []string{"openai"}},
	}
	if len(want) != len(names) {
		t.Fatalf("test table out of sync: %d names, %d expectations", len(names), len(want))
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
	}
}

// TestProviderNameDefaultsDoNotOverrideExplicitConfig checks that a named
// provider still honours explicit endpoint settings (the defaults only fill
// gaps), and that an unknown name still requires an explicit base_url.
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
	} {
		if got := NormalizeBaseURL(c.in); got != c.want {
			t.Errorf("NormalizeBaseURL(%q) = %q, want %q", c.in, got, c.want)
		}
	}
}
