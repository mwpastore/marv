package config

import (
	"strings"
	"testing"
)

func TestGoogleProviderDefaults(t *testing.T) {
	cfg, err := Load([]byte(`
version: 2
server:
  allow_anonymous: true
providers:
  google:
    keys: ["k"]
  my-gemini:
    endpoint:
      base_url: "https://GenerativeLanguage.googleapis.com/v1beta/openai/"
    keys: ["k"]
  elsewhere:
    endpoint:
      base_url: "https://api.example.com/v1"
    keys: ["k"]
  proxied:
    endpoint:
      engine: gemini
      base_url: "https://gateway.example.com/gemini/openai"
    keys: ["k"]
`), LoadOptions{})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	g := cfg.Providers["google"].Endpoint
	if g.BaseURL != GeminiDefaultBaseURL || g.Engine != EngineGemini || len(g.Dialects) != 1 || g.Dialects[0] != "openai" {
		t.Fatalf("unexpected google defaults: %+v", g)
	}
	// Any provider name on the Gemini API host gets the engine.
	m := cfg.Providers["my-gemini"].Endpoint
	if m.Engine != EngineGemini {
		t.Fatalf("expected the engine to follow the host: %+v", m)
	}
	if e := cfg.Providers["elsewhere"].Endpoint.Engine; e != "" {
		t.Fatalf("expected no engine for another host, got %q", e)
	}
	if e := cfg.Providers["proxied"].Endpoint.Engine; e != EngineGemini {
		t.Fatalf("expected a declared engine to stand, got %q", e)
	}
}

func TestGeminiEngineRequiresOpenAIPrimaryDialect(t *testing.T) {
	_, err := Load([]byte(`
version: 2
server:
  allow_anonymous: true
providers:
  google:
    endpoint:
      dialects: [anthropic, openai]
    keys: ["k"]
`), LoadOptions{})
	if err == nil || !strings.Contains(err.Error(), "endpoint.engine 'gemini' requires 'openai' as the primary dialect") {
		t.Fatalf("expected a primary-dialect error, got %v", err)
	}
}
