package config

import (
	"reflect"
	"strings"
	"testing"
)

// TestDeepSeekAnthropicDialectDefault covers the name default for deepseek:
// dialects [openai, anthropic] with the Anthropic Messages API under its own
// /anthropic URL prefix (probe-verified 2026-12-13), and both auth styles on
// the anthropic wire since the primary dialect is openai.
func TestDeepSeekAnthropicDialectDefault(t *testing.T) {
	cfg, err := Load([]byte("version: 2\nserver:\n  allow_anonymous: true\nproviders:\n  deepseek:\n    keys: [\"k\"]\n"), LoadOptions{})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	p := cfg.Providers["deepseek"]
	if got, want := p.BaseURLFor("openai"), "https://api.deepseek.com"; got != want {
		t.Errorf("BaseURLFor(openai) = %q, want %q", got, want)
	}
	if got, want := p.BaseURLFor("anthropic"), "https://api.deepseek.com/anthropic"; got != want {
		t.Errorf("BaseURLFor(anthropic) = %q, want %q", got, want)
	}
	if got, want := p.AuthStyleFor("anthropic"), AuthStyleBoth; got != want {
		t.Errorf("AuthStyleFor(anthropic) = %q, want %q", got, want)
	}
}

// TestFireworksAnthropicDialectDefault covers the name default for fireworks:
// dialects [openai, anthropic] with the Anthropic Messages API under the SAME
// base as the OpenAI endpoint (probe-verified 2026-12-13), so no dialect base
// override exists.
func TestFireworksAnthropicDialectDefault(t *testing.T) {
	cfg, err := Load([]byte("version: 2\nserver:\n  allow_anonymous: true\nproviders:\n  fireworks:\n    keys: [\"k\"]\n"), LoadOptions{})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	p := cfg.Providers["fireworks"]
	if got, want := p.BaseURLFor("openai"), "https://api.fireworks.ai/inference"; got != want {
		t.Errorf("BaseURLFor(openai) = %q, want %q", got, want)
	}
	if got := p.BaseURLFor("anthropic"); got != p.BaseURLFor("openai") {
		t.Errorf("BaseURLFor(anthropic) = %q, want the same base as openai (%q)", got, p.BaseURLFor("openai"))
	}
	if _, ok := p.Endpoint.DialectBaseURLs["anthropic"]; ok {
		t.Errorf("fireworks must have no injected dialect_base_urls entry, got %v", p.Endpoint.DialectBaseURLs)
	}
	if got, want := p.AuthStyleFor("anthropic"), AuthStyleBoth; got != want {
		t.Errorf("AuthStyleFor(anthropic) = %q, want %q", got, want)
	}
}

// TestAnthropicDialectBaseInjectionRules covers when the name default injects
// a per-dialect base URL and when it must not: an operator base_url (gateway)
// keeps every dialect there, an operator dialects list without the dialect
// gets no entry, and an explicit base_url equal to the cloud default still
// gets the injection.
func TestAnthropicDialectBaseInjectionRules(t *testing.T) {
	load := func(body string) *ProviderConfig {
		cfg, err := Load([]byte("version: 2\nserver:\n  allow_anonymous: true\nproviders:\n"+body), LoadOptions{})
		if err != nil {
			t.Fatalf("load: %v", err)
		}
		return cfg.Providers["deepseek"]
	}

	// An operator gateway owns the URL topology: dialects still default, but the
	// anthropic dialect stays on the operator's base (no cloud injection).
	p := load("  deepseek:\n    endpoint:\n      base_url: https://gw.example.com\n    keys: [\"k\"]\n")
	if got, want := p.BaseURLFor("anthropic"), "https://gw.example.com"; got != want {
		t.Errorf("gateway base_url: BaseURLFor(anthropic) = %q, want %q (no injection)", got, want)
	}
	if !reflect.DeepEqual(p.Endpoint.Dialects, []string{"openai", "anthropic"}) {
		t.Errorf("gateway base_url: dialects = %v, want the name default [openai anthropic]", p.Endpoint.Dialects)
	}

	// An operator dialect_base_urls entry for the dialect wins over the injected default.
	p = load("  deepseek:\n    endpoint:\n      dialect_base_urls:\n        anthropic: https://gw.example.com/anth\n    keys: [\"k\"]\n")
	if got, want := p.BaseURLFor("anthropic"), "https://gw.example.com/anth"; got != want {
		t.Errorf("operator dialect_base_urls: BaseURLFor(anthropic) = %q, want %q (operator value wins)", got, want)
	}

	// An operator dialects list without anthropic gets no injected entry.
	p = load("  deepseek:\n    endpoint:\n      dialects: [openai]\n    keys: [\"k\"]\n")
	if _, ok := p.Endpoint.DialectBaseURLs["anthropic"]; ok {
		t.Errorf("explicit dialects [openai] must not get an anthropic entry, got %v", p.Endpoint.DialectBaseURLs)
	}

	// An explicit base_url equal to the cloud default still receives the
	// injection: the provider is AT the cloud endpoint either way.
	p = load("  deepseek:\n    endpoint:\n      base_url: https://api.deepseek.com\n    keys: [\"k\"]\n")
	if got, want := p.BaseURLFor("anthropic"), "https://api.deepseek.com/anthropic"; got != want {
		t.Errorf("explicit cloud base_url: BaseURLFor(anthropic) = %q, want %q (injection happens)", got, want)
	}
}

// TestLocalDeepSeekStillRejected checks that the local/cloud-name guard still
// rejects `local: true` under the deepseek name before any dialect base
// injection could matter (deepseek gained an anthropic dialect in #109).
func TestLocalDeepSeekStillRejected(t *testing.T) {
	_, err := Load([]byte("version: 2\nserver:\n  allow_anonymous: true\nproviders:\n  deepseek:\n    local: true\n    keys: [\"k\"]\n"), LoadOptions{})
	if err == nil || !strings.Contains(err.Error(), "must state its own endpoint.base_url") {
		t.Errorf("expected the local/cloud-name rejection, got %v", err)
	}
}

// TestAnthropicPrimaryDeepSeekRejected pins the fail-loud behaviour for an
// anthropic-first deepseek provider without its own base_url: the injected
// dialect_base_urls entry would target the primary dialect, which validation
// rejects. The documented way out is base_url: https://api.deepseek.com/anthropic
// (which then suppresses the injection, since the base differs from the
// cloud default).
func TestAnthropicPrimaryDeepSeekRejected(t *testing.T) {
	_, err := Load([]byte("version: 2\nserver:\n  allow_anonymous: true\nproviders:\n  deepseek:\n    endpoint:\n      dialects: [anthropic]\n    keys: [\"k\"]\n"), LoadOptions{})
	if err == nil || !strings.Contains(err.Error(), "must not override the primary dialect") {
		t.Errorf("expected the primary-dialect override rejection, got %v", err)
	}

	// Stating the anthropic base_url suppresses the injection, so the
	// anthropic-primary config loads with base_url carrying the anthropic path.
	cfg, err := Load([]byte("version: 2\nserver:\n  allow_anonymous: true\nproviders:\n  deepseek:\n    endpoint:\n      base_url: https://api.deepseek.com/anthropic\n      dialects: [anthropic]\n    keys: [\"k\"]\n"), LoadOptions{})
	if err != nil {
		t.Fatalf("anthropic base_url with dialects [anthropic]: %v", err)
	}
	p := cfg.Providers["deepseek"]
	if got, want := p.BaseURLFor("anthropic"), "https://api.deepseek.com/anthropic"; got != want {
		t.Errorf("BaseURLFor(anthropic) = %q, want %q", got, want)
	}
	if len(p.Endpoint.DialectBaseURLs) != 0 {
		t.Errorf("no injection expected with a non-default base_url, got %v", p.Endpoint.DialectBaseURLs)
	}

	// The two-dialect variant the docs point at: anthropic primary on the
	// anthropic base, with the openai dialect overridden to the OpenAI base.
	cfg2, err := Load([]byte("version: 2\nserver:\n  allow_anonymous: true\nproviders:\n  deepseek:\n    endpoint:\n      base_url: https://api.deepseek.com/anthropic\n      dialects: [anthropic, openai]\n      dialect_base_urls:\n        openai: https://api.deepseek.com\n    keys: [\"k\"]\n"), LoadOptions{})
	if err != nil {
		t.Fatalf("two-dialect anthropic-first deepseek: %v", err)
	}
	p2 := cfg2.Providers["deepseek"]
	if got, want := p2.BaseURLFor("anthropic"), "https://api.deepseek.com/anthropic"; got != want {
		t.Errorf("BaseURLFor(anthropic) = %q, want %q", got, want)
	}
	if got, want := p2.BaseURLFor("openai"), "https://api.deepseek.com"; got != want {
		t.Errorf("BaseURLFor(openai) = %q, want %q", got, want)
	}
}
