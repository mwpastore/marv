package router

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/mwpastore/marv/internal/catalog"
	"github.com/mwpastore/marv/internal/config"
)

// A virtual model left with no candidate for a Responses API request fails as a client
// error when no target could ever serve it, and as unavailable (retryable) when one could.
func TestResponsesUnservableVirtualModel(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte(`{"data":[{"id":"m"}]}`))
	}))
	t.Cleanup(srv.Close)
	provider := func(name, dialect, caps string) string {
		return "  " + name + ":\n    endpoint: { dialects: [" + dialect + "], base_url: " + srv.URL + " }\n" +
			"    keys: [sk-test]\n    passthrough: [m]\n    default_capabilities: {" + caps + "}\n"
	}
	simple := func(name, target, fallback string) string {
		out := "      " + name + ":\n        type: simple\n        route:\n          target: " + target + "\n"
		if fallback != "" {
			out += "          fallbacks: [{ target: " + fallback + ", weight: 100 }]\n"
		}
		return out
	}
	complexVM := func(name, catchAll, classTarget string) string {
		out := "      " + name + ":\n        type: complex\n        classifier: { target: good/m }\n        catch_all: { target: " + catchAll + " }\n        classes:\n"
		for _, cls := range []string{"a", "b"} {
			out += "          - { name: " + cls + ", signals: [x], examples: [x], route: { target: " + classTarget + " } }\n"
		}
		return out
	}
	rawYAML := "version: 2\nproviders:\n" +
		provider("good", "openai", "") +
		provider("decl", "openai", "responses_api: false") +
		provider("bare", "openai", "hosted_tools: []") +
		provider("anth", "anthropic", "") +
		strings.Replace(provider("loc", "openai", ""), "    keys", "    local: true\n    keys", 1) +
		"routing:\n  rules:\n    - { name: steer, scope: all, when: 'model == \"good/m\" && \"x-steer\" in headers', target: virtual/none }\n" +
		"virtual_providers:\n  virtual:\n    models:\n" +
		simple("none", "decl/m", "anth/m") +
		complexVM("inner-none", "anth/m", "decl/m") +
		simple("nested-none", "virtual/inner-none", "") +
		simple("some", "decl/m", "good/m") +
		simple("decl-only", "decl/m", "") +
		simple("tools-anth", "bare/m", "anth/m") +
		simple("local-some", "decl/m", "") + "          local_fallback: loc/m\n" +
		complexVM("class-only", "anth/m", "good/m") +
		complexVM("inner-some", "good/m", "decl/m") +
		simple("nested-some", "virtual/inner-some", "") +
		simple("no-tools", "bare/m", "decl/m") +
		complexVM("catch-tools", "bare/m", "decl/m") +
		"virtual_keys:\n  tester: { name: Tester, key: vk-test }\n"
	cfg, err := config.Load([]byte(rawYAML), config.LoadOptions{})
	if err != nil {
		t.Fatalf("load config: %v\n%s", err, rawYAML)
	}
	cat, err := catalog.New(cfg, nil)
	if err != nil {
		t.Fatalf("new catalog: %v", err)
	}
	cat.RefreshAll(context.Background())
	rt, err := New(cfg, cat, nil)
	if err != nil {
		t.Fatalf("new router: %v", err)
	}
	route := func(model string, headers map[string]string, caps catalog.RequestCapabilities) error {
		_, err := rt.Route(context.Background(), Request{
			VirtualKeySecret: "vk-test", RequestedModel: model, Dialect: "openai", Headers: headers,
			RequireNativeDialect: caps.ResponsesAPI, Capabilities: caps,
		})
		return err
	}
	plain := catalog.RequestCapabilities{ResponsesAPI: true}
	search := catalog.RequestCapabilities{ResponsesAPI: true, HostedTools: []string{"web_search"}}

	// good/m is the only target that can serve everything; it is down throughout.
	// (A catch_all target is asked even when unhealthy, so it is drained as well.)
	cat.SetModelHealthForTest("good/m", catalog.StatusUnhealthy, nil)
	rt.Breaker().Drain("good/m", time.Hour, "test")
	cat.SetModelHealthForTest("bare/m", catalog.StatusUnhealthy, &config.Capabilities{HostedTools: &[]string{}})
	for _, tc := range []struct {
		model string
		caps  catalog.RequestCapabilities
		want  error
		text  string
	}{
		{"virtual/none", plain, ErrDialectMismatch, `no target of virtual model "virtual/none" serves the OpenAI Responses API`},
		{"virtual/nested-none", plain, ErrDialectMismatch, `"virtual/nested-none"`},
		{"virtual/some", plain, ErrNoEligibleTarget, ""},
		{"virtual/nested-some", plain, ErrNoEligibleTarget, ""},
		{"virtual/no-tools", plain, ErrNoEligibleTarget, ""},
		{"virtual/no-tools", search, ErrCapabilityMismatch, "hosted tools"},
		{"virtual/some", search, ErrNoEligibleTarget, ""},
		// Only a class target could serve it.
		{"virtual/class-only", plain, ErrNoEligibleTarget, ""},
		// anth/m states no hosted_tools, but does not serve the API.
		{"virtual/tools-anth", search, ErrCapabilityMismatch, "hosted tools"},
		// A local_fallback is used only for local-only requests.
		{"virtual/local-some", plain, ErrDialectMismatch, "virtual/local-some"},
	} {
		err := route(tc.model, nil, tc.caps)
		if !errors.Is(err, tc.want) || !strings.Contains(err.Error(), tc.text) {
			t.Errorf("%s %v: got %v, want %v containing %q", tc.model, tc.caps.HostedTools, err, tc.want, tc.text)
		}
	}

	// Reached through a routing rule, the virtual model is not named.
	err = route("good/m", map[string]string{"x-steer": "1"}, plain)
	if !errors.Is(err, ErrDialectMismatch) || strings.Contains(err.Error(), "virtual/none") {
		t.Errorf("steered request: got %v, want a dialect mismatch that names no model", err)
	}

	// A catch_all target is not capability-checked, so missing hosted tools do not make
	// the request unservable: drained, it is unavailable.
	rt.Breaker().Drain("bare/m", time.Hour, "test")
	if err := route("virtual/catch-tools", nil, search); !errors.Is(err, ErrNoEligibleTarget) {
		t.Errorf("catch_all: got %v, want ErrNoEligibleTarget", err)
	}

	// A local-only request keeps its own error.
	if err := route("virtual/none:local-only", nil, plain); !errors.Is(err, ErrLocalOnlyViolation) {
		t.Errorf("local-only: got %v, want ErrLocalOnlyViolation", err)
	}

	// Other endpoints keep their behaviour: responses_api means nothing to them.
	no := false
	cat.SetModelHealthForTest("decl/m", catalog.StatusUnhealthy, &config.Capabilities{ResponsesAPI: &no})
	if err := route("virtual/decl-only", nil, catalog.RequestCapabilities{}); !errors.Is(err, ErrNoEligibleTarget) {
		t.Errorf("chat request: got %v, want ErrNoEligibleTarget", err)
	}
}
