package router

import (
	"context"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/mwpastore/marv/internal/catalog"
	"github.com/mwpastore/marv/internal/config"
)

// WI-16 (issue #153): the `:clear-stale` client modifier is a one-way ratchet
// on the route's resolved context_management mode: it moves allow → on and can
// never move off → on. The router resolves the mode per concrete candidate.
func TestClearStaleRatchetOnResolvedTarget(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte(`{"data":[{"id":"m"}]}`))
	}))
	t.Cleanup(srv.Close)
	provider := func(name, cm string) string {
		return "  " + name + ":\n    endpoint: { dialects: [anthropic], base_url: " + srv.URL + " }\n" +
			"    keys: [sk-test]\n    passthrough: [m]\n" + cm
	}
	rawYAML := "version: 2\nproviders:\n" +
		provider("allowp", "    context_management: {mode: allow}\n") +
		provider("offp", "    context_management: {mode: off}\n") +
		provider("onp", "    context_management: {mode: on}\n") +
		"virtual_providers:\n  virtual:\n    models:\n" +
		"      allow-m:\n        type: simple\n        route:\n          target: allowp/m\n" +
		"      off-m:\n        type: simple\n        route:\n          target: offp/m\n" +
		"      on-m:\n        type: simple\n        route:\n          target: onp/m\n" +
		"virtual_keys:\n  tester: { name: Tester, key: vk-test }\n"
	cfg, err := config.Load([]byte(rawYAML), config.LoadOptions{})
	if err != nil {
		t.Fatalf("load config: %v", err)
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

	routeMode := func(t *testing.T, model string) string {
		t.Helper()
		dec, err := rt.Route(context.Background(), Request{
			VirtualKeySecret: "vk-test",
			RequestedModel:   model,
			Dialect:          "anthropic",
		})
		if err != nil {
			t.Fatalf("route %q: %v", model, err)
		}
		if len(dec.Plan) == 0 || dec.Plan[0].Target == nil {
			t.Fatalf("route %q: no candidate", model)
		}
		return dec.Plan[0].Target.ContextManagement.Mode
	}

	if got := routeMode(t, "virtual/allow-m"); got != config.ContextManagementModeAllow {
		t.Errorf("plain allow route: mode = %q, want allow", got)
	}
	if got := routeMode(t, "virtual/allow-m:clear-stale"); got != config.ContextManagementModeOn {
		t.Errorf("allow + :clear-stale: mode = %q, want on", got)
	}
	if got := routeMode(t, "virtual/off-m:clear-stale"); got != config.ContextManagementModeOff {
		t.Errorf("off + :clear-stale: mode = %q, want off (ratchet is one-way)", got)
	}
	if got := routeMode(t, "virtual/on-m:clear-stale"); got != config.ContextManagementModeOn {
		t.Errorf("on + :clear-stale: mode = %q, want on", got)
	}
	if got := routeMode(t, "virtual/off-m"); got != config.ContextManagementModeOff {
		t.Errorf("plain off route: mode = %q, want off", got)
	}
}

// The context-management merge order is provider setting < provider model
// override < inherited virtual-model/class setting (most specific wins), with
// `:clear-stale` ratcheted on top of whatever wins. A provider model override
// must NOT beat the inherited class/VM setting.
func TestContextManagementMergeOrderClassBeatsModelOverride(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte(`{"data":[{"id":"m"}]}`))
	}))
	t.Cleanup(srv.Close)
	rawYAML := "version: 2\nproviders:\n" +
		"  p:\n    endpoint: { dialects: [anthropic], base_url: " + srv.URL + " }\n" +
		"    keys: [sk-test]\n    passthrough: [m]\n" +
		"    context_management: {mode: on}\n" +
		"    models:\n      m:\n        context_management: {mode: off}\n" +
		"virtual_providers:\n  virtual:\n    models:\n" +
		"      plain-m:\n        type: simple\n        route:\n          target: p/m\n" +
		"      inherit-m:\n        type: complex\n" +
		"        classifier: { target: p/m }\n" +
		"        catch_all: { target: p/m }\n" +
		"        classes:\n" +
		"          - name: cm\n" +
		"            signals: [\"s\"]\n" +
		"            examples: [\"e\"]\n" +
		"            route: { target: p/m }\n" +
		"            context_management: {mode: allow}\n" +
		"          - name: other\n" +
		"            signals: [\"t\"]\n" +
		"            examples: [\"t\"]\n" +
		"            route: { target: p/m }\n" +
		"virtual_keys:\n  tester: { name: Tester, key: vk-test }\n"
	cfg, err := config.Load([]byte(rawYAML), config.LoadOptions{})
	if err != nil {
		t.Fatalf("load config: %v", err)
	}
	cat, err := catalog.New(cfg, nil)
	if err != nil {
		t.Fatalf("new catalog: %v", err)
	}
	cat.RefreshAll(context.Background())
	clf := &stubClassifier{returnClass: "cm"}
	rt, err := New(cfg, cat, clf)
	if err != nil {
		t.Fatalf("new router: %v", err)
	}

	routeMode := func(t *testing.T, model string) string {
		t.Helper()
		dec, err := rt.Route(context.Background(), Request{
			VirtualKeySecret: "vk-test",
			RequestedModel:   model,
			Dialect:          "anthropic",
		})
		if err != nil {
			t.Fatalf("route %q: %v", model, err)
		}
		if len(dec.Plan) == 0 || dec.Plan[0].Target == nil {
			t.Fatalf("route %q: no candidate", model)
		}
		return dec.Plan[0].Target.ContextManagement.Mode
	}

	// No inheritance: the provider model override beats the provider setting.
	if got := routeMode(t, "virtual/plain-m"); got != config.ContextManagementModeOff {
		t.Errorf("plain route: mode = %q, want off (model override beats provider)", got)
	}
	// Inherited class setting beats the provider model override.
	if got := routeMode(t, "virtual/inherit-m"); got != config.ContextManagementModeAllow {
		t.Errorf("inherited class route: mode = %q, want allow (class beats model override)", got)
	}
	// :clear-stale ratchets the inherited allow to on.
	if got := routeMode(t, "virtual/inherit-m:clear-stale"); got != config.ContextManagementModeOn {
		t.Errorf("inherited class + :clear-stale: mode = %q, want on", got)
	}
}
