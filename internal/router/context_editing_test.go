package router

import (
	"context"
	"net/http"
	"net/http/httptest"
	"reflect"
	"testing"

	"github.com/mwpastore/marv/internal/catalog"
	"github.com/mwpastore/marv/internal/config"
)

// Declaring context_editing changes NOTHING about dialect selection or routing
// (the issue #109 trap: declaring the Anthropic dialect silently flipped
// translated traffic to native passthrough). Two otherwise-identical virtual
// models — one whose provider declares context_editing, one that declares
// nothing — must route the same request identically in every dialect, and the
// capability must never prune or reject: the decisions must match field for
// field on the parts that describe dispatch.
func TestContextEditingDoesNotAffectDialectSelection(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte(`{"data":[{"id":"m"}]}`))
	}))
	t.Cleanup(srv.Close)
	provider := func(name, dialect, caps string) string {
		return "  " + name + ":\n    endpoint: { dialects: [" + dialect + "], base_url: " + srv.URL + " }\n" +
			"    keys: [sk-test]\n    passthrough: [m]\n    default_capabilities: {" + caps + "}\n"
	}
	rawYAML := "version: 2\nproviders:\n" +
		provider("plain", "openai", "") +
		provider("declared", "openai", "context_editing: [clear_tool_uses, clear_thinking, compact]") +
		provider("empty", "openai", "context_editing: []") +
		provider("anth", "anthropic", "context_editing: [clear_tool_uses, clear_thinking, compact]") +
		"virtual_providers:\n  virtual:\n    models:\n" +
		"      plain-m:\n        type: simple\n        route:\n          target: plain/m\n" +
		"      declared-m:\n        type: simple\n        route:\n          target: declared/m\n" +
		"      empty-m:\n        type: simple\n        route:\n          target: empty/m\n" +
		"      anth-m:\n        type: simple\n        route:\n          target: anth/m\n" +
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

	// dispatch is everything about a decision that describes dispatch: the
	// chosen target's upstream ID and wire settings, and the dialects the
	// virtual model serves. The provider NAME differs between the compared
	// models by construction, so it is not part of the comparison.
	type dispatch struct {
		upstream string
		primary  string
		speaks   []string
		dialects []string
	}
	routed := func(model, dialect string, caps catalog.RequestCapabilities) dispatch {
		t.Helper()
		d, err := rt.Route(context.Background(), Request{
			VirtualKeySecret: "vk-test", RequestedModel: model, Dialect: dialect, Capabilities: caps,
		})
		if err != nil {
			t.Fatalf("%s/%s: route: %v", model, dialect, err)
		}
		cand := d.Candidates[0]
		return dispatch{
			upstream: cand.UpstreamModel,
			primary:  cand.ProviderCfg.PrimaryDialect(),
			speaks:   cand.ProviderCfg.Endpoint.Dialects,
			dialects: rt.Snapshot().VirtualModelDialects(model),
		}
	}
	// The declared provider must dispatch exactly like the undeclared one, in
	// both chat dialects, with and without request capabilities.
	for _, dialect := range []string{"openai", "anthropic"} {
		for _, caps := range []catalog.RequestCapabilities{
			{},
			{HasTools: true, HasImages: true},
		} {
			want := routed("virtual/plain-m", dialect, caps)
			for _, model := range []string{"virtual/declared-m", "virtual/empty-m"} {
				if got := routed(model, dialect, caps); !reflect.DeepEqual(got, want) {
					t.Errorf("%s/%s caps=%v: dispatch = %+v, want %+v (context_editing must not influence routing)", model, dialect, caps, got, want)
				}
			}
		}
	}
	// The anthropic-dialect provider serves the anthropic dialect natively and
	// translates for openai requests; declaring the capability on it changes
	// neither the dialects it serves nor the target chosen.
	anthPlain := routed("virtual/anth-m", "anthropic", catalog.RequestCapabilities{})
	if anthPlain.primary != "anthropic" || anthPlain.upstream != "m" {
		t.Errorf("anth-m dispatch = %+v, want primary anthropic serving m", anthPlain)
	}
}
