package router

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/mwpastore/marv/internal/catalog"
	"github.com/mwpastore/marv/internal/config"
)

// newResponsesCatchAllRouter builds a router whose top-level routing.catch_all is
// catchAll, over two OpenAI providers: cloud (no stated responses_api on m1) and decl
// (default_capabilities responses_api: false on d). The virtual models vm-unset and
// vm-declared route to cloud/m1 and decl/d.
func newResponsesCatchAllRouter(t *testing.T, catchAll string) *Router {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/v1/models" {
			_, _ = w.Write([]byte(`{"data":[{"id":"m1"},{"id":"d"}]}`))
			return
		}
		w.WriteHeader(http.StatusNotFound)
	}))
	t.Cleanup(srv.Close)

	rawYAML := `
version: 2
providers:
  cloud:
    endpoint:
      dialects: [openai]
      base_url: ` + srv.URL + `
    keys: [sk-test]
    passthrough: [m1]
  decl:
    endpoint:
      dialects: [openai]
      base_url: ` + srv.URL + `
    keys: [sk-test]
    passthrough: [d]
    default_capabilities:
      responses_api: false
routing:
  catch_all: ` + catchAll + `
virtual_providers:
  virtual:
    models:
      vm-unset:
        type: simple
        route:
          target: cloud/m1
      vm-declared:
        type: simple
        route:
          target: decl/d
virtual_keys:
  tester:
    name: Tester
    key: vk-test
`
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
	return rt
}

// routeResponsesUnknown routes a /v1/responses request, as the proxy builds it, for an
// unknown model the top-level catch_all serves.
func routeResponsesUnknown(rt *Router) (*Decision, error) {
	return rt.Route(context.Background(), Request{
		VirtualKeySecret:     "vk-test",
		RequestedModel:       "unknown/thing",
		Dialect:              "openai",
		RequireNativeDialect: true,
		Capabilities:         catalog.RequestCapabilities{ResponsesAPI: true},
	})
}

// Under the top-level catch_all, a /v1/responses request reaches an OpenAI target whose
// responses_api is unset, and a target declared responses_api: false is pruned, directly
// or through a virtual model.
func TestTopCatchAllResponsesAPI(t *testing.T) {
	for _, catchAll := range []string{"cloud/m1", "virtual/vm-unset"} {
		dec, err := routeResponsesUnknown(newResponsesCatchAllRouter(t, catchAll))
		if err != nil {
			t.Fatalf("catch_all %s: an unset responses_api must be routed, got %v", catchAll, err)
		}
		if !dec.UsedTopCatchAll || len(dec.Candidates) == 0 || dec.Candidates[0].CanonicalID != "cloud/m1" {
			t.Fatalf("catch_all %s: want cloud/m1 routed, got %+v", catchAll, dec)
		}
	}

	dec, err := routeResponsesUnknown(newResponsesCatchAllRouter(t, "decl/d"))
	if !errors.Is(err, ErrCapabilityMismatch) {
		t.Fatalf("a declared responses_api: false must prune the top-level catch-all target, got %v", err)
	}
	if len(dec.CapabilityRejections) != 1 || dec.CapabilityRejections[0].Source == nil ||
		dec.CapabilityRejections[0].Source.Kind != config.SourceProviderDefault {
		t.Fatalf("want one provider_default rejection, got %+v", dec.CapabilityRejections)
	}

	_, err = routeResponsesUnknown(newResponsesCatchAllRouter(t, "virtual/vm-declared"))
	if !errors.Is(err, ErrDialectMismatch) {
		t.Fatalf("a declared responses_api: false must prune through the catch-all's virtual model, got %v", err)
	}
	if strings.Contains(err.Error(), "vm-declared") {
		t.Fatalf("the error names a model the client did not ask for: %v", err)
	}
}
