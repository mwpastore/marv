package router

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"slices"
	"testing"

	"github.com/mwpastore/marv/internal/catalog"
	"github.com/mwpastore/marv/internal/config"
)

// newLearnedCatchAllRouter builds a router whose top-level routing.catch_all is
// catchAll, over two providers: cloud (no stated responses_api on m1/m2) and
// decl (default_capabilities responses_api: false on d). The virtual models
// vm-unknown and vm-declared route to cloud/m1 and decl/d, vm-complex is a
// complex model whose classes hang off m1/m2, and vm-fallback's simple route
// carries cloud/m2 as a weighted fallback, so the catch-all can be aimed at a
// concrete target or through any of them.
func newLearnedCatchAllRouter(t *testing.T, catchAll string, clf Classifier) (*Router, *catalog.Catalog) {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/v1/models" {
			_, _ = w.Write([]byte(`{"data":[{"id":"m1"},{"id":"m2"},{"id":"d"}]}`))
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
      dialects: [anthropic]
      base_url: ` + srv.URL + `
    keys: [sk-test]
    passthrough: [m1, m2]
  decl:
    endpoint:
      dialects: [anthropic]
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
      vm-unknown:
        type: simple
        route:
          target: cloud/m1
      vm-declared:
        type: simple
        route:
          target: decl/d
      vm-complex:
        type: complex
        classifier:
          target: cloud/m2
        catch_all:
          target: decl/d
        classes:
          - name: learned-primary
            signals: ["responses api"]
            examples: ["serve the responses route"]
            route:
              target: cloud/m2
          - name: fb-learned
            signals: ["fallback only"]
            examples: ["keep the learned fallback"]
            route:
              target: cloud/m1
              fallbacks:
                - target: cloud/m2
                  weight: 100
      vm-fallback:
        type: simple
        route:
          target: cloud/m1
          fallbacks:
            - target: cloud/m2
              weight: 100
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
	rt, err := New(cfg, cat, clf)
	if err != nil {
		t.Fatalf("new router: %v", err)
	}
	return rt, cat
}

// A request that needs the Responses API itself, for an unknown model the
// top-level catch_all serves.
func routeNeedingUnknown(rt *Router) (*Decision, error) {
	return rt.Route(context.Background(), Request{
		VirtualKeySecret: "vk-test",
		RequestedModel:   "unknown/thing",
		Capabilities:     catalog.RequestCapabilities{ResponsesAPI: true},
	})
}

// The top-level catch-all exemption is learned-only, in both catch-all shapes:
// a learned responses_api negative never prunes (directly, or through a simple
// virtual model), while a DECLARED false still prunes exactly as before.
func TestTopCatchAllCapabilityExemptionIsLearnedOnly(t *testing.T) {
	// Concrete shape, learned: the catch-all target is forwarded, not pruned.
	rt, cat := newLearnedCatchAllRouter(t, "cloud/m1", nil)
	cat.NoteResponsesMissing("cloud", "m1")
	dec, err := routeNeedingUnknown(rt)
	if err != nil {
		t.Fatalf("a learned negative must not prune the top-level catch-all target, got %v", err)
	}
	if !dec.UsedTopCatchAll || len(dec.Candidates) == 0 || dec.Candidates[0].CanonicalID != "cloud/m1" {
		t.Fatalf("want the catch-all target routed, got %+v (err %v)", dec, err)
	}
	for _, cr := range dec.CapabilityRejections {
		if cr.Target == "cloud/m1" {
			t.Fatalf("an exempted learned value must record no rejection, got %+v", cr)
		}
	}

	// Concrete shape, negative control: a DECLARED false still prunes.
	rt, _ = newLearnedCatchAllRouter(t, "decl/d", nil)
	dec, err = routeNeedingUnknown(rt)
	if !errors.Is(err, ErrCapabilityMismatch) {
		t.Fatalf("a DECLARED responses_api: false must still prune the top-level catch-all target, got %v", err)
	}
	if len(dec.CapabilityRejections) != 1 || dec.CapabilityRejections[0].Source == nil ||
		dec.CapabilityRejections[0].Source.Kind != config.SourceProviderDefault {
		t.Fatalf("want one provider_default rejection, got %+v", dec.CapabilityRejections)
	}

	// Virtual shape, learned: the exemption survives the virtual model's own
	// resolution (the path that answered ErrNoEligibleTarget before the fix).
	rt, cat = newLearnedCatchAllRouter(t, "virtual/vm-unknown", nil)
	cat.NoteResponsesMissing("cloud", "m1")
	dec, err = routeNeedingUnknown(rt)
	if err != nil {
		t.Fatalf("a learned negative must not prune through the catch-all's virtual model, got %v", err)
	}
	if !dec.UsedTopCatchAll || len(dec.Candidates) == 0 || dec.Candidates[0].CanonicalID != "cloud/m1" {
		t.Fatalf("want the virtual model's target routed, got %+v (err %v)", dec, err)
	}

	// Virtual shape, negative control: a DECLARED false still prunes.
	rt, _ = newLearnedCatchAllRouter(t, "virtual/vm-declared", nil)
	_, err = routeNeedingUnknown(rt)
	if !errors.Is(err, ErrNoEligibleTarget) {
		t.Fatalf("a DECLARED responses_api: false must still prune through the catch-all's virtual model, got %v", err)
	}

	// Complex shape, learned: classEligibleForClassification must exempt the
	// learned target on the class PRIMARY (Rule A), and a class whose only
	// healthy fallback is the learned target must survive via
	// hasHealthyCapableFallback. Both classes must reach the classifier, and
	// the chosen class must resolve to the learned target.
	clf := &stubClassifier{returnClass: "fb-learned"}
	rt, cat = newLearnedCatchAllRouter(t, "virtual/vm-complex", clf)
	cat.NoteResponsesMissing("cloud", "m2")
	// m1 is unhealthy, so fb-learned survives only through its learned fallback.
	cat.SetModelHealthForTest("cloud/m1", catalog.StatusUnhealthy, nil)
	dec, err = routeNeedingUnknown(rt)
	if err != nil {
		t.Fatalf("a learned negative must not prune the classes of the catch-all's complex virtual model (want no ErrNoEligibleTarget), got %v", err)
	}
	if !dec.UsedTopCatchAll {
		t.Fatalf("want the request served through the top-level catch-all, got %+v", dec)
	}
	if !slices.Contains(clf.lastClasses, "learned-primary") || !slices.Contains(clf.lastClasses, "fb-learned") {
		t.Fatalf("both classes must survive class pruning on a learned negative, offered to the classifier: %v", clf.lastClasses)
	}
	if len(dec.Candidates) == 0 || dec.Candidates[0].CanonicalID != "cloud/m2" {
		t.Fatalf("the chosen class must resolve to the learned target, got %+v", dec.Candidates)
	}
	for _, cr := range dec.CapabilityRejections {
		if cr.Target == "cloud/m2" {
			t.Fatalf("an exempted learned value must record no rejection, got %+v", cr)
		}
	}

	// Simple shape with a weighted fallback: the fallback eligibility check in
	// resolveRouteSpec must keep a learned target as a fallback candidate.
	rt, cat = newLearnedCatchAllRouter(t, "virtual/vm-fallback", nil)
	cat.NoteResponsesMissing("cloud", "m2")
	dec, err = routeNeedingUnknown(rt)
	if err != nil {
		t.Fatalf("a learned negative must not error on the catch-all's fallback route, got %v", err)
	}
	if !dec.UsedTopCatchAll || len(dec.Candidates) != 2 ||
		dec.Candidates[0].CanonicalID != "cloud/m1" || dec.Candidates[1].CanonicalID != "cloud/m2" {
		t.Fatalf("the learned weighted fallback must be retained, got %+v (err %v)", dec.Candidates, err)
	}
}
