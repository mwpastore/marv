package proxy

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"

	"github.com/mwpastore/marv/internal/catalog"
	"github.com/mwpastore/marv/internal/config"
	"github.com/mwpastore/marv/internal/router"
	"github.com/mwpastore/marv/internal/telemetry"
)

// newResponsesLearnedHarness builds a config with both catch-all shapes aimed at
// a server that does not serve /v1/responses:
//   - top-level routing.catch_all: an unknown model lands on nores/m;
//   - virtual/ca: a complex virtual model whose classifier always fails, so its
//     catch_all target nores/m is the terminal escape hatch.
type responsesLearnedHarness struct {
	t      *testing.T
	url    string
	server *Server
	nores  *responsesMock
	decl   *responsesMock // only set by the virtual-shape harness
}

func newResponsesLearnedHarness(t *testing.T) *responsesLearnedHarness {
	t.Helper()
	good := newResponsesMock(t, "good", true)
	clsf := newResponsesMock(t, "clsf", false) // classifier: never answers
	nores := newResponsesMock(t, "nores", false)
	rawYAML := `
version: 2
server:
  allow_anonymous: true
routing:
  catch_all: nores/m
providers:
  good:
    endpoint:
      base_url: ` + good.srv.URL + `
    keys: ["k"]
    passthrough: ["m"]
  clsf:
    endpoint:
      base_url: ` + clsf.srv.URL + `
    keys: ["k"]
    passthrough: ["c"]
  nores:
    endpoint:
      engine: vllm
      base_url: ` + nores.srv.URL + `
    keys: ["k"]
    passthrough: ["m"]
virtual_providers:
  virtual:
    models:
      ca:
        type: complex
        classifier:
          target: clsf/c
        catch_all:
          target: nores/m
        classes:
          - name: fast
            signals: ["quick"]
            examples: ["hi"]
            route:
              target: good/m
          - name: slow
            signals: ["deep"]
            examples: ["design a kernel"]
            route:
              target: good/m
`
	h := newResponsesLearnedServer(t, rawYAML)
	h.nores = nores
	return h
}

// newResponsesLearnedVMHarness builds a config whose top-level routing.catch_all
// resolves to a SIMPLE virtual model — the shape in which the router's virtual
// resolution must treat a learned negative as unknown too. catchAll selects the
// virtual model: virtual/vm-unknown routes to a target with no stated
// responses_api; virtual/vm-declared routes to a target DECLARED
// responses_api: false.
func newResponsesLearnedVMHarness(t *testing.T, catchAll string) *responsesLearnedHarness {
	t.Helper()
	decl := newResponsesMock(t, "decl", false)
	nores := newResponsesMock(t, "nores", false)
	rawYAML := `
version: 2
server:
  allow_anonymous: true
routing:
  catch_all: ` + catchAll + `
providers:
  nores:
    endpoint:
      engine: vllm
      base_url: ` + nores.srv.URL + `
    keys: ["k"]
    passthrough: ["m"]
  decl:
    endpoint:
      base_url: ` + decl.srv.URL + `
    keys: ["k"]
    passthrough: ["m"]
    default_capabilities:
      responses_api: false
virtual_providers:
  virtual:
    models:
      vm-unknown:
        type: simple
        route:
          target: nores/m
      vm-declared:
        type: simple
        route:
          target: decl/m
`
	h := newResponsesLearnedServer(t, rawYAML)
	h.nores = nores
	h.decl = decl
	return h
}

// newResponsesLearnedServer loads cfg and serves it, wiring catalog, router and
// the proxy server the tests inspect.
func newResponsesLearnedServer(t *testing.T, rawYAML string) *responsesLearnedHarness {
	t.Helper()
	cfg, err := config.Load([]byte(rawYAML), config.LoadOptions{})
	if err != nil {
		t.Fatalf("load config: %v", err)
	}
	cat, err := catalog.New(cfg, nil)
	if err != nil {
		t.Fatalf("catalog: %v", err)
	}
	cat.RefreshAll(context.Background())
	rt, err := router.New(cfg, cat, nil)
	if err != nil {
		t.Fatalf("router: %v", err)
	}
	srvServer := New(rt, cat, telemetry.New(cfg.Telemetry, nil))
	srv := httptest.NewServer(srvServer.DataHandler())
	t.Cleanup(srv.Close)
	return &responsesLearnedHarness{t: t, url: srv.URL, server: srvServer}
}

func (h *responsesLearnedHarness) post(body string) (int, http.Header, string) {
	h.t.Helper()
	resp, err := http.Post(h.url+responsesPath, "application/json", strings.NewReader(body))
	if err != nil {
		h.t.Fatalf("post: %v", err)
	}
	defer resp.Body.Close()
	b, _ := io.ReadAll(resp.Body)
	return resp.StatusCode, resp.Header, string(b)
}

// A learned negative must not prune a top-level routing.catch_all target: the
// request is forwarded to the route, the 404 is answered in the usual way (a
// Chat Completions retry, then the upstream error relayed), and no candidate is
// dropped before dispatch.
func TestLearnedNegativeDoesNotPruneTopCatchAll(t *testing.T) {
	h := newResponsesLearnedHarness(t)
	h.server.catalog.NoteResponsesMissing("nores", "m")
	h.nores.resetPaths()

	status, _, body := h.post(`{"model":"unknown/thing","input":"hi"}`)
	if status != http.StatusNotFound {
		t.Fatalf("expected the upstream 404 relayed, got status=%d body=%s", status, body)
	}
	if got := h.nores.pathsSeen(); !slices.Equal(got, []string{responsesPath, "/v1/chat/completions"}) {
		t.Fatalf("a learned negative must not prune the top-level catch-all, upstream paths = %v", got)
	}
	// A request that needs the Responses API itself is not pruned by the router
	// either: it is forwarded and the upstream 404 relayed (no chat retry for it).
	h.nores.resetPaths()
	status, _, body = h.post(`{"model":"unknown/thing","input":"hi","tools":[{"type":"web_search"}]}`)
	if status != http.StatusNotFound {
		t.Fatalf("expected the upstream 404 relayed, got status=%d body=%s", status, body)
	}
	if got := h.nores.pathsSeen(); !slices.Equal(got, []string{responsesPath}) {
		t.Fatalf("a learned negative must not prune the top-level catch-all, upstream paths = %v", got)
	}
}

// The virtual-model catch_all is the terminal escape hatch and is never
// capability-checked: a learned negative leaves it forwarding and relaying.
func TestLearnedNegativeDoesNotPruneVirtualCatchAll(t *testing.T) {
	h := newResponsesLearnedHarness(t)
	h.server.catalog.NoteResponsesMissing("nores", "m")
	h.nores.resetPaths()

	status, _, body := h.post(`{"model":"virtual/ca","input":"hi"}`)
	if status != http.StatusNotFound {
		t.Fatalf("expected the upstream 404 relayed, got status=%d body=%s", status, body)
	}
	if got := h.nores.pathsSeen(); !slices.Equal(got, []string{responsesPath, "/v1/chat/completions"}) {
		t.Fatalf("a learned negative must not prune the virtual catch_all, upstream paths = %v", got)
	}
	// A request that needs the Responses API itself reaches the catch_all too:
	// it is forwarded and the upstream 404 relayed, with no Chat Completions
	// retry for a request only the route can serve.
	h.nores.resetPaths()
	status, _, body = h.post(`{"model":"virtual/ca","input":"hi","tools":[{"type":"web_search"}]}`)
	if status != http.StatusNotFound {
		t.Fatalf("expected the upstream 404 relayed, got status=%d body=%s", status, body)
	}
	if got := h.nores.pathsSeen(); !slices.Equal(got, []string{responsesPath}) {
		t.Fatalf("a learned negative must not prune the virtual catch_all, upstream paths = %v", got)
	}
}

// The top-level catch_all resolving to a virtual model is the same escape
// hatch: a learned negative is treated as unknown through the virtual model's
// resolution too (the shape that answered 503 while that path re-ran the
// capability check), while a DECLARED responses_api: false still prunes.
func TestLearnedNegativeTopCatchAllVirtualShape(t *testing.T) {
	h := newResponsesLearnedVMHarness(t, "virtual/vm-unknown")
	h.server.catalog.NoteResponsesMissing("nores", "m")
	h.nores.resetPaths()

	// A request that needs the Responses API itself is forwarded: the upstream
	// 404 is relayed, not a pre-dispatch prune.
	status, _, body := h.post(`{"model":"unknown/thing","input":"hi","tools":[{"type":"web_search"}]}`)
	if status != http.StatusNotFound {
		t.Fatalf("expected the upstream 404 relayed, got status=%d body=%s", status, body)
	}
	if got := h.nores.pathsSeen(); !slices.Equal(got, []string{responsesPath}) {
		t.Fatalf("a learned negative must not prune the catch-all's virtual target, upstream paths = %v", got)
	}
	// A translatable request retries the 404 as Chat Completions as usual.
	h.nores.resetPaths()
	status, _, body = h.post(`{"model":"unknown/thing","input":"hi"}`)
	if status != http.StatusNotFound {
		t.Fatalf("expected the upstream 404 relayed, got status=%d body=%s", status, body)
	}
	if got := h.nores.pathsSeen(); !slices.Equal(got, []string{responsesPath, "/v1/chat/completions"}) {
		t.Fatalf("upstream paths = %v", got)
	}

	// Negative control: a DECLARED responses_api: false on the same shape still
	// prunes before dispatch (503), with no upstream call.
	h2 := newResponsesLearnedVMHarness(t, "virtual/vm-declared")
	h2.decl.resetPaths()
	status, _, body = h2.post(`{"model":"unknown/thing","input":"hi","tools":[{"type":"web_search"}]}`)
	if status != http.StatusServiceUnavailable {
		t.Fatalf("a DECLARED responses_api: false must still prune the catch-all's virtual target, got status=%d body=%s", status, body)
	}
	if got := h2.decl.pathsSeen(); len(got) != 0 {
		t.Fatalf("the pruned target must not be called, upstream paths = %v", got)
	}
}

// The streaming proof site learns the negative too: a streamed translatable
// request whose /v1/responses attempt 404s and whose Chat Completions retry is
// served commits the proof on the SSE boundary.
func TestResponsesLearnedOnStreamingProof(t *testing.T) {
	h := newResponsesHarness(t)
	h.nores.serveChat.Store(true)
	h.nores.resetPaths()
	status, hdr, body := h.post(`{"model":"virtual/nores-first","input":"hi","stream":true}`)
	if status != http.StatusOK || hdr.Get("X-Marv-Model") != "nores/m" {
		t.Fatalf("status=%d model=%q body=%s", status, hdr.Get("X-Marv-Model"), body)
	}
	rec := h.lastRecord()
	if rec.Attempts != 2 || !rec.Translated {
		t.Fatalf("decision record: attempts=%d translated=%v", rec.Attempts, rec.Translated)
	}
	if got := h.nores.pathsSeen(); !slices.Equal(got, []string{responsesPath, "/v1/chat/completions"}) {
		t.Fatalf("upstream paths = %v", got)
	}
	e, ok := h.server.catalog.Get("nores/m")
	if !ok || e.Capabilities == nil || e.Capabilities.ResponsesAPI == nil || *e.Capabilities.ResponsesAPI {
		t.Fatalf("the streamed proof must learn the negative, got %+v", e)
	}
	if s := e.CapSources.Source("responses_api"); s == nil || s.Kind != config.SourceLearned {
		t.Fatalf("learned provenance missing, got %+v", s)
	}
}

// A directly named model with a live learned negative answers 400 for a request
// that needs the Responses API, with zero upstream calls, and the client-facing
// text names neither the provider nor the upstream model.
func TestLearnedNegativeDirectNamedRouteNeedingGets400(t *testing.T) {
	h := newResponsesHarness(t)
	h.nores.serveChat.Store(true)
	// Establish the learned negative through the virtual route's proof.
	if status, hdr, _ := h.post(`{"model":"virtual/nores-first","input":"hi"}`); status != http.StatusOK || hdr.Get("X-Marv-Model") != "nores/m" {
		t.Fatalf("proof request: status=%d model=%q", status, hdr.Get("X-Marv-Model"))
	}

	h.nores.resetPaths()
	status, _, body := h.post(`{"model":"nores/m","input":"hi","tools":[{"type":"web_search"}]}`)
	if status != http.StatusBadRequest {
		t.Fatalf("expected 400 for a directly named route-needing request, got status=%d body=%s", status, body)
	}
	if got := h.nores.pathsSeen(); len(got) != 0 {
		t.Fatalf("the 400 must come before any upstream call, paths = %v", got)
	}
	if !strings.Contains(body, "learned at request time") {
		t.Fatalf("the rejection must name the learned source kind, body=%s", body)
	}
	for _, leak := range []string{"nores", "vllm"} {
		if strings.Contains(strings.ToLower(body), leak) {
			t.Fatalf("client-facing text %q leaks %q", body, leak)
		}
	}
}

// The single-model GET path omits the learned value exactly like the listing.
func TestLearnedNegativeOmittedFromSingleModelListing(t *testing.T) {
	h := newResponsesHarness(t)
	h.nores.serveChat.Store(true)
	if status, hdr, _ := h.post(`{"model":"virtual/nores-first","input":"hi"}`); status != http.StatusOK || hdr.Get("X-Marv-Model") != "nores/m" {
		t.Fatalf("proof request: status=%d model=%q", status, hdr.Get("X-Marv-Model"))
	}
	resp, err := http.Get(h.url + "/v1/models/nores/m")
	if err != nil {
		t.Fatalf("get single model: %v", err)
	}
	defer resp.Body.Close()
	b, _ := io.ReadAll(resp.Body)
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status=%d body=%s", resp.StatusCode, b)
	}
	var obj map[string]any
	if err := json.Unmarshal(b, &obj); err != nil {
		t.Fatalf("decode: %v (%s)", err, b)
	}
	if _, ok := obj["marv_capabilities"]; ok {
		t.Fatalf("GET /v1/models/nores/m must omit marv_capabilities for a learned-only value: %s", b)
	}
}
