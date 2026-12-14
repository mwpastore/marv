package proxy

// Tests for the retrieval endpoints (roadmap item 7): POST /v1/embeddings and
// POST /v1/rerank — passthrough plus model routing, no inspection, no classifier,
// no translation, and the same :local-only guarantee as the inference pipeline.

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/mwpastore/marv/internal/catalog"
	"github.com/mwpastore/marv/internal/config"
	"github.com/mwpastore/marv/internal/router"
	"github.com/mwpastore/marv/internal/telemetry"
)

type retrievalFixture struct {
	embSrv      *httptest.Server
	cloudSrv    *httptest.Server
	dataSrv     *httptest.Server
	tel         *telemetry.Collector
	embHits     atomic.Int32
	cloudHits   atomic.Int32
	embStatus   atomic.Int32 // when set, /v1/embeddings and /v1/rerank answer with it
	cloudStatus atomic.Int32 // same, for the cloud server (answers with Retry-After)
	embOversize atomic.Bool  // when set, the local server answers with an over-cap body
	cloudModel  string       // the model id the cloud server last saw
	mu          sync.Mutex
	lastBody    string
	lastPath    string
	lastAuth    string
}

func newRetrievalFixture(t *testing.T) *retrievalFixture {
	t.Helper()
	f := &retrievalFixture{}

	// The local llama.cpp-style server: serves both retrieval endpoints on the
	// OpenAI wire, plus what engine probes read.
	f.embSrv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		f.mu.Lock()
		f.lastPath = r.URL.Path
		f.lastAuth = r.Header.Get("Authorization")
		b, _ := io.ReadAll(r.Body)
		f.lastBody = string(b)
		f.mu.Unlock()
		switch r.URL.Path {
		case "/v1/models":
			w.Write([]byte(`{"data":[{"id":"qwen3-embedding-0.6b"}]}`))
		case "/props":
			w.Write([]byte(`{"total_slots":2,"modalities":{"vision":false},"default_generation_settings":{"n_ctx":8192}}`))
		case "/v1/embeddings", "/v1/rerank":
			if f.embOversize.Load() {
				w.Header().Set("Content-Type", "application/json")
				w.Write([]byte(strings.Repeat("0", maxResponseBodyBytes+1)))
				return
			}
			if s := int(f.embStatus.Load()); s != 0 {
				if s >= 300 && s < 400 {
					w.Header().Set("Location", "http://127.0.0.1:1/redirected")
				}
				w.WriteHeader(s)
				fmt.Fprintf(w, `{"error":{"message":"injected %d"}}`, s)
				return
			}
			f.embHits.Add(1)
			var req struct {
				Model string `json:"model"`
			}
			_ = json.Unmarshal([]byte(f.lastBody), &req)
			w.Header().Set("Content-Type", "application/json")
			if r.URL.Path == "/v1/embeddings" {
				fmt.Fprintf(w, `{"object":"list","data":[{"object":"embedding","index":0,"embedding":[0.1,0.2,0.3],"model":%q}],"model":%q,"usage":{"prompt_tokens":8,"total_tokens":8}}`, req.Model, req.Model)
				return
			}
			fmt.Fprintf(w, `{"model":%q,"results":[{"index":0,"relevance_score":0.94},{"index":1,"relevance_score":0.02}]}`, req.Model)
		default:
			http.NotFound(w, r)
		}
	}))
	t.Cleanup(f.embSrv.Close)

	f.cloudSrv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		f.mu.Lock()
		f.lastPath = r.URL.Path
		f.cloudModel = ""
		b, _ := io.ReadAll(r.Body)
		f.lastBody = string(b)
		f.mu.Unlock()
		switch r.URL.Path {
		case "/v1/models":
			w.Write([]byte(`{"data":[{"id":"qwen3-embedding-0.6b"}]}`))
		case "/v1/embeddings", "/v1/rerank":
			if s := int(f.cloudStatus.Load()); s != 0 {
				w.Header().Set("Retry-After", "7")
				if s >= 300 && s < 400 {
					w.Header().Set("Location", "http://127.0.0.1:1/redirected")
				}
				w.WriteHeader(s)
				fmt.Fprintf(w, `{"error":{"message":"cloud injected %d"}}`, s)
				return
			}
			var req struct {
				Model string `json:"model"`
			}
			_ = json.Unmarshal(b, &req)
			f.cloudModel = req.Model
			f.cloudHits.Add(1)
			w.Header().Set("Content-Type", "application/json")
			fmt.Fprintf(w, `{"object":"list","data":[{"object":"embedding","index":0,"embedding":[0.9,0.8],"model":%q}],"model":%q,"usage":{"prompt_tokens":8,"total_tokens":8}}`, req.Model, req.Model)
		default:
			http.NotFound(w, r)
		}
	}))
	t.Cleanup(f.cloudSrv.Close)

	rawYAML := `
version: 2
providers:
  "emb[iapetus]":
    local: true
    discover: true
    endpoint:
      engine: llamacpp
      dialects: [openai]
      base_url: ` + f.embSrv.URL + `
    keys: ["emb-key"]
    aliases:
      # The downstream identity is the alias; requests name emb[iapetus]/qwen3-emb
      # and the upstream sees the real served id.
      - match: "qwen3-embedding*"
        as: "qwen3-emb"
  embcloud:
    endpoint:
      dialects: [openai]
      base_url: ` + f.cloudSrv.URL + `
    keys: ["cloud-key"]
    passthrough:
      - "qwen3-embedding-0.6b"
virtual_keys:
  mike:
    name: Mike
    key: vk-mike
    debug_logging: true
  local-only:
    name: LocalOnly
    key: vk-local-only
    force_local_only: true
routing:
  rules:
    # A complex VM reached through a rule: the client never names it, so a
    # refusal must not either (see TestRetrievalRuleReachedComplexRefusal).
    - name: route-hidden-coder
      scope: all
      when: 'model == "hidden-coder"'
      target: virtual/coder
  catch_all: virtual/emb
virtual_providers:
  virtual:
    models:
      emb:
        type: simple
        route:
          target: "emb[iapetus]/qwen3-emb"
          fallbacks:
            - target: embcloud/qwen3-embedding-0.6b
              weight: 100
      coder:
        type: complex
        classifier:
          target: embcloud/qwen3-embedding-0.6b
        catch_all:
          target: embcloud/qwen3-embedding-0.6b
        classes:
          - name: fast
            signals: ["Quick Q&A"]
            examples: ["Hello"]
            route:
              target: embcloud/qwen3-embedding-0.6b
          - name: heavy
            signals: ["Deep design"]
            examples: ["Design a kernel"]
            route:
              target: embcloud/qwen3-embedding-0.6b
`
	cfg, err := config.Load([]byte(rawYAML), config.LoadOptions{})
	if err != nil {
		t.Fatalf("load config: %v", err)
	}
	cat, err := catalog.New(cfg, nil)
	if err != nil {
		t.Fatalf("new catalog: %v", err)
	}
	cat.RefreshAll(t.Context())
	rt, err := router.New(cfg, cat, nil)
	if err != nil {
		t.Fatalf("new router: %v", err)
	}
	f.tel = telemetry.New(cfg.Telemetry, nil)
	srv := New(rt, cat, f.tel)
	f.dataSrv = httptest.NewServer(srv.DataHandler())
	t.Cleanup(f.dataSrv.Close)
	return f
}

func (f *retrievalFixture) post(t *testing.T, path, key, body string) *http.Response {
	t.Helper()
	req, err := http.NewRequest(http.MethodPost, f.dataSrv.URL+path, strings.NewReader(body))
	if err != nil {
		t.Fatalf("build request: %v", err)
	}
	if key != "" {
		req.Header.Set("Authorization", "Bearer "+key)
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("do request: %v", err)
	}
	return resp
}

const embBody = `{"model":"MODEL","input":["The quick brown fox","Hello world"],"encoding_format":"float"}`
const rerankBody = `{"model":"MODEL","query":"Which planet has rings?","documents":["Saturn has rings.","Mars has moons."]}`

func withModel(body, model string) string {
	return strings.Replace(body, "MODEL", model, 1)
}

// Passthrough: the model field is rewritten to the target's upstream model (here
// through an alias), everything else is forwarded byte-for-byte, and the answer is
// relayed with marv's headers and the upstream's usage on the decision record.
func TestRetrievalPassthroughEmbeddingsAndRerank(t *testing.T) {
	f := newRetrievalFixture(t)

	for _, tc := range []struct{ path, body string }{
		{"/v1/embeddings", withModel(embBody, "emb[iapetus]/qwen3-emb")},
		{"/v1/rerank", withModel(rerankBody, "emb[iapetus]/qwen3-emb")},
	} {
		resp := f.post(t, tc.path, "vk-mike", tc.body)
		if resp.StatusCode != http.StatusOK {
			b, _ := io.ReadAll(resp.Body)
			t.Fatalf("%s: status %d body %s", tc.path, resp.StatusCode, b)
		}
		respBody, _ := io.ReadAll(resp.Body)
		resp.Body.Close()
		var want string
		// The reranker fake answers with scores; the embeddings fake with vectors.
		if tc.path == "/v1/rerank" {
			want = `"relevance_score"`
		} else {
			want = `"embedding"`
		}
		if !strings.Contains(string(respBody), want) {
			t.Errorf("%s: response missing %s: %s", tc.path, want, respBody)
		}
		if got := resp.Header.Get("X-Marv-Model"); got != "emb[iapetus]/qwen3-emb" {
			t.Errorf("%s: X-Marv-Model = %q", tc.path, got)
		}
		if resp.Header.Get("X-Marv-Request-ID") == "" {
			t.Errorf("%s: missing X-Marv-Request-ID", tc.path)
		}

		f.mu.Lock()
		gotPath, gotBody, gotAuth := f.lastPath, f.lastBody, f.lastAuth
		f.mu.Unlock()
		if gotPath != tc.path {
			t.Errorf("%s: upstream received POST %s", tc.path, gotPath)
		}
		if gotAuth != "Bearer emb-key" {
			t.Errorf("%s: upstream key not injected as bearer, got %q", tc.path, gotAuth)
		}
		// The model was rewritten to the real served id behind the alias; the rest of
		// the body is untouched.
		if !strings.Contains(gotBody, `"qwen3-embedding-0.6b"`) {
			t.Errorf("%s: upstream model not rewritten to the alias: %s", tc.path, gotBody)
		}
		if tc.path == "/v1/embeddings" && !strings.Contains(gotBody, `"The quick brown fox"`) {
			t.Errorf("%s: input not forwarded: %s", tc.path, gotBody)
		}
		if tc.path == "/v1/rerank" && !strings.Contains(gotBody, `"Saturn has rings."`) {
			t.Errorf("%s: documents not forwarded: %s", tc.path, gotBody)
		}
	}

	// The decision records carry the endpoint, the upstream and its reported usage.
	// Find the embeddings request: the rerank fake reports no usage.
	var rec telemetry.DecisionRecord
	for _, r := range f.tel.RingBuffer().Recent(10) {
		if r.Endpoint == "/v1/embeddings" {
			rec = r
			break
		}
	}
	if rec.RequestID == "" {
		t.Fatalf("no /v1/embeddings decision record found")
	}
	if rec.UpstreamProvider != "emb[iapetus]" || rec.UpstreamModel != "qwen3-embedding-0.6b" {
		t.Errorf("decision upstream = %q/%q", rec.UpstreamProvider, rec.UpstreamModel)
	}
	// The embeddings answer reports prompt_tokens only: 8 in, no completion.
	if rec.Usage == nil || rec.Usage.InputTokens != 8 || rec.Usage.OutputTokens != 0 {
		t.Errorf("decision usage = %+v, want 8 input tokens from the upstream response", rec.Usage)
	}
	if rec.Translated {
		t.Errorf("retrieval requests must never be marked translated")
	}
}

// Simple virtual models route; complex ones are refused with a clear error because
// the endpoint carries no prompt for the classifier.
func TestRetrievalVirtualModels(t *testing.T) {
	f := newRetrievalFixture(t)

	resp := f.post(t, "/v1/embeddings", "vk-mike", withModel(embBody, "virtual/emb"))
	if resp.StatusCode != http.StatusOK {
		b, _ := io.ReadAll(resp.Body)
		t.Fatalf("simple virtual model: status %d body %s", resp.StatusCode, b)
	}
	resp.Body.Close()
	if f.embHits.Load() == 0 {
		t.Errorf("simple virtual model never reached the local target")
	}

	for _, path := range []string{"/v1/embeddings", "/v1/rerank"} {
		resp := f.post(t, path, "vk-mike", withModel(strings.Replace(embBody, `"The quick brown fox","Hello world"`, `"hello"`, 1), "virtual/coder"))
		if resp.StatusCode != http.StatusBadRequest {
			b, _ := io.ReadAll(resp.Body)
			t.Fatalf("%s complex virtual model: status %d body %s", path, resp.StatusCode, b)
		}
		var errResp struct {
			Error struct {
				Message string `json:"message"`
			} `json:"error"`
		}
		_ = json.NewDecoder(resp.Body).Decode(&errResp)
		resp.Body.Close()
		msg := errResp.Error.Message
		if !strings.Contains(msg, "complex") || !strings.Contains(msg, "virtual/coder") {
			t.Errorf("%s: refusal message does not name the problem: %q", path, msg)
		}
	}
	if f.cloudHits.Load() != 0 {
		t.Errorf("a refused complex model must not reach any upstream (cloud hits: %d)", f.cloudHits.Load())
	}
}

// :local-only holds on both endpoints: a force_local_only key never reaches the
// cloud provider, and a local-only request whose only target is remote is refused.
func TestRetrievalLocalOnly(t *testing.T) {
	f := newRetrievalFixture(t)

	// force_local_only key, cloud fallback target: only the local target may be tried.
	resp := f.post(t, "/v1/embeddings", "vk-local-only", withModel(embBody, "virtual/emb"))
	if resp.StatusCode != http.StatusOK {
		b, _ := io.ReadAll(resp.Body)
		t.Fatalf("local-only virtual model: status %d body %s", resp.StatusCode, b)
	}
	resp.Body.Close()
	if f.cloudHits.Load() != 0 {
		t.Errorf("local-only request reached the cloud provider (%d hits)", f.cloudHits.Load())
	}

	// :local-only modifier on a remote-only target: refused, nothing dialed.
	hitsBefore := f.cloudHits.Load()
	resp = f.post(t, "/v1/rerank", "vk-mike", withModel(rerankBody, "embcloud/qwen3-embedding-0.6b:local-only"))
	if resp.StatusCode < 400 {
		b, _ := io.ReadAll(resp.Body)
		t.Fatalf("remote-only :local-only request should be refused, got %d: %s", resp.StatusCode, b)
	}
	resp.Body.Close()
	if f.cloudHits.Load() != hitsBefore {
		t.Errorf(":local-only request dialed the remote provider anyway")
	}
}

// A retryable failure on the first candidate falls back to the next, and the
// fallback's answer is relayed.
func TestRetrievalFallback(t *testing.T) {
	f := newRetrievalFixture(t)
	f.embStatus.Store(http.StatusServiceUnavailable)

	resp := f.post(t, "/v1/embeddings", "vk-mike", withModel(embBody, "virtual/emb"))
	if resp.StatusCode != http.StatusOK {
		b, _ := io.ReadAll(resp.Body)
		t.Fatalf("fallback: status %d body %s", resp.StatusCode, b)
	}
	resp.Body.Close()
	if f.cloudHits.Load() == 0 {
		t.Errorf("fallback never reached the cloud provider")
	}
	f.mu.Lock()
	cloudModel := f.cloudModel
	f.mu.Unlock()
	if cloudModel != "qwen3-embedding-0.6b" {
		t.Errorf("cloud upstream model = %q", cloudModel)
	}
	if got := resp.Header.Get("X-Marv-Model"); !strings.HasPrefix(got, "embcloud/") {
		t.Errorf("X-Marv-Model = %q, want the fallback candidate", got)
	}

	rec := f.tel.RingBuffer().Recent(1)[0]
	if rec.Attempts != 2 {
		t.Errorf("decision attempts = %d, want 2 (failed local + cloud)", rec.Attempts)
	}
}

// Request-level failures: auth, a missing or duplicate model, malformed JSON.
func TestRetrievalBadRequests(t *testing.T) {
	f := newRetrievalFixture(t)

	resp := f.post(t, "/v1/embeddings", "wrong-key", withModel(embBody, "virtual/emb"))
	if resp.StatusCode != http.StatusUnauthorized {
		t.Errorf("bad virtual key: status %d, want 401", resp.StatusCode)
	}
	resp.Body.Close()

	for _, body := range []string{
		`{"input":["hi"]}`,
		`{"model":"virtual/emb","model":"virtual/emb","input":["hi"]}`,
		`{"model":"virtual/emb", not json}`,
		`{"model":42,"input":["hi"]}`,
	} {
		resp := f.post(t, "/v1/embeddings", "vk-mike", body)
		if resp.StatusCode != http.StatusBadRequest {
			t.Errorf("body %q: status %d, want 400", body, resp.StatusCode)
		}
		resp.Body.Close()
	}
	if f.embHits.Load() != 0 || f.cloudHits.Load() != 0 {
		t.Errorf("rejected requests must not reach any upstream")
	}
}

// Upstream credential failures are marv's problem, not the caller's: 502 with a
// generic message, never a replayed 401.
func TestRetrievalUpstreamAuthMapsTo502(t *testing.T) {
	f := newRetrievalFixture(t)
	f.embStatus.Store(http.StatusUnauthorized)

	resp := f.post(t, "/v1/embeddings", "vk-mike", withModel(embBody, "emb[iapetus]/qwen3-emb"))
	if resp.StatusCode != http.StatusBadGateway {
		b, _ := io.ReadAll(resp.Body)
		t.Fatalf("upstream 401: status %d body %s, want 502", resp.StatusCode, b)
	}
	b, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if strings.Contains(string(b), "emb[iapetus]") || !strings.Contains(string(b), "upstream authentication or billing error") {
		t.Errorf("502 body leaks upstream detail: %s", b)
	}
}

// An unknown model on a retrieval endpoint is a 404, never the top-level
// catch_all: the dialect check cannot tell "speaks OpenAI" from "serves
// /v1/embeddings", and this fixture's catch_all (virtual/emb, or any chat
// catch_all) must not silently answer the request.
func TestRetrievalUnknownModelIsNotFound(t *testing.T) {
	f := newRetrievalFixture(t)
	for _, path := range []string{"/v1/embeddings", "/v1/rerank"} {
		resp := f.post(t, path, "vk-mike", withModel(embBody, "nope/not-exposed"))
		if resp.StatusCode != http.StatusNotFound {
			b, _ := io.ReadAll(resp.Body)
			t.Fatalf("%s unknown model: status %d body %s, want 404", path, resp.StatusCode, b)
		}
		resp.Body.Close()
	}
	if f.embHits.Load() != 0 || f.cloudHits.Load() != 0 {
		t.Errorf("unknown model reached an upstream (emb=%d cloud=%d)", f.embHits.Load(), f.cloudHits.Load())
	}
}

// Non-retryable upstream answers relay verbatim; a missing route (404/501) is
// diagnostic rather than a failure: it falls back like any pre-commit failure
// and is relayed only when no candidate serves the path.
func TestRetrievalNonRetryableStatuses(t *testing.T) {
	f := newRetrievalFixture(t)

	// A 400 is the caller's problem: relayed verbatim, no fallback, no hits.
	f.embStatus.Store(http.StatusBadRequest)
	resp := f.post(t, "/v1/embeddings", "vk-mike", withModel(embBody, "emb[iapetus]/qwen3-emb"))
	if resp.StatusCode != http.StatusBadRequest {
		t.Errorf("upstream 400: status %d, want verbatim 400", resp.StatusCode)
	}
	b, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if !strings.Contains(string(b), "injected 400") {
		t.Errorf("400 body not relayed: %s", b)
	}
	if f.embHits.Load() != 0 || f.cloudHits.Load() != 0 {
		t.Errorf("a relayed client error must not fall back (emb=%d cloud=%d)", f.embHits.Load(), f.cloudHits.Load())
	}

	// A 501 (llama.cpp without --embeddings) with a fallback configured: the
	// candidate is skipped and the next one serves the request.
	f.embStatus.Store(http.StatusNotImplemented)
	resp = f.post(t, "/v1/embeddings", "vk-mike", withModel(embBody, "virtual/emb"))
	if resp.StatusCode != http.StatusOK {
		b, _ := io.ReadAll(resp.Body)
		t.Fatalf("501 with fallback: status %d body %s, want the fallback's 200", resp.StatusCode, b)
	}
	resp.Body.Close()
	if f.cloudHits.Load() != 1 {
		t.Errorf("501 fallback: cloud hits = %d, want 1", f.cloudHits.Load())
	}

	// A 501 with no other candidate: relayed verbatim, so the operator sees the
	// real diagnosis instead of a generic upstream failure.
	f.embStatus.Store(http.StatusNotImplemented)
	resp = f.post(t, "/v1/embeddings", "vk-mike", withModel(embBody, "emb[iapetus]/qwen3-emb"))
	if resp.StatusCode != http.StatusNotImplemented {
		t.Errorf("501 without fallback: status %d, want verbatim 501", resp.StatusCode)
	}
	resp.Body.Close()
}

// A 3xx from an upstream is not a valid answer for a retrieval endpoint, and
// marv relays 3xx with Location stripped by the response-header allow-list,
// so it is unfollowable: like a missing route it folds into path-not-served —
// neutral fallback; the 3xx is relayed only when no candidate serves the path,
// and Location is always absent.
func TestRetrievalRedirectIsRouteNotServed(t *testing.T) {
	f := newRetrievalFixture(t)

	// A 302 on the first candidate: the candidate is skipped and the next one
	// serves the request; the client gets the answer, not the redirect.
	f.embStatus.Store(http.StatusFound)
	resp := f.post(t, "/v1/embeddings", "vk-mike", withModel(embBody, "virtual/emb"))
	if resp.StatusCode != http.StatusOK {
		b, _ := io.ReadAll(resp.Body)
		t.Fatalf("302 with fallback: status %d body %s, want the fallback's 200", resp.StatusCode, b)
	}
	if loc := resp.Header.Get("Location"); loc != "" {
		t.Errorf("302 leaked Location %q to the client", loc)
	}
	resp.Body.Close()
	if f.cloudHits.Load() != 1 {
		t.Errorf("302 fallback: cloud hits = %d, want 1", f.cloudHits.Load())
	}

	// Every candidate redirecting: the last 3xx is relayed per the missing-route
	// semantics, and Location must be absent — the relayed redirect is unfollowable
	// either way, so relaying it must not smuggle the target past the allow-list.
	f.cloudStatus.Store(http.StatusFound)
	resp = f.post(t, "/v1/embeddings", "vk-mike", withModel(embBody, "virtual/emb"))
	if resp.StatusCode != http.StatusFound {
		b, _ := io.ReadAll(resp.Body)
		t.Fatalf("all-3xx: status %d body %s, want the relayed 302", resp.StatusCode, b)
	}
	if loc := resp.Header.Get("Location"); loc != "" {
		t.Errorf("relayed 302 must strip Location, got %q", loc)
	}
	b, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if !strings.Contains(string(b), "cloud injected 302") {
		t.Errorf("expected the last (cloud) 302 relayed, got %s", b)
	}
}

// Every candidate retryable: the last upstream answer is relayed, Retry-After
// included, rather than a generic failure.
func TestRetrievalAllRetryableRelaysLast(t *testing.T) {
	f := newRetrievalFixture(t)
	f.embStatus.Store(http.StatusServiceUnavailable)
	f.cloudStatus.Store(http.StatusServiceUnavailable)

	resp := f.post(t, "/v1/embeddings", "vk-mike", withModel(embBody, "virtual/emb"))
	if resp.StatusCode != http.StatusServiceUnavailable {
		t.Errorf("all-retryable: status %d, want the relayed 503", resp.StatusCode)
	}
	b, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if !strings.Contains(string(b), "cloud injected 503") {
		t.Errorf("expected the last (cloud) answer relayed, got %s", b)
	}
	if got := resp.Header.Get("Retry-After"); got != "7" {
		t.Errorf("Retry-After = %q, want the upstream's 7", got)
	}
}

// marv's response cap is a policy limit, not an upstream failure: 502 naming
// the limit, and the candidate is not penalised — the next request still
// reaches it.
func TestRetrievalOversizedResponseIsPolicy(t *testing.T) {
	f := newRetrievalFixture(t)
	f.embOversize.Store(true)

	resp := f.post(t, "/v1/embeddings", "vk-mike", withModel(embBody, "emb[iapetus]/qwen3-emb"))
	if resp.StatusCode != http.StatusBadGateway {
		t.Errorf("oversized response: status %d, want 502", resp.StatusCode)
	}
	b, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	msg := string(b)
	if !strings.Contains(msg, "marv's") || !strings.Contains(msg, "33554432") {
		t.Errorf("502 must name marv's limit: %s", msg)
	}

	// No breaker or key penalty: the same candidate serves the next request.
	f.embOversize.Store(false)
	resp = f.post(t, "/v1/embeddings", "vk-mike", withModel(embBody, "emb[iapetus]/qwen3-emb"))
	if resp.StatusCode != http.StatusOK {
		b, _ := io.ReadAll(resp.Body)
		t.Fatalf("after oversized response: status %d body %s, want 200", resp.StatusCode, b)
	}
	resp.Body.Close()
}

// A complex virtual model reached through a routing rule is refused without
// naming it: the client never named the model, and no client-side choice can
// avoid it — the operator has to fix the config.
func TestRetrievalRuleReachedComplexRefusalIsGeneric(t *testing.T) {
	f := newRetrievalFixture(t)
	resp := f.post(t, "/v1/embeddings", "vk-mike", withModel(embBody, "hidden-coder"))
	if resp.StatusCode != http.StatusBadRequest {
		b, _ := io.ReadAll(resp.Body)
		t.Fatalf("rule-reached complex model: status %d body %s, want 400", resp.StatusCode, b)
	}
	var errResp struct {
		Error struct {
			Message string `json:"message"`
		} `json:"error"`
	}
	_ = json.NewDecoder(resp.Body).Decode(&errResp)
	resp.Body.Close()
	msg := errResp.Error.Message
	if !strings.Contains(msg, "routed to") {
		t.Errorf("expected the generic routed-to phrasing, got %q", msg)
	}
	if strings.Contains(msg, "coder") || strings.Contains(msg, "virtual/") {
		t.Errorf("refusal must not name a model the client did not: %q", msg)
	}
}
