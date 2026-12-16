package proxy

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	"github.com/mwpastore/marv/internal/catalog"
	"github.com/mwpastore/marv/internal/config"
	"github.com/mwpastore/marv/internal/router"
	"github.com/mwpastore/marv/internal/telemetry"
)

type responsesCapsHarness struct {
	url                         string
	declared, good, tools, bare *responsesMock
	// claims is declared responses_api: true but does not serve the route.
	claims *responsesMock
}

func newResponsesCapsHarness(t *testing.T) *responsesCapsHarness {
	t.Helper()
	h := &responsesCapsHarness{
		declared: newResponsesMock(t, "declared", false),
		good:     newResponsesMock(t, "good", true),
		tools:    newResponsesMock(t, "tools", true),
		bare:     newResponsesMock(t, "bare", true),
		claims:   newResponsesMock(t, "claims", false),
	}
	rawYAML := `
version: 2
server:
  allow_anonymous: true
providers:
  declared:
    endpoint:
      base_url: ` + h.declared.srv.URL + `
    keys: ["k"]
    passthrough: ["m"]
    default_capabilities:
      responses_api: false
  good:
    endpoint:
      base_url: ` + h.good.srv.URL + `
    keys: ["k"]
    passthrough: ["m"]
  tools:
    endpoint:
      base_url: ` + h.tools.srv.URL + `
    keys: ["k"]
    passthrough: ["m"]
    models:
      m:
        capabilities:
          responses_api: true
          hosted_tools: [web_search]
  bare:
    endpoint:
      base_url: ` + h.bare.srv.URL + `
    keys: ["k"]
    passthrough: ["m"]
    default_capabilities:
      hosted_tools: []
  claims:
    endpoint:
      base_url: ` + h.claims.srv.URL + `
    keys: ["k"]
    passthrough: ["m"]
    default_capabilities:
      responses_api: true
virtual_providers:
  virtual:
    models:
      declared-only:
        type: simple
        route:
          target: declared/m
      bare-only:
        type: simple
        route:
          target: bare/m
      declared-first:
        type: simple
        route:
          target: declared/m
          fallbacks:
            - target: good/m
              weight: 100
      bare-first:
        type: simple
        route:
          target: bare/m
          fallbacks:
            - target: tools/m
              weight: 100
`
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
	srv := httptest.NewServer(New(rt, cat, telemetry.New(cfg.Telemetry, nil)).DataHandler())
	t.Cleanup(srv.Close)
	h.url = srv.URL
	return h
}

func (h *responsesCapsHarness) post(t *testing.T, path, body string) (int, http.Header, string) {
	t.Helper()
	resp, err := http.Post(h.url+path, "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatalf("post: %v", err)
	}
	defer resp.Body.Close()
	b, _ := io.ReadAll(resp.Body)
	return resp.StatusCode, resp.Header, string(b)
}

// A provider declared responses_api: false is pruned before dispatch (it is never asked)
// for every /v1/responses request, a plain function-tool one included: /v1/responses is
// relayed only, never translated to Chat Completions. Its other endpoints are unaffected.
func TestResponsesAPICapabilityPrunesBeforeDispatch(t *testing.T) {
	h := newResponsesCapsHarness(t)
	// The pruned upstream could answer Chat Completions: if marv translated, it would succeed.
	h.declared.serveChat.Store(true)
	for _, rest := range []string{
		`,"input":"hi"}`,
		`,"input":[{"role":"user","content":"Weather in Oslo?"}],"tools":[{"type":"function","name":"get_weather","parameters":{"type":"object"}}]}`,
		`,"input":"hi","tools":[{"type":"web_search"}]}`,
	} {
		// A virtual model goes to its native target, and the request reaches it untouched
		// apart from the model.
		req := `{"model":"virtual/declared-first"` + rest
		status, hdr, body := h.post(t, responsesPath, req)
		if status != http.StatusOK || hdr.Get("X-Marv-Model") != "good/m" || !strings.Contains(body, "from-good") {
			t.Fatalf("%s: expected good/m to serve, got status=%d model=%q body=%s", rest, status, hdr.Get("X-Marv-Model"), body)
		}
		if got, want := h.good.lastBody(), `{"model":"m"`+rest; got != want {
			t.Fatalf("the native target must get the request unchanged apart from the model:\n got %s\nwant %s", got, want)
		}
		if paths := h.good.pathsSeen(); paths[len(paths)-1] != responsesPath {
			t.Fatalf("the native target must be asked at %s, got %v", responsesPath, paths)
		}

		// Named directly there is nowhere else to go: the client is told why, and the
		// upstream is still not asked.
		status, _, body = h.post(t, responsesPath, `{"model":"declared/m"`+rest)
		if status != http.StatusBadRequest || !strings.Contains(body, "Responses API") || !strings.Contains(body, "set in marv's config") ||
			!strings.Contains(body, "relayed only to upstreams that serve it and are not translated") ||
			!strings.Contains(body, "use /v1/chat/completions or /v1/messages for this model") {
			t.Fatalf("%s: expected a 400 saying /v1/responses is relay-only, got %d: %s", rest, status, body)
		}
	}
	if n := h.declared.hits.Load(); n != 0 {
		t.Fatalf("a provider declared responses_api: false must not be sent a /v1/responses request in any form, got %d: %v", n, h.declared.pathsSeen())
	}

	// The same model still takes Chat Completions requests.
	if status, _, _ := h.post(t, "/v1/chat/completions", `{"model":"declared/m","messages":[{"role":"user","content":"hi"}]}`); status != http.StatusOK {
		t.Fatalf("responses_api: false must not affect /v1/chat/completions, got %d", status)
	}
	if n := h.declared.hits.Load(); n != 1 {
		t.Fatalf("responses_api: false must not affect /v1/chat/completions (hits=%d)", n)
	}
}

// A virtual model none of whose targets can ever serve the request answers 400, not a 503
// that clients retry.
func TestResponsesUnservableVirtualModelIsClientError(t *testing.T) {
	h := newResponsesCapsHarness(t)
	status, _, body := h.post(t, responsesPath, `{"model":"virtual/declared-only","input":"hi"}`)
	if status != http.StatusBadRequest || !strings.Contains(body, "virtual/declared-only") || !strings.Contains(body, responsesRelayOnly) {
		t.Fatalf("no target serves the API: expected a 400 with the relay-only reason, got %d: %s", status, body)
	}
	status, _, body = h.post(t, responsesPath, `{"model":"virtual/bare-only","input":"hi","tools":[{"type":"web_search"}]}`)
	if status != http.StatusBadRequest || !strings.Contains(body, "hosted tools") {
		t.Fatalf("no target supports the hosted tool: expected a 400 saying so, got %d: %s", status, body)
	}
	if n := h.declared.hits.Load() + h.bare.hits.Load(); n != 0 {
		t.Fatalf("an unservable request reached an upstream (%d hits)", n)
	}
}

// A declared hosted_tools set prunes on the built-in tool types a request uses.
func TestHostedToolsCapabilityPrunes(t *testing.T) {
	h := newResponsesCapsHarness(t)
	req := func(model string, toolTypes ...string) string {
		tools := []map[string]string{}
		for _, typ := range toolTypes {
			tools = append(tools, map[string]string{"type": typ, "name": "f"})
		}
		b, _ := json.Marshal(map[string]any{"model": model, "input": "hi", "tools": tools})
		return string(b)
	}

	// Declared web_search covers its preview spelling; function tools need no declaration.
	if status, _, body := h.post(t, responsesPath, req("tools/m", "web_search_preview", "function")); status != http.StatusOK {
		t.Fatalf("declared hosted tool must be served, got %d: %s", status, body)
	}
	before := h.tools.hits.Load()
	status, _, body := h.post(t, responsesPath, req("tools/m", "web_search", "code_interpreter"))
	if status != http.StatusBadRequest || !strings.Contains(body, `hosted tool \"code_interpreter\"`) {
		t.Fatalf("expected a 400 naming the unsupported hosted tool, got %d: %s", status, body)
	}
	if h.tools.hits.Load() != before {
		t.Fatalf("upstream was asked for a hosted tool it does not support")
	}

	// An empty set supports no hosted tool: the request moves on to a model that does.
	status, hdr, body := h.post(t, responsesPath, req("virtual/bare-first", "web_search"))
	if status != http.StatusOK || hdr.Get("X-Marv-Model") != "tools/m" {
		t.Fatalf("expected tools/m to serve, got status=%d model=%q body=%s", status, hdr.Get("X-Marv-Model"), body)
	}
	if n := h.bare.hits.Load(); n != 0 {
		t.Fatalf("a model with hosted_tools: [] must not be sent a hosted-tool request (%d hits)", n)
	}
	// Without hosted tools it serves as usual.
	if status, hdr, _ := h.post(t, responsesPath, req("virtual/bare-first", "function")); status != http.StatusOK || hdr.Get("X-Marv-Model") != "bare/m" {
		t.Fatalf("expected bare/m to serve a function-tool request, got status=%d model=%q", status, hdr.Get("X-Marv-Model"))
	}
	// Unknown (good/m declares nothing) fails open.
	if status, _, body := h.post(t, responsesPath, req("good/m", "web_search")); status != http.StatusOK {
		t.Fatalf("undeclared hosted_tools must fail open, got %d: %s", status, body)
	}
}

// Declared request forms reach cross-dialect translation from the catalog: an upstream
// model ID the name rules cannot read (a deployment name) gets the declared forms.
func TestDeclaredRequestFormsDriveTranslation(t *testing.T) {
	var mu sync.Mutex
	var lastBody string
	upstream := func(reply string) *httptest.Server {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path == "/v1/models" {
				_, _ = w.Write([]byte(`{"data":[{"id":"prod-7"}]}`))
				return
			}
			b, _ := io.ReadAll(r.Body)
			mu.Lock()
			lastBody = string(b)
			mu.Unlock()
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(reply))
		}))
		t.Cleanup(srv.Close)
		return srv
	}
	anth := upstream(`{"id":"msg_1","type":"message","role":"assistant","model":"prod-7","content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn","usage":{"input_tokens":5,"output_tokens":1}}`)
	oai := upstream(`{"id":"c1","object":"chat.completion","model":"prod-7","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":5,"completion_tokens":1,"total_tokens":6}}`)

	rawYAML := `
version: 2
server:
  allow_anonymous: true
providers:
  anth:
    endpoint:
      dialects: [anthropic]
      base_url: ` + anth.URL + `
    keys: ["k"]
    passthrough: ["prod-7"]
    default_capabilities:
      sampling_params: false
    models:
      prod-7:
        capabilities:
          thinking_form: adaptive
  oai:
    endpoint:
      base_url: ` + oai.URL + `
    keys: ["k"]
    passthrough: ["prod-7"]
    models:
      prod-7:
        capabilities:
          output_limit_field: max_completion_tokens
`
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
	srv := httptest.NewServer(New(rt, cat, telemetry.New(cfg.Telemetry, nil)).DataHandler())
	defer srv.Close()

	sentBody := func() string {
		mu.Lock()
		defer mu.Unlock()
		return lastBody
	}
	post := func(path, body string) map[string]any {
		t.Helper()
		resp, err := http.Post(srv.URL+path, "application/json", strings.NewReader(body))
		if err != nil {
			t.Fatalf("post: %v", err)
		}
		b, _ := io.ReadAll(resp.Body)
		resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("%s: expected 200, got %d: %s", path, resp.StatusCode, b)
		}
		var sent map[string]any
		if err := json.Unmarshal([]byte(sentBody()), &sent); err != nil {
			t.Fatalf("upstream body: %v (%s)", err, sentBody())
		}
		return sent
	}

	sent := post("/v1/chat/completions", `{"model":"anth/prod-7","reasoning_effort":"high","temperature":0.2,"messages":[{"role":"user","content":"hi"}]}`)
	if th, _ := sent["thinking"].(map[string]any); th == nil || th["type"] != "adaptive" {
		t.Fatalf("declared thinking_form: adaptive not applied: %s", sentBody())
	}
	sent = post("/v1/chat/completions", `{"model":"anth/prod-7","temperature":0.2,"top_p":0.9,"messages":[{"role":"user","content":"hi"}]}`)
	if _, ok := sent["temperature"]; ok {
		t.Fatalf("provider default sampling_params: false not applied: %s", sentBody())
	}
	if _, ok := sent["top_p"]; ok {
		t.Fatalf("provider default sampling_params: false not applied: %s", sentBody())
	}

	sent = post("/v1/messages", `{"model":"oai/prod-7","max_tokens":64,"messages":[{"role":"user","content":"hi"}]}`)
	if _, ok := sent["max_tokens"]; ok {
		t.Fatalf("declared output_limit_field not applied: %s", sentBody())
	}
	if got, _ := sent["max_completion_tokens"].(float64); got != 64 {
		t.Fatalf("declared output_limit_field not applied: %s", sentBody())
	}
}

// A declared responses_api value is published to clients in both the listing and the
// single-model path.
func TestDeclaredResponsesAPIVisibleInClientListings(t *testing.T) {
	h := newResponsesCapsHarness(t)
	for _, path := range []string{"/v1/models", "/v1/models/tools/m"} {
		resp, err := http.Get(h.url + path)
		if err != nil {
			t.Fatalf("get %s: %v", path, err)
		}
		b, _ := io.ReadAll(resp.Body)
		resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("%s: status=%d body=%s", path, resp.StatusCode, b)
		}
		var doc map[string]any
		if err := json.Unmarshal(b, &doc); err != nil {
			t.Fatalf("decode %s: %v", path, err)
		}
		found := false
		check := func(obj map[string]any) {
			id, _ := obj["id"].(string)
			if id != "tools/m" {
				return
			}
			found = true
			caps, _ := obj["marv_capabilities"].(map[string]any)
			if caps == nil {
				t.Fatalf("%s: tools/m must publish its declared capabilities, body=%s", path, b)
			}
			if v, _ := caps["responses_api"].(bool); !v {
				t.Fatalf("%s: declared responses_api: true must be visible, got %v", path, caps["responses_api"])
			}
		}
		if data, ok := doc["data"].([]any); ok {
			for _, raw := range data {
				check(raw.(map[string]any))
			}
		} else {
			check(doc)
		}
		if !found {
			t.Fatalf("%s: tools/m not found, body=%s", path, b)
		}
	}
}

// A complex virtual model's catch_all is never capability-checked by the router, so the
// proxy refuses a /v1/responses request whose catch_all target is declared
// responses_api: false itself, with the relay-only reason and without asking it. A
// catch_all target with responses_api unset still serves.
func TestResponsesCatchAllTargetDeclaredFalseRefused(t *testing.T) {
	// Both upstreams serve the route: only marv's guard keeps decl from being asked.
	decl := newResponsesMock(t, "decl", true)
	good := newResponsesMock(t, "good", true)
	h := newCountHarness(t, `
version: 2
server:
  allow_anonymous: true
providers:
  decl:
    endpoint:
      base_url: `+decl.srv.URL+`
    keys: ["k"]
    passthrough: ["m"]
    default_capabilities:
      responses_api: false
  good:
    endpoint:
      base_url: `+good.srv.URL+`
    keys: ["k"]
    passthrough: ["m"]
virtual_providers:
  virtual:
    models:
      # Every class targets decl/m, which is pruned, so the catch_all is taken without
      # asking the classifier.
      to-decl:
        type: complex
        classifier: { target: good/m }
        catch_all: { target: decl/m }
        classes:
          - name: a
            signals: ["a"]
            examples: ["a"]
            route: { target: decl/m }
          - name: b
            signals: ["b"]
            examples: ["b"]
            route: { target: decl/m }
      to-good:
        type: complex
        classifier: { target: good/m }
        catch_all: { target: good/m }
        classes:
          - name: a
            signals: ["a"]
            examples: ["a"]
            route: { target: decl/m }
          - name: b
            signals: ["b"]
            examples: ["b"]
            route: { target: decl/m }
`, nil)

	res := h.post(t, responsesPath, "", `{"model":"virtual/to-decl","input":"hi"}`, nil)
	if res.status != http.StatusBadRequest || !strings.Contains(res.body, responsesRelayOnly) {
		t.Fatalf("expected a 400 with the relay-only reason, got %d: %s", res.status, res.body)
	}
	if n := decl.hits.Load(); n != 0 {
		t.Fatalf("a catch_all target declared responses_api: false must not be asked, got %d: %v", n, decl.pathsSeen())
	}

	res = h.post(t, responsesPath, "", `{"model":"virtual/to-good","input":"hi"}`, nil)
	if res.status != http.StatusOK || res.header.Get("X-Marv-Model") != "good/m" {
		t.Fatalf("a catch_all target with responses_api unset must serve, got %d: %s", res.status, res.body)
	}
	if n := decl.hits.Load(); n != 0 {
		t.Fatalf("decl must never be asked, got %d: %v", n, decl.pathsSeen())
	}
}
