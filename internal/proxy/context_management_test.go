package proxy

import (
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

// WI-14 (issue #151): the translated OpenAI->Anthropic path carries the client's
// context_management ask and anthropic-beta header across, relays the upstream's
// applied_edits report, and refuses by name what it cannot carry.

type cmUpstream struct {
	mu      sync.Mutex
	body    string
	beta    string
	version string
	answer  string // response body for /v1/messages
}

func (u *cmUpstream) handler(t *testing.T) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/v1/models" {
			w.Write([]byte(`{"data":[{"id":"claude-opus-5-5"}]}`))
			return
		}
		b, _ := io.ReadAll(r.Body)
		u.mu.Lock()
		u.body = string(b)
		u.beta = r.Header.Get("anthropic-beta")
		u.version = r.Header.Get("anthropic-version")
		u.mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		if u.answer != "" {
			w.Write([]byte(u.answer))
			return
		}
		w.Write([]byte(`{"id":"msg_1","type":"message","role":"assistant","model":"claude-opus-5-5","content":[{"type":"text","text":"Hello"}],"stop_reason":"end_turn","stop_sequence":null,"usage":{"input_tokens":1234,"output_tokens":5}}`))
	}
}

func newCMProxy(t *testing.T, anth *cmUpstream) (*httptest.Server, *telemetry.Collector) {
	t.Helper()
	srv := httptest.NewServer(anth.handler(t))
	t.Cleanup(srv.Close)
	rawYAML := `
version: 2
server:
  allow_anonymous: true
providers:
  anth:
    endpoint:
      dialects: [anthropic]
      base_url: ` + srv.URL + `
    local: false
    keys: ["anth-secret"]
    passthrough: ["claude-opus-5-5"]
    default_capabilities:
      context_editing: [clear_tool_uses]
virtual_providers:
  virtual:
    models:
      to_anth:
        type: simple
        route:
          target: anth/claude-opus-5-5
`
	cfg, err := config.Load([]byte(rawYAML), config.LoadOptions{})
	if err != nil {
		t.Fatalf("config load: %v", err)
	}
	cat, err := catalog.New(cfg, nil)
	if err != nil {
		t.Fatalf("catalog: %v", err)
	}
	cat.RefreshAll(t.Context())
	rt, err := router.New(cfg, cat, nil)
	if err != nil {
		t.Fatalf("router: %v", err)
	}
	tel := telemetry.New(cfg.Telemetry, nil)
	return httptest.NewServer(New(rt, cat, tel).DataHandler()), tel
}

const cmAsk = `{"edits":[
	{"type":"clear_tool_uses_20250919","trigger":{"type":"input_tokens","value":60000},"keep":{"type":"tool_uses","value":3}},
	{"type":"clear_thinking_20251015","keep":{"type":"thinking_turns","value":1}}
]}`

// A chat/completions request carrying context_management and anthropic-beta reaches the
// Anthropic upstream with the field intact (clear_thinking first) and the header forwarded.
func TestContextManagementCarriedOnTranslatedPath(t *testing.T) {
	up := &cmUpstream{answer: `{"id":"msg_1","type":"message","role":"assistant","model":"claude-opus-5-5","content":[{"type":"text","text":"Hello"}],"stop_reason":"end_turn","stop_sequence":null,"usage":{"input_tokens":1234,"output_tokens":5},"context_management":{"applied_edits":[{"type":"clear_tool_uses_20250919","cleared_tool_uses":2}]}}`}
	srv, tel := newCMProxy(t, up)
	body := `{"model":"virtual/to_anth","messages":[{"role":"user","content":"Hi"}],"context_management":` + cmAsk + `}`
	req, _ := http.NewRequest(http.MethodPost, srv.URL+"/v1/chat/completions", strings.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("anthropic-beta", "context-management-2025-06-27")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("post: %v", err)
	}
	respBody, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("expected 200, got %d: %s", resp.StatusCode, respBody)
	}

	up.mu.Lock()
	sent := up.body
	beta := up.beta
	up.mu.Unlock()
	if beta != "context-management-2025-06-27" {
		t.Errorf("anthropic-beta not forwarded on the translated path: %q", beta)
	}
	var out struct {
		ContextManagement struct {
			Edits []struct {
				Type string `json:"type"`
			} `json:"edits"`
		} `json:"context_management"`
	}
	if err := json.Unmarshal([]byte(sent), &out); err != nil {
		t.Fatalf("decode recorded upstream body: %v (%s)", err, sent)
	}
	if len(out.ContextManagement.Edits) != 2 {
		t.Fatalf("context_management not carried intact: %s", sent)
	}
	if out.ContextManagement.Edits[0].Type != "clear_thinking_20251015" {
		t.Errorf("clear_thinking must stay first after rewrite: %+v", out.ContextManagement.Edits)
	}
	if !strings.Contains(sent, `"value":60000`) {
		t.Errorf("trigger value not carried verbatim: %s", sent)
	}

	// The client asked, so the applied_edits report goes in the response body.
	var answered struct {
		ContextManagement struct {
			AppliedEdits []struct {
				Type string `json:"type"`
			} `json:"applied_edits"`
		} `json:"context_management"`
	}
	if err := json.Unmarshal(respBody, &answered); err != nil {
		t.Fatalf("decode client response: %v (%s)", err, respBody)
	}
	if len(answered.ContextManagement.AppliedEdits) != 1 {
		t.Errorf("applied_edits not relayed in body: %s", respBody)
	}
	recs := tel.RingBuffer().Recent(1)
	if len(recs) != 1 || recs[0].ContextManagement != telemetry.ContextManagementCarried {
		t.Errorf("decision record: want carried, got %+v", recs)
	}
	if len(recs) != 1 || recs[0].ContextSource != telemetry.ContextSourceNative {
		t.Errorf("decision record: want context_source=native on the carried path, got %+v", recs)
	}
}

// A client that did not ask gets no unknown top-level key in the body; the report
// travels on the X-Marv-Context-Management header and the decision record instead.
func TestContextManagementReportHeaderWhenClientDidNotAsk(t *testing.T) {
	up := &cmUpstream{answer: `{"id":"msg_1","type":"message","role":"assistant","model":"claude-opus-5-5","content":[{"type":"text","text":"Hello"}],"stop_reason":"end_turn","stop_sequence":null,"usage":{"input_tokens":1234,"output_tokens":5},"context_management":{"applied_edits":[{"type":"clear_tool_uses_20250919","cleared_tool_uses":2}]}}`}
	srv, tel := newCMProxy(t, up)
	body := `{"model":"virtual/to_anth","messages":[{"role":"user","content":"Hi"}]}`
	resp, err := http.Post(srv.URL+"/v1/chat/completions", "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatalf("post: %v", err)
	}
	respBody, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("expected 200, got %d: %s", resp.StatusCode, respBody)
	}
	if strings.Contains(string(respBody), "context_management") {
		t.Errorf("applied_edits leaked into body for a client that did not ask: %s", respBody)
	}
	if got := resp.Header.Get("X-Marv-Context-Management"); got != "applied=1" {
		t.Errorf("X-Marv-Context-Management = %q, want applied=1", got)
	}
	recs := tel.RingBuffer().Recent(1)
	if len(recs) != 1 || !strings.Contains(recs[0].ContextManagement, "applied=1") {
		t.Errorf("decision record missing the report note: %+v", recs)
	}
}

// A malformed edits entry is refused with a 400 naming the edit and field; the
// upstream is never asked, and nothing is coerced to a default. The decision
// record marks the refusal so consumers can count refusals uniformly.
func TestContextManagementMalformedIsNamed400(t *testing.T) {
	up := &cmUpstream{}
	srv, tel := newCMProxy(t, up)
	body := `{"model":"virtual/to_anth","messages":[{"role":"user","content":"Hi"}],"context_management":{"edits":[{"type":"clear_tool_uses_20250919","trigger":{"type":"input_tokens","value":"many"}}]}}`
	resp, err := http.Post(srv.URL+"/v1/chat/completions", "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatalf("post: %v", err)
	}
	respBody, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if resp.StatusCode != http.StatusBadRequest {
		t.Fatalf("expected 400, got %d: %s", resp.StatusCode, respBody)
	}
	if !strings.Contains(string(respBody), "clear_tool_uses_20250919") || !strings.Contains(string(respBody), "trigger.value") {
		t.Errorf("400 does not name the edit and field: %s", respBody)
	}
	up.mu.Lock()
	asked := up.body
	up.mu.Unlock()
	if asked != "" {
		t.Errorf("upstream was asked despite the malformed edit: %s", asked)
	}
	recs := tel.RingBuffer().Recent(1)
	if len(recs) != 1 || recs[0].ContextManagement != telemetry.ContextManagementRefused {
		t.Errorf("decision record: want refused, got %+v", recs)
	}
}

// An ask that the target wire cannot carry is refused by name, not dropped quietly.
// The OpenAI wire has no Anthropic context_management equivalent, so an Anthropic
// client whose request is translated to an OpenAI upstream gets a named 400.
func TestContextManagementRefusedOnUnmappableWire(t *testing.T) {
	var mu sync.Mutex
	var asked bool
	oai := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/v1/models" {
			w.Write([]byte(`{"data":[{"id":"qwen3.8-27b"}]}`))
			return
		}
		mu.Lock()
		asked = true
		mu.Unlock()
	}))
	defer oai.Close()
	rawYAML := `
version: 2
server:
  allow_anonymous: true
providers:
  oai:
    endpoint:
      dialects: [openai]
      base_url: ` + oai.URL + `
    keys: ["oai-secret"]
    passthrough: ["qwen3.8-27b"]
virtual_providers:
  virtual:
    models:
      to_oai:
        type: simple
        route:
          target: oai/qwen3.8-27b
`
	cfg, err := config.Load([]byte(rawYAML), config.LoadOptions{})
	if err != nil {
		t.Fatalf("config load: %v", err)
	}
	cat, err := catalog.New(cfg, nil)
	if err != nil {
		t.Fatalf("catalog: %v", err)
	}
	cat.RefreshAll(t.Context())
	rt, err := router.New(cfg, cat, nil)
	if err != nil {
		t.Fatalf("router: %v", err)
	}
	tel := telemetry.New(cfg.Telemetry, nil)
	srv := httptest.NewServer(New(rt, cat, tel).DataHandler())
	defer srv.Close()

	body := `{"model":"virtual/to_oai","max_tokens":64,"messages":[{"role":"user","content":"Hi"}],"context_management":{"edits":[{"type":"compact_20260112"}]}}`
	req, _ := http.NewRequest(http.MethodPost, srv.URL+"/v1/messages", strings.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("anthropic-version", "2023-06-01")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("post: %v", err)
	}
	respBody, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if resp.StatusCode != http.StatusBadRequest {
		t.Fatalf("expected a named 400, got %d: %s", resp.StatusCode, respBody)
	}
	if !strings.Contains(string(respBody), "context_management") {
		t.Errorf("400 does not name context_management: %s", respBody)
	}
	if !strings.Contains(string(respBody), "compact_20260112") {
		t.Errorf("400 does not name the requested edit type: %s", respBody)
	}
	mu.Lock()
	defer mu.Unlock()
	if asked {
		t.Error("unmappable ask reached the upstream instead of a named refusal")
	}
	recs := tel.RingBuffer().Recent(1)
	if len(recs) != 1 || recs[0].ContextManagement != telemetry.ContextManagementRefused {
		t.Errorf("decision record: want refused, got %+v", recs)
	}
}

// Regression: a request that sends none of these fields behaves as before — no
// context_management in the translated body, no beta header, no marv headers.
func TestContextManagementAbsentIsUntouched(t *testing.T) {
	up := &cmUpstream{}
	srv, tel := newCMProxy(t, up)
	body := `{"model":"virtual/to_anth","messages":[{"role":"user","content":"Hi"}]}`
	resp, err := http.Post(srv.URL+"/v1/chat/completions", "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatalf("post: %v", err)
	}
	respBody, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("expected 200, got %d: %s", resp.StatusCode, respBody)
	}
	up.mu.Lock()
	sent, beta := up.body, up.beta
	up.mu.Unlock()
	if strings.Contains(sent, "context_management") {
		t.Errorf("unexpected context_management in translated body: %s", sent)
	}
	if beta != "" {
		t.Errorf("unexpected anthropic-beta forwarded: %q", beta)
	}
	if resp.Header.Get("X-Marv-Context-Management") != "" {
		t.Error("unexpected X-Marv-Context-Management header")
	}
	if strings.Contains(string(respBody), "context_management") {
		t.Errorf("unexpected context_management in answer: %s", respBody)
	}
	recs := tel.RingBuffer().Recent(1)
	if len(recs) != 1 || recs[0].ContextManagement != "" {
		t.Errorf("decision record should stay empty, got %+v", recs)
	}
}
