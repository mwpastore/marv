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

// TestKnownAsEndToEnd routes an OpenAI client at an Anthropic-dialect
// deployment whose upstream ID carries no model name: the known_as hint drives
// the translation name rules (adaptive thinking, dropped sampling params),
// while the outgoing upstream body still carries the real deployment ID, the
// decision record keeps it as UpstreamModel, and /v1/models never exposes the
// hint.
func TestKnownAsEndToEnd(t *testing.T) {
	var mu sync.Mutex
	var lastBody string

	anthUpstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/v1/models" {
			w.Write([]byte(`{"data":[{"id":"az-deployment-7f3a"}]}`))
			return
		}
		b, _ := io.ReadAll(r.Body)
		mu.Lock()
		lastBody = string(b)
		mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		w.Write([]byte(`{
			"id": "msg_1", "type": "message", "role": "assistant",
			"model": "az-deployment-7f3a",
			"content": [{"type": "text", "text": "ok"}],
			"stop_reason": "end_turn", "stop_sequence": null,
			"usage": {"input_tokens": 5, "output_tokens": 1}
		}`))
	}))
	defer anthUpstream.Close()

	rawYAML := `
version: 2
server:
  allow_anonymous: true
  response_model_mode: requested
providers:
  anth:
    endpoint:
      dialects: [anthropic]
      base_url: ` + anthUpstream.URL + `
    local: false
    keys: ["anth-secret"]
    passthrough: ["az-deployment-7f3a"]
    models:
      az-deployment-7f3a:
        known_as: claude-opus-5-5
virtual_providers:
  virtual:
    models:
      smart:
        type: simple
        route:
          target: anth/az-deployment-7f3a
`
	cfg, err := config.Load([]byte(rawYAML), config.LoadOptions{})
	if err != nil {
		t.Fatalf("config load: %v", err)
	}
	cat, err := catalog.New(cfg, nil)
	if err != nil {
		t.Fatalf("catalog: %v", err)
	}
	cat.RefreshAll(context.Background())

	e, ok := cat.Get("anth/az-deployment-7f3a")
	if !ok || e.KnownAs != "claude-opus-5-5" {
		t.Fatalf("catalog entry must carry the hint, got %+v", e)
	}

	rt, err := router.New(cfg, cat, nil)
	if err != nil {
		t.Fatalf("router: %v", err)
	}
	tel := telemetry.New(cfg.Telemetry, nil)
	srv := httptest.NewServer(New(rt, cat, tel).DataHandler())
	defer srv.Close()

	resp, err := http.Post(srv.URL+"/v1/chat/completions", "application/json", strings.NewReader(`{
		"model": "virtual/smart",
		"temperature": 0.2,
		"reasoning_effort": "high",
		"messages": [{"role": "user", "content": "Hi"}]
	}`))
	if err != nil {
		t.Fatalf("post: %v", err)
	}
	body, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("expected 200, got %d: %s", resp.StatusCode, body)
	}

	mu.Lock()
	got := lastBody
	mu.Unlock()
	var upstream struct {
		Model       string          `json:"model"`
		Temperature *float64        `json:"temperature"`
		Thinking    json.RawMessage `json:"thinking"`
	}
	if err := json.Unmarshal([]byte(got), &upstream); err != nil {
		t.Fatalf("decode upstream body %q: %v", got, err)
	}
	if upstream.Model != "az-deployment-7f3a" {
		t.Fatalf("hint must never touch the outgoing model field, got %q", upstream.Model)
	}
	if upstream.Temperature != nil {
		t.Fatalf("hint-driven name rule must drop temperature, got %v", upstream.Temperature)
	}
	if !strings.Contains(string(upstream.Thinking), `"adaptive"`) {
		t.Fatalf("hint-driven name rule must select adaptive thinking, got %s", upstream.Thinking)
	}

	// Telemetry keeps the real deployment ID, never the hint.
	recs := tel.RingBuffer().Recent(1)
	if len(recs) != 1 || recs[0].UpstreamModel != "az-deployment-7f3a" {
		t.Fatalf("expected UpstreamModel az-deployment-7f3a, got %+v", recs)
	}

	// /v1/models never exposes known_as or capability_sources.
	listResp, err := http.Get(srv.URL + "/v1/models")
	if err != nil {
		t.Fatalf("get /v1/models: %v", err)
	}
	listBody, _ := io.ReadAll(listResp.Body)
	listResp.Body.Close()
	if strings.Contains(string(listBody), "known_as") || strings.Contains(string(listBody), "claude-opus-5-5") {
		t.Fatalf("/v1/models must not expose the hint: %s", listBody)
	}
}
