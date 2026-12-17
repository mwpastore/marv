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

// A declared reasoning: false on an OpenAI-wire upstream reaches the
// Anthropic->OpenAI translator through the catalog: the forwarded body carries
// no reasoning_effort and the decision record no thinking_mapping, while a
// reasoning: true model still forwards the mapped effort.
func TestReasoningFalseWiredFromCatalogToOpenAIWire(t *testing.T) {
	var mu sync.Mutex
	var lastOAIBody string

	oaiUpstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/v1/models" {
			w.Write([]byte(`{"data":[{"id":"qwen3.8-27b"}]}`))
			return
		}
		b, _ := io.ReadAll(r.Body)
		mu.Lock()
		lastOAIBody = string(b)
		mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		w.Write([]byte(`{
			"id": "chatcmpl_1", "object": "chat.completion", "created": 1700000000,
			"model": "qwen3.8-27b",
			"choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
			"usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4}
		}`))
	}))
	defer oaiUpstream.Close()

	rawYAML := `
version: 2
server:
  allow_anonymous: true
  response_model_mode: requested
providers:
  oai_no:
    endpoint:
      dialects: [openai]
      base_url: ` + oaiUpstream.URL + `
    local: true
    keys: ["oai-secret"]
    passthrough: ["qwen3.8-27b"]
    models:
      qwen3.8-27b:
        capabilities:
          reasoning: false
  oai_yes:
    endpoint:
      dialects: [openai]
      base_url: ` + oaiUpstream.URL + `
    local: true
    keys: ["oai-secret"]
    passthrough: ["qwen3.8-27b"]
    models:
      qwen3.8-27b:
        capabilities:
          reasoning: true
virtual_providers:
  virtual:
    models:
      no_reason:
        type: simple
        route:
          target: oai_no/qwen3.8-27b
      yes_reason:
        type: simple
        route:
          target: oai_yes/qwen3.8-27b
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
	if entry, ok := cat.Get("oai_no/qwen3.8-27b"); !ok || entry.Capabilities == nil ||
		entry.Capabilities.Reasoning == nil || *entry.Capabilities.Reasoning {
		t.Fatalf("catalog entry must declare reasoning: false: %+v", entry)
	}
	rt, err := router.New(cfg, cat, nil)
	if err != nil {
		t.Fatalf("router: %v", err)
	}
	tel := telemetry.New(cfg.Telemetry, nil)
	srv := httptest.NewServer(New(rt, cat, tel).DataHandler())
	defer srv.Close()

	postAnthropic := func(virtual string) {
		t.Helper()
		req, _ := http.NewRequest(http.MethodPost, srv.URL+"/v1/messages", strings.NewReader(`{
			"model": "`+virtual+`",
			"max_tokens": 64,
			"thinking": {"type": "enabled", "budget_tokens": 5000},
			"output_config": {"effort": "high"},
			"messages": [{"role": "user", "content": "Hi"}]
		}`))
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("anthropic-version", "2023-06-01")
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatalf("post %s: %v", virtual, err)
		}
		body, _ := io.ReadAll(resp.Body)
		resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("expected 200 for %s, got %d: %s", virtual, resp.StatusCode, body)
		}
	}
	forwardedEffort := func(t *testing.T) (string, bool) {
		t.Helper()
		mu.Lock()
		upstream := lastOAIBody
		mu.Unlock()
		var sent struct {
			ReasoningEffort *string `json:"reasoning_effort"`
		}
		if err := json.Unmarshal([]byte(upstream), &sent); err != nil {
			t.Fatalf("decode upstream body %q: %v", upstream, err)
		}
		if sent.ReasoningEffort == nil {
			return "", false
		}
		return *sent.ReasoningEffort, true
	}

	// Declared reasoning: false: thinking and effort are both dropped toward the
	// OpenAI upstream, with no mapping on the decision record.
	postAnthropic("virtual/no_reason")
	if got, ok := forwardedEffort(t); ok {
		t.Fatalf("declared reasoning: false must not forward reasoning_effort, got %q", got)
	}
	recs := tel.RingBuffer().Recent(1)
	if len(recs) != 1 || !recs[0].Translated || recs[0].ThinkingMapping != "" {
		t.Fatalf("reasoning: false must record a translated request with no thinking_mapping: %+v", recs)
	}

	// Declared reasoning: true keeps the mapping: budget 5000 -> medium.
	postAnthropic("virtual/yes_reason")
	if got, ok := forwardedEffort(t); !ok || got != "medium" {
		t.Fatalf("reasoning: true, budget 5000: forwarded reasoning_effort = %q (present %v), want medium", got, ok)
	}
	recs = tel.RingBuffer().Recent(1)
	if len(recs) != 1 || recs[0].ThinkingMapping != "" {
		t.Fatalf("medium is inside the default set: no mapping expected, got %+v", recs)
	}
}
