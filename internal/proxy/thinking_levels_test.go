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

// A declared per-model thinking_levels set drives cross-dialect translation
// (high on {medium,xhigh} maps up to xhigh), and the mapping lands on the
// decision record so a swapped level is never invisible.
func TestThinkingLevelsFromCatalogMappedAndRecorded(t *testing.T) {
	var mu sync.Mutex
	var lastAnthBody string

	anthUpstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/v1/models" {
			w.Write([]byte(`{"data":[{"id":"claude-opus-5-5"}]}`))
			return
		}
		b, _ := io.ReadAll(r.Body)
		mu.Lock()
		lastAnthBody = string(b)
		mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		w.Write([]byte(`{
			"id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
			"content": [{"type": "text", "text": "ok"}],
			"stop_reason": "end_turn",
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
    passthrough: ["claude-opus-5-5"]
    models:
      claude-opus-5-5:
        capabilities:
          reasoning: true
          thinking_levels: [medium, xhigh]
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
	cat.RefreshAll(context.Background())
	if entry, ok := cat.Get("anth/claude-opus-5-5"); !ok || entry.Capabilities == nil ||
		entry.Capabilities.ThinkingLevels == nil || len(*entry.Capabilities.ThinkingLevels) != 2 {
		t.Fatalf("catalog entry lacks declared thinking_levels: %+v", entry)
	}
	rt, err := router.New(cfg, cat, nil)
	if err != nil {
		t.Fatalf("router: %v", err)
	}
	tel := telemetry.New(cfg.Telemetry, nil)
	srv := httptest.NewServer(New(rt, cat, tel).DataHandler())
	defer srv.Close()

	resp, err := http.Post(srv.URL+"/v1/chat/completions", "application/json", strings.NewReader(`{
		"model": "virtual/to_anth",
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
	upstream := lastAnthBody
	mu.Unlock()
	var sent struct {
		OutputConfig struct {
			Effort string `json:"effort"`
		} `json:"output_config"`
	}
	if err := json.Unmarshal([]byte(upstream), &sent); err != nil {
		t.Fatalf("decode upstream body: %v (%s)", err, upstream)
	}
	if sent.OutputConfig.Effort != "xhigh" {
		t.Fatalf("upstream effort = %q, want xhigh (nearest-ties-up on {medium,xhigh}); body: %s", sent.OutputConfig.Effort, upstream)
	}

	recs := tel.RingBuffer().Recent(1)
	if len(recs) != 1 || recs[0].ThinkingMapping != "high->xhigh" {
		t.Fatalf("decision record lacks the thinking mapping: %+v", recs)
	}
}

// A thinking mapping recorded for a candidate that then fails must not leak onto
// the final decision record when fallback lands on a native, unmapped candidate.
func TestThinkingMappingClearedOnFallbackToNativeCandidate(t *testing.T) {
	anthUpstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/v1/models" {
			w.Write([]byte(`{"data":[{"id":"claude-opus-5-5"}]}`))
			return
		}
		// Translation runs (and records a mapping), but the upstream rejects: fall back.
		w.WriteHeader(http.StatusInternalServerError)
		w.Write([]byte(`{"type":"error","error":{"type":"api_error","message":"boom"}}`))
	}))
	defer anthUpstream.Close()

	oaiUpstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/v1/models" {
			w.Write([]byte(`{"data":[{"id":"qwen3.8-27b"}]}`))
			return
		}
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
  anth:
    endpoint:
      dialects: [anthropic]
      base_url: ` + anthUpstream.URL + `
    local: false
    keys: ["anth-secret"]
    passthrough: ["claude-opus-5-5"]
    models:
      claude-opus-5-5:
        capabilities:
          reasoning: true
          thinking_levels: [medium, xhigh]
  oai2:
    endpoint:
      dialects: [openai]
      base_url: ` + oaiUpstream.URL + `
    local: true
    keys: ["oai-secret"]
    passthrough: ["qwen3.8-27b"]
virtual_providers:
  virtual:
    models:
      fb:
        type: simple
        route:
          target: anth/claude-opus-5-5
          fallbacks:
            - target: oai2/qwen3.8-27b
              weight: 100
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
	rt, err := router.New(cfg, cat, nil)
	if err != nil {
		t.Fatalf("router: %v", err)
	}
	tel := telemetry.New(cfg.Telemetry, nil)
	srv := httptest.NewServer(New(rt, cat, tel).DataHandler())
	defer srv.Close()

	resp, err := http.Post(srv.URL+"/v1/chat/completions", "application/json", strings.NewReader(`{
		"model": "virtual/fb",
		"reasoning_effort": "high",
		"messages": [{"role": "user", "content": "Hi"}]
	}`))
	if err != nil {
		t.Fatalf("post: %v", err)
	}
	body, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("expected fallback to serve 200, got %d: %s", resp.StatusCode, body)
	}
	recs := tel.RingBuffer().Recent(1)
	if len(recs) != 1 {
		t.Fatalf("want one decision record, got %d", len(recs))
	}
	if recs[0].Translated || recs[0].ThinkingMapping != "" {
		t.Fatalf("stale mapping/dialect leaked from the failed translated candidate: %+v", recs[0])
	}
}

// A stated-empty thinking_levels model (explicit [] or [none], issue #73) is
// reporting-only: translation must treat it exactly like an unknown model,
// clamping effort onto the per-direction default sets in both directions.
func TestStatedEmptyThinkingLevelsFallBackToDefaultClamp(t *testing.T) {
	var mu sync.Mutex
	var lastAnthBody, lastOAIBody string

	anthUpstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/v1/models" {
			w.Write([]byte(`{"data":[{"id":"claude-opus-5-5"}]}`))
			return
		}
		b, _ := io.ReadAll(r.Body)
		mu.Lock()
		lastAnthBody = string(b)
		mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		w.Write([]byte(`{
			"id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
			"content": [{"type": "text", "text": "ok"}],
			"stop_reason": "end_turn",
			"usage": {"input_tokens": 5, "output_tokens": 1}
		}`))
	}))
	defer anthUpstream.Close()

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
  anth:
    endpoint:
      dialects: [anthropic]
      base_url: ` + anthUpstream.URL + `
    local: false
    keys: ["anth-secret"]
    passthrough: ["claude-opus-5-5"]
    models:
      claude-opus-5-5:
        capabilities:
          reasoning: true
          thinking_levels: []
  oai:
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
          thinking_levels: [none]
virtual_providers:
  virtual:
    models:
      to_anth_empty:
        type: simple
        route:
          target: anth/claude-opus-5-5
      to_oai_empty:
        type: simple
        route:
          target: oai/qwen3.8-27b
`
	cfg, err := config.Load([]byte(rawYAML), config.LoadOptions{})
	if err != nil {
		t.Fatalf("config load: %v", err)
	}
	// Both spellings decode as stated-empty: a pointer to a non-nil empty slice.
	for _, entry := range []*config.Capabilities{
		cfg.Providers["anth"].Models["claude-opus-5-5"].Capabilities,
		cfg.Providers["oai"].Models["qwen3.8-27b"].Capabilities,
	} {
		if entry.ThinkingLevels == nil || *entry.ThinkingLevels == nil || len(*entry.ThinkingLevels) != 0 {
			t.Fatalf("stated-empty must survive config load, got %v", entry.ThinkingLevels)
		}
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
	tel := telemetry.New(cfg.Telemetry, nil)
	srv := httptest.NewServer(New(rt, cat, tel).DataHandler())
	defer srv.Close()

	// openai -> anthropic: this test pins that stated-empty-as-sent still
	// clamps to the default {low,medium,high} sets in both directions: the
	// proxy passes the stated-empty set into translation as an empty slice
	// and the dialect falls back on len==0. Populated-set mapping is covered
	// by TestThinkingLevelsFromCatalogMappedAndRecorded.
	resp, err := http.Post(srv.URL+"/v1/chat/completions", "application/json", strings.NewReader(`{
		"model": "virtual/to_anth_empty",
		"reasoning_effort": "xhigh",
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
	anthBody := lastAnthBody
	mu.Unlock()
	var anthSent struct {
		OutputConfig struct {
			Effort string `json:"effort"`
		} `json:"output_config"`
	}
	if err := json.Unmarshal([]byte(anthBody), &anthSent); err != nil {
		t.Fatalf("decode anthropic upstream body: %v (%s)", err, anthBody)
	}
	if anthSent.OutputConfig.Effort != "high" {
		t.Fatalf("stated-empty openai->anthropic: effort = %q, want high (default clamp); body: %s", anthSent.OutputConfig.Effort, anthBody)
	}

	// anthropic -> openai: xhigh clamps onto the default set as well.
	req, _ := http.NewRequest(http.MethodPost, srv.URL+"/v1/messages", strings.NewReader(`{
		"model": "virtual/to_oai_empty",
		"max_tokens": 64,
		"output_config": {"effort": "xhigh"},
		"messages": [{"role": "user", "content": "Hi"}]
	}`))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("anthropic-version", "2023-06-01")
	aresp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("post messages: %v", err)
	}
	abody, _ := io.ReadAll(aresp.Body)
	aresp.Body.Close()
	if aresp.StatusCode != http.StatusOK {
		t.Fatalf("expected 200, got %d: %s", aresp.StatusCode, abody)
	}
	mu.Lock()
	oaiBody := lastOAIBody
	mu.Unlock()
	var oaiSent struct {
		ReasoningEffort *string `json:"reasoning_effort"`
	}
	if err := json.Unmarshal([]byte(oaiBody), &oaiSent); err != nil {
		t.Fatalf("decode openai upstream body: %v (%s)", err, oaiBody)
	}
	if oaiSent.ReasoningEffort == nil || *oaiSent.ReasoningEffort != "high" {
		t.Fatalf("stated-empty anthropic->openai: reasoning_effort = %v, want high (default clamp); body: %s", oaiSent.ReasoningEffort, oaiBody)
	}
}

// End-to-end (issue #73): an Anthropic-discovered effort:{"supported":false}
// entry resolves to a stated-empty set with discovery provenance, and
// /v1/models publishes "thinking_levels":[] in its marv_capabilities, while
// a model with no levels stated publishes no thinking_levels key.
func TestStatedEmptyDiscoveryPublishesEmptyLevelsInModelList(t *testing.T) {
	anthUpstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/v1/models" {
			w.Write([]byte(`{"data":[
			  {"id":"claude-noeffort","max_input_tokens":200000,"max_tokens":32000,
			   "capabilities":{"effort":{"supported":false}}},
			  {"id":"claude-bare","max_input_tokens":200000,"max_tokens":32000}
			],"has_more":false}`))
			return
		}
		http.NotFound(w, r)
	}))
	defer anthUpstream.Close()

	rawYAML := `
version: 2
server:
  allow_anonymous: true
providers:
  anth:
    endpoint:
      dialects: [anthropic]
      base_url: ` + anthUpstream.URL + `
    local: false
    keys: ["anth-secret"]
    passthrough: ["claude-noeffort", "claude-bare"]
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

	// Resolution: effort.supported=false lands as stated-empty with discovery
	// provenance; the bare model (no effort key) stays unknown.
	noeffort, ok := cat.Get("anth/claude-noeffort")
	if !ok || noeffort.Status != catalog.StatusHealthy {
		t.Fatalf("unexpected claude-noeffort entry: %+v", noeffort)
	}
	if noeffort.Capabilities == nil || noeffort.Capabilities.ThinkingLevels == nil ||
		*noeffort.Capabilities.ThinkingLevels == nil || len(*noeffort.Capabilities.ThinkingLevels) != 0 {
		t.Fatalf("effort.supported=false must resolve stated-empty, got %+v", noeffort.Capabilities)
	}
	if src := noeffort.CapSources.Source("thinking_levels"); src == nil || src.Kind != config.SourceDiscovery {
		t.Fatalf("thinking_levels provenance = %+v, want discovery", src)
	}
	bare, ok := cat.Get("anth/claude-bare")
	if !ok {
		t.Fatalf("claude-bare not in catalog")
	}
	if bare.Capabilities != nil && bare.Capabilities.ThinkingLevels != nil {
		t.Fatalf("a model with no effort stated must stay unknown, got %v", *bare.Capabilities.ThinkingLevels)
	}

	// Wire: the listing publishes the empty set as [] and omits the key for
	// the unknown model.
	rt, err := router.New(cfg, cat, nil)
	if err != nil {
		t.Fatalf("router: %v", err)
	}
	srv := httptest.NewServer(New(rt, cat, telemetry.New(cfg.Telemetry, nil)).DataHandler())
	defer srv.Close()
	resp, err := http.Get(srv.URL + "/v1/models")
	if err != nil {
		t.Fatalf("get models: %v", err)
	}
	body, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("want 200, got %d: %s", resp.StatusCode, body)
	}
	var page struct {
		Data []struct {
			ID               string          `json:"id"`
			MarvCapabilities json.RawMessage `json:"marv_capabilities"`
		} `json:"data"`
	}
	if err := json.Unmarshal(body, &page); err != nil {
		t.Fatalf("decode list: %v (%s)", err, body)
	}
	byID := map[string]json.RawMessage{}
	for _, m := range page.Data {
		byID[m.ID] = m.MarvCapabilities
	}
	caps, ok := byID["anth/claude-noeffort"]
	if !ok {
		t.Fatalf("claude-noeffort not listed: %s", body)
	}
	if !strings.Contains(string(caps), `"thinking_levels":[]`) {
		t.Fatalf("stated-empty must publish \"thinking_levels\":[], got %s", caps)
	}
	if bareCaps, ok := byID["anth/claude-bare"]; ok && strings.Contains(string(bareCaps), "thinking_levels") {
		t.Fatalf("unknown levels must omit the key, got %s", bareCaps)
	}
}
