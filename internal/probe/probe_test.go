package probe

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/mwpastore/marv/internal/catalog"
	"github.com/mwpastore/marv/internal/config"
	"go.yaml.in/yaml/v4"
)

// fakeServer is a vLLM-like server whose answers each test shapes.
type fakeServer struct {
	ctx          int  // max_model_len
	outputCap    int  // largest max_tokens accepted; 0 means ctx less the prompt
	anyEffort    bool // accepts a made-up reasoning_effort
	vision       bool
	responses    bool
	promptTokens int
}

func (f *fakeServer) handler(t *testing.T) http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /v1/models", func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewEncoder(w).Encode(map[string]any{"data": []any{map[string]any{"id": "qwen-local", "max_model_len": f.ctx}}})
	})
	mux.HandleFunc("POST /v1/responses", func(w http.ResponseWriter, r *http.Request) {
		if !f.responses {
			http.NotFound(w, r)
			return
		}
		var req map[string]any
		_ = json.NewDecoder(r.Body).Decode(&req)
		if req["tools"] != nil {
			http.Error(w, `{"error":{"message":"hosted tools are not supported"}}`, http.StatusBadRequest)
			return
		}
		_ = json.NewEncoder(w).Encode(map[string]any{"output": []any{map[string]any{"type": "message"}}})
	})
	mux.HandleFunc("POST /v1/chat/completions", func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "Bearer vk" {
			http.Error(w, "unauthorized", http.StatusUnauthorized)
			return
		}
		var req map[string]any
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			t.Errorf("decode: %v", err)
		}
		if req["model"] != "qwen-local" {
			http.Error(w, `{"error":{"message":"model not found"}}`, http.StatusNotFound)
			return
		}
		bad := func(msg string) {
			w.WriteHeader(http.StatusBadRequest)
			_ = json.NewEncoder(w).Encode(map[string]any{"error": map[string]any{"message": msg}})
		}
		if e, ok := req["reasoning_effort"].(string); ok && !f.anyEffort && !slices.Contains([]string{"low", "medium", "high"}, e) {
			bad("invalid reasoning_effort")
			return
		}
		if n, ok := req["max_tokens"].(float64); ok {
			limit := f.outputCap
			if limit == 0 {
				limit = f.ctx - f.promptTokens
			}
			if int(n) > limit {
				bad("max_tokens is too large")
				return
			}
		}
		if req["stream"] == true {
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = w.Write([]byte("data: {}\n\n"))
			return
		}
		msgs := req["messages"].([]any)
		content := msgs[0].(map[string]any)["content"]
		msg := map[string]any{"role": "assistant", "content": "ok"}
		completion := 2
		switch {
		case req["tools"] != nil:
			msg["tool_calls"] = []any{map[string]any{"function": map[string]any{"name": "get_weather", "arguments": `{"city":"Paris"}`}}}
		case req["response_format"] != nil:
			msg["content"] = `{"color":"green"}`
		case !isString(content):
			if !f.vision {
				bad("this model does not support image input")
				return
			}
			msg["content"] = "Red."
		case strings.Contains(content.(string), "bat and ball"):
			msg["reasoning_content"] = "the ball is x"
			msg["content"] = "0.05"
		case req["max_tokens"] == float64(1):
			completion = 1
		case req["max_completion_tokens"] != nil:
			completion = 7 // ignored
		}
		_ = json.NewEncoder(w).Encode(map[string]any{
			"choices": []any{map[string]any{"finish_reason": "stop", "message": msg}},
			"usage":   map[string]any{"prompt_tokens": f.promptTokens, "completion_tokens": completion},
		})
	})
	return mux
}

func isString(v any) bool { _, ok := v.(string); return ok }

func setup(t *testing.T, f *fakeServer, models string) (*Prober, *catalog.Catalog) {
	t.Helper()
	srv := httptest.NewServer(f.handler(t))
	t.Cleanup(srv.Close)
	raw := `
version: 2
server: { allow_anonymous: true }
providers:
  "vllm[box]":
    endpoint: { engine: vllm, dialects: [openai], base_url: ` + srv.URL + ` }
    local: true
    keys: ["vk"]
    discover: true
    passthrough: ["*"]
` + models + `
  openrouter:
    keys: ["or"]
    endpoint: { base_url: ` + srv.URL + `/none }
virtual_keys:
  k: { name: test, key: k }
virtual_providers:
  virtual:
    models:
      chat: { type: simple, route: { target: "vllm[box]/qwen-local" } }
`
	cfg, err := config.Load([]byte(raw), config.LoadOptions{})
	if err != nil {
		t.Fatalf("load config: %v", err)
	}
	cat, err := catalog.New(cfg, nil)
	if err != nil {
		t.Fatalf("catalog: %v", err)
	}
	cat.RefreshAll(context.Background())
	return New(cfg, cat, 5*time.Second), cat
}

func probeOne(t *testing.T, p *Prober) *Report {
	t.Helper()
	targets, err := p.Targets(nil)
	if err != nil || len(targets) != 1 || targets[0].ID != "vllm[box]/qwen-local" {
		t.Fatalf("targets = %v, %v; want only vllm[box]/qwen-local", targets, err)
	}
	r := p.Probe(context.Background(), targets[0])
	if r.Error != "" {
		t.Fatalf("probe error: %s", r.Error)
	}
	return r
}

func TestProbeFindsWhatDiscoveryCannot(t *testing.T) {
	p, _ := setup(t, &fakeServer{ctx: 32768, outputCap: 8192, promptTokens: 10}, "")
	r := probeOne(t, p)

	s := r.Suggested
	if s == nil {
		t.Fatalf("no suggestion; checks: %+v", r.Checks)
	}
	if s.Tools == nil || !*s.Tools || s.StructuredOutputs == nil || !*s.StructuredOutputs {
		t.Errorf("tools/structured_outputs = %v/%v, want true/true", s.Tools, s.StructuredOutputs)
	}
	if s.Vision == nil || *s.Vision {
		t.Errorf("vision = %v, want false from the refusal", s.Vision)
	}
	if s.Reasoning == nil || !*s.Reasoning || !slices.Equal(s.ThinkingLevels, []string{"low", "medium", "high"}) {
		t.Errorf("reasoning/levels = %v/%v", s.Reasoning, s.ThinkingLevels)
	}
	if s.MaxOutputTokens == nil || *s.MaxOutputTokens != 8192 {
		t.Errorf("max_output_tokens = %v, want 8192", s.MaxOutputTokens)
	}
	if s.ResponsesAPI == nil || *s.ResponsesAPI {
		t.Errorf("responses_api = %v, want false from the 404", s.ResponsesAPI)
	}
	// The name rule already sends max_tokens, sampling params were accepted,
	// and discovery owns the context window.
	if s.OutputLimitField != "" || s.SamplingParams != nil || s.ContextWindow != nil || s.MaxInputTokens != nil || s.HostedTools != nil {
		t.Errorf("unexpected fields in %+v", s)
	}

	var prunes []string
	for _, c := range r.Changes {
		if c.Prunes != "" {
			prunes = append(prunes, c.Field)
		}
	}
	if want := []string{"vision", "max_output_tokens", "responses_api"}; !slices.Equal(prunes, want) {
		t.Errorf("pruning changes = %v, want %v", prunes, want)
	}
}

func TestContextBoundIsNotAnOutputCap(t *testing.T) {
	p, _ := setup(t, &fakeServer{ctx: 32768, promptTokens: 10}, "")
	r := probeOne(t, p)
	if r.Suggested != nil && r.Suggested.MaxOutputTokens != nil {
		t.Fatalf("max_output_tokens = %d; the limit is the context window less the prompt", *r.Suggested.MaxOutputTokens)
	}
}

func TestUnvalidatedLevelsStayUnknown(t *testing.T) {
	p, _ := setup(t, &fakeServer{ctx: 32768, promptTokens: 10, anyEffort: true}, "")
	r := probeOne(t, p)
	if r.Suggested != nil && len(r.Suggested.ThinkingLevels) > 0 {
		t.Fatalf("thinking_levels = %v from a server that accepts a made-up level", r.Suggested.ThinkingLevels)
	}
}

func TestHostedToolRefusalAndConfigConflict(t *testing.T) {
	p, _ := setup(t, &fakeServer{ctx: 32768, promptTokens: 10, vision: true, responses: true}, `
    models:
      qwen-local:
        capabilities: { tools: false, vision: true }`)
	r := probeOne(t, p)

	var tools *Change
	for i := range r.Changes {
		switch r.Changes[i].Field {
		case "tools":
			tools = &r.Changes[i]
		case "vision":
			t.Errorf("vision: the probe agrees with the config, so nothing changes")
		}
	}
	if tools == nil || tools.Source != string(config.SourceModelConfig) || tools.Current != false || tools.Value != true {
		t.Errorf("tools change = %+v, want model_config false -> true", tools)
	}
	if s := r.Suggested; s.ResponsesAPI == nil || !*s.ResponsesAPI || s.HostedTools == nil || len(*s.HostedTools) != 0 {
		t.Errorf("responses_api/hosted_tools = %v/%v, want true/[]", s.ResponsesAPI, s.HostedTools)
	}
}

func TestTargets(t *testing.T) {
	p, _ := setup(t, &fakeServer{ctx: 32768, promptTokens: 10}, "")
	if _, err := p.Targets([]string{"virtual/chat"}); err == nil || !strings.Contains(err.Error(), "virtual") {
		t.Errorf("virtual model: err = %v", err)
	}
	if _, err := p.Targets([]string{"vllm[box]/nope"}); err == nil {
		t.Errorf("unknown model: no error")
	}
	got, err := p.Targets([]string{"vllm[box]/qwen-local"})
	if err != nil || len(got) != 1 {
		t.Errorf("named model: %v, %v", got, err)
	}
}

// The YAML fragment must load as config, with values that pass validation.
func TestYAMLRoundTrips(t *testing.T) {
	p, _ := setup(t, &fakeServer{ctx: 32768, outputCap: 8192, promptTokens: 10, responses: true}, "")
	r := probeOne(t, p)
	var buf bytes.Buffer
	if err := WriteYAML(&buf, []*Report{r}, time.Date(2026, 12, 6, 0, 0, 0, 0, time.UTC)); err != nil {
		t.Fatal(err)
	}
	var doc struct {
		Providers map[string]config.ProviderConfig `yaml:"providers"`
	}
	if err := yaml.Unmarshal(buf.Bytes(), &doc); err != nil {
		t.Fatalf("unmarshal:\n%s\n%v", buf.String(), err)
	}
	m := doc.Providers["vllm[box]"].Models["qwen-local"]
	if m == nil || m.Capabilities == nil {
		t.Fatalf("no capabilities for vllm[box]/qwen-local in:\n%s", buf.String())
	}
	if errs := config.ValidateCapabilities("x", m.Capabilities); len(errs) > 0 {
		t.Fatalf("invalid suggestion: %v\n%s", errs, buf.String())
	}
	if !strings.Contains(buf.String(), "# Probed 2026-12-06 with marv probe.") {
		t.Errorf("missing provenance comment:\n%s", buf.String())
	}
}
