package probe

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/mwpastore/marv/internal/catalog"
	"github.com/mwpastore/marv/internal/config"
	"go.yaml.in/yaml/v4"
)

// fakeServer is a vLLM-like server whose answers each test shapes.
type fakeServer struct {
	ctx            int  // max_model_len
	outputCap      int  // largest output budget accepted; 0 means ctx less the prompt
	anyEffort      bool // accepts a made-up reasoning_effort
	vision         bool
	visionReply    string // answer to an image when not refusing it
	responses      bool
	webSearch      bool // runs web_search rather than refusing it
	promptTokens   int
	completionOnly bool   // refuses max_tokens; takes max_completion_tokens
	reasoning      string // "" field, "tokens" usage count only, "close" a bare </think> in content
	schemaNoChoice bool   // answers a schema request with a 200 error envelope
	failLevel      string // reasoning_effort answered with 503
	onChat         func() // called on every chat request

	streams atomic.Int32 // streamed requests, accepted or not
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
		out := []any{map[string]any{"type": "message"}}
		if req["tools"] != nil {
			if !f.webSearch {
				http.Error(w, `{"error":{"message":"hosted tools are not supported"}}`, http.StatusBadRequest)
				return
			}
			out = append([]any{map[string]any{"type": "web_search_call"}}, out...)
		}
		_ = json.NewEncoder(w).Encode(map[string]any{"output": out})
	})
	mux.HandleFunc("POST /v1/chat/completions", func(w http.ResponseWriter, r *http.Request) {
		if f.onChat != nil {
			f.onChat()
		}
		if r.Header.Get("Authorization") != "Bearer vk" {
			http.Error(w, "unauthorized", http.StatusUnauthorized)
			return
		}
		var req map[string]any
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			t.Errorf("decode: %v", err)
		}
		if req["stream"] == true {
			f.streams.Add(1)
		}
		if req["model"] != "qwen-local" {
			http.Error(w, `{"error":{"message":"model not found"}}`, http.StatusNotFound)
			return
		}
		bad := func(msg string) {
			w.WriteHeader(http.StatusBadRequest)
			_ = json.NewEncoder(w).Encode(map[string]any{"error": map[string]any{"message": msg}})
		}
		if e, ok := req["reasoning_effort"].(string); ok {
			if e == f.failLevel {
				http.Error(w, "busy", http.StatusServiceUnavailable)
				return
			}
			if !f.anyEffort && !slices.Contains([]string{"low", "medium", "high"}, e) {
				bad("invalid reasoning_effort")
				return
			}
		}
		field := "max_tokens"
		if f.completionOnly {
			field = "max_completion_tokens"
			if req["max_tokens"] != nil {
				bad("max_tokens is not supported with this model; use max_completion_tokens")
				return
			}
		}
		if n, ok := req[field].(float64); ok {
			limit := f.outputCap
			if limit == 0 {
				limit = f.ctx - f.promptTokens
			}
			if int(n) > limit {
				bad(field + " is too large")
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
		usage := map[string]any{"prompt_tokens": f.promptTokens, "completion_tokens": 2}
		switch {
		case req["tools"] != nil:
			msg["tool_calls"] = []any{map[string]any{"function": map[string]any{"name": "get_weather", "arguments": `{"city":"Paris"}`}}}
		case req["response_format"] != nil:
			if f.schemaNoChoice {
				_, _ = w.Write([]byte(`{"error":{"message":"upstream provider error"}}`))
				return
			}
			msg["content"] = `{"color":"green"}`
		case !isString(content):
			switch {
			case f.vision:
				msg["content"] = "Red."
			case f.visionReply != "":
				msg["content"] = f.visionReply
			default:
				bad("this model does not support image input")
				return
			}
		case strings.Contains(content.(string), "bat and ball"):
			msg["content"] = "0.05"
			switch f.reasoning {
			case "tokens":
				usage["completion_tokens_details"] = map[string]any{"reasoning_tokens": 120}
			case "close":
				msg["content"] = "the ball is x\n</think>\n0.05"
			default:
				msg["reasoning_content"] = "the ball is x"
			}
		case req[field] == float64(1):
			usage["completion_tokens"] = 1
		}
		_ = json.NewEncoder(w).Encode(map[string]any{
			"choices": []any{map[string]any{"finish_reason": "stop", "message": msg}},
			"usage":   usage,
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

func target(t *testing.T, p *Prober) *catalog.ModelEntry {
	t.Helper()
	targets, err := p.Targets(nil)
	if err != nil || len(targets) != 1 || targets[0].ID != "vllm[box]/qwen-local" {
		t.Fatalf("targets = %v, %v; want only vllm[box]/qwen-local", targets, err)
	}
	return targets[0]
}

func probeOne(t *testing.T, p *Prober) *Report {
	t.Helper()
	r := p.Probe(context.Background(), target(t, p))
	if r.Error != "" {
		t.Fatalf("probe error: %s", r.Error)
	}
	return r
}

func checkOf(r *Report, field string) Check {
	for _, c := range r.Checks {
		if c.Field == field {
			return c
		}
	}
	return Check{}
}

func suggested(r *Report) *config.Capabilities {
	if r.Suggested == nil {
		return &config.Capabilities{}
	}
	return r.Suggested
}

func TestProbeFindsWhatDiscoveryCannot(t *testing.T) {
	p, _ := setup(t, &fakeServer{ctx: 32768, outputCap: 8192, promptTokens: 10}, "")
	r := probeOne(t, p)

	s := suggested(r)
	if s.Tools == nil || !*s.Tools || s.StructuredOutputs == nil || !*s.StructuredOutputs {
		t.Errorf("tools/structured_outputs = %v/%v, want true/true", s.Tools, s.StructuredOutputs)
	}
	if s.Vision == nil || *s.Vision {
		t.Errorf("vision = %v, want false from the refusal", s.Vision)
	}
	if s.Reasoning == nil || !*s.Reasoning || s.ThinkingLevels == nil ||
		!slices.Equal(*s.ThinkingLevels, []string{"low", "medium", "high"}) {
		t.Errorf("reasoning/levels = %v/%v", s.Reasoning, s.ThinkingLevels)
	}
	if s.MaxOutputTokens == nil || *s.MaxOutputTokens != 8192 {
		t.Errorf("max_output_tokens = %v, want 8192", s.MaxOutputTokens)
	}
	if s.ResponsesAPI == nil || *s.ResponsesAPI {
		t.Errorf("responses_api = %v, want false from the 404", s.ResponsesAPI)
	}
	// The name rule already sends max_tokens, sampling params were accepted,
	// and discovery owns the context window. context_editing is never probed
	// (issue #152): no check can set it.
	if s.OutputLimitField != "" || s.SamplingParams != nil || s.ContextWindow != nil || s.MaxInputTokens != nil || s.HostedTools != nil || s.ContextEditing != nil {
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

// A server that bounds output by the context answers in two streamed requests,
// with no search.
func TestContextBoundIsNotAnOutputCap(t *testing.T) {
	f := &fakeServer{ctx: 32768, promptTokens: 10, anyEffort: true}
	p, _ := setup(t, f, "")
	r := probeOne(t, p)
	if s := suggested(r); s.MaxOutputTokens != nil {
		t.Fatalf("max_output_tokens = %d; the limit is the context window less the prompt", *s.MaxOutputTokens)
	}
	// anyEffort: one made-up level, then the oversized budget and the context bound.
	if n := f.streams.Load(); n != 3 {
		t.Errorf("%d streamed requests, want 3", n)
	}
}

// A context so small that its bound is within the baseline's budget skips the
// shortcut; the search result is still the context bound, not a cap.
func TestTinyContextBoundIsNotAnOutputCap(t *testing.T) {
	p, _ := setup(t, &fakeServer{ctx: 80, promptTokens: 10}, "")
	r := probeOne(t, p)
	if c := checkOf(r, "max_output_tokens"); c.Value != nil || c.Unknown || suggested(r).MaxOutputTokens != nil {
		t.Fatalf("max_output_tokens check = %+v; the limit is the context window less the prompt", c)
	}
}

// Checks never ask for more output than the server takes, or a refused budget
// would read as a refused capability.
func TestSmallOutputCapIsNotARefusal(t *testing.T) {
	p, _ := setup(t, &fakeServer{ctx: 32768, outputCap: 512, promptTokens: 10}, "")
	r := probeOne(t, p)
	s := suggested(r)
	if s.Tools == nil || !*s.Tools || s.StructuredOutputs == nil || !*s.StructuredOutputs || s.Reasoning == nil || !*s.Reasoning {
		t.Errorf("tools/structured_outputs/reasoning = %v/%v/%v; checks %+v", s.Tools, s.StructuredOutputs, s.Reasoning, r.Checks)
	}
	if s.MaxOutputTokens == nil || *s.MaxOutputTokens != 512 {
		t.Errorf("max_output_tokens = %v, want 512", s.MaxOutputTokens)
	}
}

func TestMaxCompletionTokensOnlyServer(t *testing.T) {
	p, _ := setup(t, &fakeServer{ctx: 32768, outputCap: 8192, promptTokens: 10, completionOnly: true}, "")
	r := probeOne(t, p)
	s := suggested(r)
	if s.Tools == nil || !*s.Tools || s.MaxOutputTokens == nil || *s.MaxOutputTokens != 8192 {
		t.Errorf("tools/max_output_tokens = %v/%v; checks %+v", s.Tools, s.MaxOutputTokens, r.Checks)
	}
	if s.OutputLimitField != config.OutputLimitMaxCompletionTokens {
		t.Errorf("output_limit_field = %q, want max_completion_tokens against the name rule for qwen-local", s.OutputLimitField)
	}
}

func TestUnvalidatedLevelsStayUnknown(t *testing.T) {
	f := &fakeServer{ctx: 32768, promptTokens: 10, anyEffort: true}
	p, _ := setup(t, f, "")
	r := probeOne(t, p)
	if c := checkOf(r, "thinking_levels"); !c.Unknown || suggested(r).ThinkingLevels != nil {
		t.Fatalf("thinking_levels = %+v from a server that accepts a made-up level", c)
	}
}

func TestTransientLevelFailureLeavesLevelsUnknown(t *testing.T) {
	p, _ := setup(t, &fakeServer{ctx: 32768, promptTokens: 10, failLevel: "high"}, "")
	r := probeOne(t, p)
	if c := checkOf(r, "thinking_levels"); !c.Unknown || suggested(r).ThinkingLevels != nil {
		t.Fatalf("thinking_levels = %+v; a 503 on high must not shrink the set", c)
	}
}

// A stated-empty set survives the probe's value/pick seams as a set value,
// never degrading to unknown: value() renders a declared stated-empty set —
// the typed-nil slice spelling included — as an empty slice, and the suggestion
// fragment carries it through as stated-empty (issue #73, matching the
// SetFields/pick invariant).
func TestStatedEmptyCarriedThroughProbeValueAndPick(t *testing.T) {
	// A declared stated-empty set (pointer to empty, as config validation and
	// discovery produce it) reads as an empty set value, never as unset.
	if declared := value(&config.Capabilities{ThinkingLevels: &[]string{}}, "thinking_levels"); declared == nil {
		t.Fatal("value() on a declared stated-empty set = nil, want an empty set")
	}

	// The typed-nil slice behind a set pointer normalizes the same way: the
	// diff still sees a set value, records the empty set as the change, and
	// pick() carries stated-empty into the suggestion fragment alongside the
	// other observed fields (here, vision).
	var nilSlice []string
	vis := true
	observed := &config.Capabilities{Vision: &vis, ThinkingLevels: &nilSlice}
	notes := &[]string{}
	changes, sug := diff(&catalog.ModelEntry{Capabilities: &config.Capabilities{}}, observed, notes)
	if sug == nil {
		t.Fatalf("no suggestion produced (changes=%+v, notes=%v)", changes, *notes)
	}
	if sug.ThinkingLevels == nil || *sug.ThinkingLevels == nil || len(*sug.ThinkingLevels) != 0 {
		t.Fatalf("suggestion must carry the stated-empty set, got %v", sug.ThinkingLevels)
	}
	var levelChange *Change
	for i := range changes {
		if changes[i].Field == "thinking_levels" {
			levelChange = &changes[i]
		}
	}
	if levelChange == nil {
		t.Fatalf("thinking_levels change missing: %+v", changes)
	}
	if levels, ok := levelChange.Value.([]string); !ok || levels == nil || len(levels) != 0 {
		t.Fatalf("thinking_levels change value = %#v, want an empty set", levelChange.Value)
	}
}

func TestReasoningSeenInTokensOrBareClosingTag(t *testing.T) {
	p, _ := setup(t, &fakeServer{ctx: 32768, promptTokens: 10, reasoning: "tokens"}, "")
	if s := suggested(probeOne(t, p)); s.Reasoning == nil || !*s.Reasoning {
		t.Errorf("reasoning_tokens > 0: reasoning = %v, want true", s.Reasoning)
	}
	p, _ = setup(t, &fakeServer{ctx: 32768, promptTokens: 10, reasoning: "close"}, "")
	r := probeOne(t, p)
	if c := checkOf(r, "reasoning"); !c.Unknown || suggested(r).Reasoning != nil {
		t.Errorf("bare </think>: reasoning check = %+v, want unknown", c)
	}
}

func TestVisionNeedsTheWordRed(t *testing.T) {
	p, _ := setup(t, &fakeServer{ctx: 32768, promptTokens: 10, visionReply: "Sorry, no image was shared."}, "")
	r := probeOne(t, p)
	if c := checkOf(r, "vision"); !c.Unknown || suggested(r).Vision != nil {
		t.Errorf("vision check = %+v, want unknown", c)
	}
}

func TestOKWithoutCompletionIsNotAnAnswer(t *testing.T) {
	p, _ := setup(t, &fakeServer{ctx: 32768, promptTokens: 10, schemaNoChoice: true}, "")
	r := probeOne(t, p)
	if c := checkOf(r, "structured_outputs"); !c.Unknown || suggested(r).StructuredOutputs != nil {
		t.Errorf("structured_outputs check = %+v, want unknown", c)
	}
}

func TestHostedToolsNeverSet(t *testing.T) {
	for _, run := range []bool{false, true} {
		p, _ := setup(t, &fakeServer{ctx: 32768, promptTokens: 10, responses: true, webSearch: run}, "")
		r := probeOne(t, p)
		s := suggested(r)
		if s.ResponsesAPI == nil || !*s.ResponsesAPI {
			t.Errorf("web_search %v: responses_api = %v, want true", run, s.ResponsesAPI)
		}
		if c := checkOf(r, "hosted_tools"); !c.Unknown || s.HostedTools != nil {
			t.Errorf("web_search %v: hosted_tools = %v, check %+v; one tool cannot set a closed list", run, s.HostedTools, c)
		}
		// context_editing is never probed on either wire (issue #152).
		if s.ContextEditing != nil {
			t.Errorf("web_search %v: context_editing = %v; the probe must never set it", run, *s.ContextEditing)
		}
	}
}

func TestDeclaredValuesTheServerContradicts(t *testing.T) {
	p, _ := setup(t, &fakeServer{ctx: 32768, promptTokens: 10, vision: true}, `
    models:
      qwen-local:
        capabilities: { tools: false, vision: true, sampling_params: false, output_limit_field: max_completion_tokens }`)
	r := probeOne(t, p)

	changes := map[string]Change{}
	for _, c := range r.Changes {
		changes[c.Field] = c
	}
	if _, ok := changes["vision"]; ok {
		t.Errorf("vision: the probe agrees with the config, so nothing changes")
	}
	want := map[string][2]any{
		"tools":              {false, true},
		"sampling_params":    {false, true},
		"output_limit_field": {"max_completion_tokens", "max_tokens"},
	}
	for f, w := range want {
		c, ok := changes[f]
		if !ok || c.Source != string(config.SourceModelConfig) || c.Current != w[0] || c.Value != w[1] {
			t.Errorf("%s change = %+v, want model_config %v -> %v", f, c, w[0], w[1])
		}
	}
}

func TestInterruptedProbeReportsNoChanges(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	var n atomic.Int32
	f := &fakeServer{ctx: 32768, promptTokens: 10}
	f.onChat = func() {
		if n.Add(1) == 4 {
			cancel()
		}
	}
	p, _ := setup(t, f, "")
	r := p.Probe(ctx, target(t, p))
	if !strings.HasPrefix(r.Error, "interrupted") || r.Changes != nil || r.Suggested != nil {
		t.Fatalf("report = error %q, changes %v", r.Error, r.Changes)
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
	got, err := p.Targets([]string{"vllm[box]/qwen-local", "vllm[box]/qwen-local"})
	if err != nil || len(got) != 1 {
		t.Errorf("named twice: %v, %v; want one target", got, err)
	}
}

func TestKeyQuoting(t *testing.T) {
	for in, want := range map[string]string{
		"qwen3.8-27b":   "qwen3.8-27b",
		"Qwen/Qwen3-8B": "Qwen/Qwen3-8B",
		"vllm[box]":     `"vllm[box]"`,
		"":              `""`,
		"-x":            `"-x"`,
		"?x":            `"?x"`,
		"true":          `"true"`,
		"No":            `"No"`,
		"null":          `"null"`,
		"~":             `"~"`,
		"8":             `"8"`,
		"qwen:7b":       `"qwen:7b"`,
	} {
		if got := key(in); got != want {
			t.Errorf("key(%q) = %s, want %s", in, got, want)
		}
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

// DefaultTarget must be true for both the canonical "llama.cpp" engine string
// and the legacy "llamacpp" spelling, after a full config.Load.
func TestDefaultTargetEngineSpellings(t *testing.T) {
	for _, engine := range []string{"llama.cpp", "llamacpp", "LLAMA.CPP", " llamacpp "} {
		raw := "version: 2\nserver:\n  allow_anonymous: true\nproviders:\n  llamacpp[box]:\n    local: true\n    endpoint:\n      engine: " + engine + "\n      base_url: http://127.0.0.1:8080\n"
		cfg, err := config.Load([]byte(raw), config.LoadOptions{})
		if err != nil {
			t.Fatalf("engine %q: load: %v", engine, err)
		}
		p := cfg.Providers["llamacpp[box]"]
		if !DefaultTarget(p) {
			t.Errorf("engine %q: DefaultTarget = false, want true", engine)
		}
	}
	// A generic server without an engine is not a default target.
	raw := "version: 2\nserver:\n  allow_anonymous: true\nproviders:\n  generic:\n    local: true\n    endpoint:\n      base_url: http://127.0.0.1:8080\n"
	cfg, err := config.Load([]byte(raw), config.LoadOptions{})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	if DefaultTarget(cfg.Providers["generic"]) {
		t.Error("generic provider without engine: DefaultTarget = true, want false")
	}
}
