package probe

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/mwpastore/marv/internal/catalog"
	"github.com/mwpastore/marv/internal/config"
)

// fakeAnthropicServer is an Anthropic-wire server whose thinking and sampling
// acceptance each test shapes. It records the wire conventions it saw.
type fakeAnthropicServer struct {
	model      string
	adaptiveOK bool // accepts thinking {type: adaptive}
	manualOK   bool // accepts thinking {type: enabled, budget_tokens}
	tempOK     bool // accepts non-default temperature
	topPOK     bool // accepts non-default top_p

	mu           sync.Mutex
	sawVersion   string   // anthropic-version of the last request
	sawAPIKey    string   // x-api-key of the last request
	sawAuth      string   // Authorization of the last request
	sawPaths     []string // request paths, in order
	sawModels    []string // model fields, in order
	sawStreams   int      // streamed requests
	badBody      bool     // answers 200 with an error envelope and no content
	failSampling int      // answers sampling-parameter requests with this status
	badSampling  bool     // answers sampling-parameter requests 200 with an error envelope
}

func (f *fakeAnthropicServer) handler(t *testing.T) http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /v1/models", func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewEncoder(w).Encode(map[string]any{"data": []any{map[string]any{"id": f.model}}})
	})
	mux.HandleFunc("POST /v1/messages", func(w http.ResponseWriter, r *http.Request) {
		key := r.Header.Get("x-api-key")
		f.mu.Lock()
		f.sawVersion = r.Header.Get("anthropic-version")
		f.sawAPIKey = key
		f.sawAuth = r.Header.Get("Authorization")
		f.sawPaths = append(f.sawPaths, r.URL.Path)
		f.mu.Unlock()
		if key != "ak" {
			http.Error(w, `{"type":"error","error":{"message":"unauthorized"}}`, http.StatusUnauthorized)
			return
		}
		var req map[string]any
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			t.Errorf("decode: %v", err)
		}
		f.mu.Lock()
		m, _ := req["model"].(string)
		f.sawModels = append(f.sawModels, m)
		if req["stream"] == true {
			f.sawStreams++
		}
		f.mu.Unlock()
		if m != f.model {
			http.Error(w, `{"type":"error","error":{"message":"model not found"}}`, http.StatusBadRequest)
			return
		}
		bad := func(msg string) {
			w.WriteHeader(http.StatusBadRequest)
			_ = json.NewEncoder(w).Encode(map[string]any{"type": "error", "error": map[string]any{"message": msg}})
		}
		if th, ok := req["thinking"].(map[string]any); ok {
			switch th["type"] {
			case "adaptive":
				if !f.adaptiveOK {
					bad("Adaptive thinking is not supported on this model")
					return
				}
			case "enabled":
				if !f.manualOK {
					bad("Thinking budgets are deprecated on this model; use adaptive thinking")
					return
				}
			}
		}
		if f.failSampling != 0 && (req["temperature"] != nil || req["top_p"] != nil) {
			http.Error(w, `{"type":"error","error":{"message":"busy"}}`, f.failSampling)
			return
		}
		if temp, ok := req["temperature"].(float64); ok && temp != 1 && !f.tempOK {
			bad("temperature is not supported on this model")
			return
		}
		if topP, ok := req["top_p"].(float64); ok && topP != 1 && !f.topPOK {
			bad("top_p is not supported on this model")
			return
		}
		if req["stream"] == true {
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = w.Write([]byte("event: message_stop\ndata: {}\n\n"))
			return
		}
		if f.badSampling && (req["temperature"] != nil || req["top_p"] != nil) {
			_, _ = w.Write([]byte(`{"error":{"message":"upstream provider error"}}`))
			return
		}
		if f.badBody {
			_, _ = w.Write([]byte(`{"error":{"message":"upstream provider error"}}`))
			return
		}
		_ = json.NewEncoder(w).Encode(map[string]any{
			"content":     []any{map[string]any{"type": "text", "text": "ok"}},
			"stop_reason": "end_turn",
			"usage":       map[string]any{"input_tokens": 10, "output_tokens": 2},
		})
	})
	return mux
}

func setupAnthropic(t *testing.T, f *fakeAnthropicServer, models string) (*Prober, *catalog.Catalog) {
	t.Helper()
	srv := httptest.NewServer(f.handler(t))
	t.Cleanup(srv.Close)
	raw := `
version: 2
server: { allow_anonymous: true }
providers:
  "anthropic-test":
    endpoint: { dialects: [anthropic], base_url: ` + srv.URL + ` }
    keys: ["ak"]
    discover: true
    passthrough: ["*"]
` + models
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

func probeAnthropicOne(t *testing.T, p *Prober, id string) *Report {
	t.Helper()
	targets, err := p.Targets([]string{id})
	if err != nil || len(targets) != 1 {
		t.Fatalf("targets = %v, %v; want one target %s", targets, err, id)
	}
	r := p.Probe(context.Background(), targets[0])
	if r.Error != "" {
		t.Fatalf("probe error: %s", r.Error)
	}
	return r
}

// An Anthropic-dialect provider is probeable, and probes on the Anthropic wire:
// /v1/messages with the provider's key style and the protocol version, carrying
// the upstream model name.
func TestAnthropicProviderProbedOnAnthropicWire(t *testing.T) {
	f := &fakeAnthropicServer{model: "claude-opus-4-5", adaptiveOK: false, manualOK: true, tempOK: true, topPOK: true}
	p, _ := setupAnthropic(t, f, "")
	r := probeAnthropicOne(t, p, "anthropic-test/claude-opus-4-5")

	if r.Provider != "anthropic-test" || r.UpstreamID != "claude-opus-4-5" {
		t.Fatalf("report = %+v", r)
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.sawVersion != "2023-06-01" {
		t.Errorf("anthropic-version = %q, want 2023-06-01", f.sawVersion)
	}
	if f.sawAPIKey != "ak" {
		t.Errorf("x-api-key = %q, want the provider key", f.sawAPIKey)
	}
	if f.sawAuth != "" {
		t.Errorf("Authorization = %q; an Anthropic-primary provider is spoken to with x-api-key only", f.sawAuth)
	}
	for _, path := range f.sawPaths {
		if path != "/v1/messages" {
			t.Errorf("path = %q, want /v1/messages", path)
		}
	}
	for _, m := range f.sawModels {
		if m != "claude-opus-4-5" {
			t.Errorf("model = %q, want the upstream ID", m)
		}
	}
	// Only the two thinking-form probes stream and hang up; the baseline and the
	// two sampling requests are full ones, so a 200 without content is no answer.
	if f.sawStreams != 2 {
		t.Errorf("%d streamed requests, want exactly 2 (the two thinking forms)", f.sawStreams)
	}
	// hosted_tools is never probed, on either wire.
	if c := checkOf(r, "hosted_tools"); c.Field != "" {
		t.Errorf("hosted_tools check = %+v; the Anthropic wire must not probe it", c)
	}
	// context_editing is never probed either (issue #152): discovery reads it
	// from the Models API, and no probe check can set it.
	if c := checkOf(r, "context_editing"); c.Field != "" {
		t.Errorf("context_editing check = %+v; the Anthropic wire must not probe it", c)
	}
}

// The rule right: claude-opus-4-5 takes manual thinking and sampling params,
// which is what the name rules send, so nothing is declared.
func TestAnthropicRuleRight(t *testing.T) {
	p, _ := setupAnthropic(t, &fakeAnthropicServer{model: "claude-opus-4-5", manualOK: true, tempOK: true, topPOK: true}, "")
	r := probeAnthropicOne(t, p, "anthropic-test/claude-opus-4-5")

	c := checkOf(r, "thinking_form")
	if c.Value != config.ThinkingFormManual || c.Unknown || !strings.Contains(c.Observed, "as the name rule assumes") {
		t.Errorf("thinking_form check = %+v", c)
	}
	if c := checkOf(r, "sampling_params"); c.Value != nil || c.Unknown || !strings.Contains(c.Observed, "accepted") {
		t.Errorf("sampling_params check = %+v", c)
	}
	if r.Changes != nil || r.Suggested != nil {
		t.Errorf("changes = %v, suggested = %+v; the rule agrees, so nothing is declared", r.Changes, r.Suggested)
	}
}

// The rule wrong on thinking: the endpoint takes adaptive thinking where the
// name rule for claude-opus-4-5 sends a manual budget, so the report says the
// rule would send the other form and declares adaptive.
func TestAnthropicThinkingDisagreement(t *testing.T) {
	p, _ := setupAnthropic(t, &fakeAnthropicServer{model: "claude-opus-4-5", adaptiveOK: true, manualOK: false, tempOK: true, topPOK: true}, "")
	r := probeAnthropicOne(t, p, "anthropic-test/claude-opus-4-5")

	c := checkOf(r, "thinking_form")
	if c.Value != config.ThinkingFormAdaptive || c.Unknown {
		t.Fatalf("thinking_form check = %+v", c)
	}
	if !strings.Contains(c.Observed, "the name rule would send manual") {
		t.Errorf("thinking_form observed = %q; want the disagreement text", c.Observed)
	}
	s := suggested(r)
	if s.ThinkingForm != config.ThinkingFormAdaptive {
		t.Errorf("suggested thinking_form = %q, want adaptive", s.ThinkingForm)
	}
}

// The rule wrong the other way: claude-opus-4-7's rule sends adaptive thinking
// and drops sampling params; an endpoint taking both forms and both parameters
// disagrees with each rule in turn.
func TestAnthropicSamplingDisagreement(t *testing.T) {
	p, _ := setupAnthropic(t, &fakeAnthropicServer{model: "claude-opus-4-7", adaptiveOK: true, manualOK: false, tempOK: true, topPOK: true}, "")
	r := probeAnthropicOne(t, p, "anthropic-test/claude-opus-4-7")

	c := checkOf(r, "thinking_form")
	if c.Value != config.ThinkingFormAdaptive || c.Unknown || !strings.Contains(c.Observed, "as the name rule assumes") {
		t.Errorf("thinking_form check = %+v; adaptive is what the rule sends for 4.7", c)
	}
	c = checkOf(r, "sampling_params")
	if c.Value != true || c.Unknown || !strings.Contains(c.Observed, "the name rule would drop them") {
		t.Errorf("sampling_params check = %+v", c)
	}
	if s := suggested(r); s.SamplingParams == nil || !*s.SamplingParams {
		t.Errorf("suggested sampling_params = %v, want true", s.SamplingParams)
	}
}

// A server refusing what the rule keeps disagrees too: sampling_params false is
// declared for a model whose rule sends the parameters.
func TestAnthropicSamplingRefusedAgainstRule(t *testing.T) {
	p, _ := setupAnthropic(t, &fakeAnthropicServer{model: "claude-opus-4-5", manualOK: true, tempOK: false, topPOK: true}, "")
	r := probeAnthropicOne(t, p, "anthropic-test/claude-opus-4-5")

	c := checkOf(r, "sampling_params")
	if c.Value != false || c.Unknown || !strings.Contains(c.Observed, "the name rule would send temperature and top_p") {
		t.Errorf("sampling_params check = %+v", c)
	}
	if s := suggested(r); s.SamplingParams == nil || *s.SamplingParams {
		t.Errorf("suggested sampling_params = %v, want false", s.SamplingParams)
	}
}

// A server taking both thinking forms rules neither out, so thinking_form stays
// unknown and nothing is declared.
func TestAnthropicBothThinkingFormsUnknown(t *testing.T) {
	p, _ := setupAnthropic(t, &fakeAnthropicServer{model: "claude-opus-4-5", adaptiveOK: true, manualOK: true, tempOK: true, topPOK: true}, "")
	r := probeAnthropicOne(t, p, "anthropic-test/claude-opus-4-5")

	c := checkOf(r, "thinking_form")
	if !c.Unknown || c.Value != nil {
		t.Errorf("thinking_form check = %+v, want unknown", c)
	}
	if r.Changes != nil {
		t.Errorf("changes = %v; an unknown value declares nothing", r.Changes)
	}
}

// A declared thinking_form the endpoint contradicts is overridden, as on the
// OpenAI wire.
func TestAnthropicDeclaredThinkingFormContradicted(t *testing.T) {
	p, _ := setupAnthropic(t, &fakeAnthropicServer{model: "claude-opus-4-5", adaptiveOK: false, manualOK: true, tempOK: true, topPOK: true}, `
    models:
      claude-opus-4-5:
        capabilities: { thinking_form: adaptive }`)
	r := probeAnthropicOne(t, p, "anthropic-test/claude-opus-4-5")

	// The rule (manual) and the endpoint agree; the declaration disagrees, so
	// the observed form overrides it.
	c := checkOf(r, "thinking_form")
	if c.Value != config.ThinkingFormManual || !strings.Contains(c.Observed, "adaptive is declared") {
		t.Errorf("thinking_form check = %+v", c)
	}
	changes := map[string]Change{}
	for _, ch := range r.Changes {
		changes[ch.Field] = ch
	}
	if ch, ok := changes["thinking_form"]; !ok || ch.Value != config.ThinkingFormManual || ch.Current != config.ThinkingFormAdaptive {
		t.Errorf("thinking_form change = %+v, want model_config adaptive -> manual", ch)
	}
}

// A baseline that does not answer stops the probe, and a 200 error envelope is
// not an answer.
func TestAnthropicBaselineFailure(t *testing.T) {
	p, _ := setupAnthropic(t, &fakeAnthropicServer{model: "claude-opus-4-5", badBody: true}, "")
	targets, err := p.Targets([]string{"anthropic-test/claude-opus-4-5"})
	if err != nil || len(targets) != 1 {
		t.Fatalf("targets = %v, %v", targets, err)
	}
	r := p.Probe(context.Background(), targets[0])
	if !strings.Contains(r.Error, "baseline messages request failed") {
		t.Errorf("error = %q; a 200 without content must fail the baseline", r.Error)
	}
	if r.Changes != nil || r.Suggested != nil {
		t.Errorf("changes = %v; a failed baseline declares nothing", r.Changes)
	}
}

// A server refusing top_p alone while taking temperature still refuses the
// sampling parameters, and the report names the one refused.
func TestAnthropicTopPOnlyRefused(t *testing.T) {
	p, _ := setupAnthropic(t, &fakeAnthropicServer{model: "claude-opus-4-5", manualOK: true, tempOK: true, topPOK: false}, "")
	r := probeAnthropicOne(t, p, "anthropic-test/claude-opus-4-5")

	c := checkOf(r, "sampling_params")
	if c.Value != false || c.Unknown || !strings.Contains(c.Observed, "refused top_p:") || strings.Contains(c.Observed, "refused temperature:") {
		t.Errorf("sampling_params check = %+v; want false naming top_p, not temperature", c)
	}
	if s := suggested(r); s.SamplingParams == nil || *s.SamplingParams {
		t.Errorf("suggested sampling_params = %v, want false", s.SamplingParams)
	}
}

// A declared sampling_params:false the endpoint contradicts is overridden, as
// on the OpenAI wire.
func TestAnthropicDeclaredSamplingFalseContradicted(t *testing.T) {
	p, _ := setupAnthropic(t, &fakeAnthropicServer{model: "claude-opus-4-5", manualOK: true, tempOK: true, topPOK: true}, `
    models:
      claude-opus-4-5:
        capabilities: { sampling_params: false }`)
	r := probeAnthropicOne(t, p, "anthropic-test/claude-opus-4-5")

	c := checkOf(r, "sampling_params")
	if c.Value != true || !strings.Contains(c.Observed, "though declared false") {
		t.Errorf("sampling_params check = %+v", c)
	}
	changes := map[string]Change{}
	for _, ch := range r.Changes {
		changes[ch.Field] = ch
	}
	if ch, ok := changes["sampling_params"]; !ok || ch.Value != true || ch.Current != false {
		t.Errorf("sampling_params change = %+v, want model_config false -> true", ch)
	}
}

// A declared sampling_params:true the endpoint contradicts is overridden too:
// claude-opus-4-7's rule drops the parameters, but the declaration sends the
// endpoint a refusal the report must flag.
func TestAnthropicDeclaredSamplingTrueContradicted(t *testing.T) {
	p, _ := setupAnthropic(t, &fakeAnthropicServer{model: "claude-opus-4-7", adaptiveOK: true, manualOK: false, tempOK: false, topPOK: true}, `
    models:
      claude-opus-4-7:
        capabilities: { sampling_params: true }`)
	r := probeAnthropicOne(t, p, "anthropic-test/claude-opus-4-7")

	c := checkOf(r, "sampling_params")
	if c.Value != false || !strings.Contains(c.Observed, "true is declared") {
		t.Errorf("sampling_params check = %+v", c)
	}
	changes := map[string]Change{}
	for _, ch := range r.Changes {
		changes[ch.Field] = ch
	}
	if ch, ok := changes["sampling_params"]; !ok || ch.Value != false || ch.Current != true {
		t.Errorf("sampling_params change = %+v, want model_config true -> false", ch)
	}
}

// A server refusing both thinking forms rules neither in or out, so nothing is
// declared for thinking_form.
func TestAnthropicBothThinkingFormsRefused(t *testing.T) {
	p, _ := setupAnthropic(t, &fakeAnthropicServer{model: "claude-opus-4-5", adaptiveOK: false, manualOK: false, tempOK: true, topPOK: true}, "")
	r := probeAnthropicOne(t, p, "anthropic-test/claude-opus-4-5")

	c := checkOf(r, "thinking_form")
	if !c.Unknown || c.Value != nil {
		t.Errorf("thinking_form check = %+v, want unknown", c)
	}
	if r.Changes != nil || r.Suggested != nil {
		t.Errorf("changes = %v, suggested = %+v; a refusal of both forms declares nothing", r.Changes, r.Suggested)
	}
}

// A sampling request that fails other than by refusal (a 503, not a 4xx) leaves
// sampling_params unknown: the server did not decline the parameter, it was busy.
func TestAnthropicSamplingTransientError(t *testing.T) {
	p, _ := setupAnthropic(t, &fakeAnthropicServer{model: "claude-opus-4-5", manualOK: true, tempOK: true, topPOK: true, failSampling: http.StatusServiceUnavailable}, "")
	r := probeAnthropicOne(t, p, "anthropic-test/claude-opus-4-5")

	c := checkOf(r, "sampling_params")
	if !c.Unknown || c.Value != nil {
		t.Errorf("sampling_params check = %+v, want unknown on a 503", c)
	}
	if s := suggested(r); s.SamplingParams != nil {
		t.Errorf("suggested sampling_params = %v, want nil on a 503", s.SamplingParams)
	}
	// The thinking probes are unaffected and still settle.
	if c := checkOf(r, "thinking_form"); c.Unknown || c.Value != config.ThinkingFormManual {
		t.Errorf("thinking_form check = %+v; a sampling 503 must not disturb it", c)
	}
}

// The name rules follow the entry's known_as hint, not the deployment's
// upstream ID: the wire carries the upstream ID, the disagreement text the
// hinted model (mirroring the OpenAI wire's known_as test). The hint must
// resolve to different rules than the upstream ID for the test to mean
// anything: claude-opus-4-7 sends adaptive thinking and drops sampling
// params, while the unrecognized deploy-7f3a sends manual and keeps them.
func TestAnthropicRuleFollowsKnownAsHint(t *testing.T) {
	f := &fakeAnthropicServer{model: "deploy-7f3a", adaptiveOK: false, manualOK: true, tempOK: true, topPOK: true}
	p, cat := setupAnthropic(t, f, `
    aliases:
      - match: "deploy-7f3a"
        as: "az-deployment"
    models:
      az-deployment:
        known_as: claude-opus-4-7`)
	e, ok := cat.Get("anthropic-test/az-deployment")
	if !ok {
		t.Fatal("entry anthropic-test/az-deployment missing")
	}
	if e.KnownAs != "claude-opus-4-7" || e.UpstreamID != "deploy-7f3a" {
		t.Fatalf("entry = %+v; want UpstreamID deploy-7f3a with hint claude-opus-4-7", e)
	}
	r := probeAnthropicOne(t, p, "anthropic-test/az-deployment")

	f.mu.Lock()
	defer f.mu.Unlock()
	for _, m := range f.sawModels {
		if m != "deploy-7f3a" {
			t.Errorf("model = %q; the wire carries the upstream ID, never the hint", m)
		}
	}
	// The hint's rule (claude-opus-4-7) sends adaptive thinking; the endpoint
	// takes manual only, so the disagreement text names the hinted rule. The
	// unhinted upstream ID would resolve to manual and agree, silently.
	c := checkOf(r, "thinking_form")
	if c.Value != config.ThinkingFormManual || !strings.Contains(c.Observed, "the name rule would send adaptive") {
		t.Errorf("thinking_form check = %+v", c)
	}
	// The hint's rule drops sampling params; the endpoint takes them, so the
	// drop-rule disagreement is reported against the hint too.
	if s := suggested(r); s.SamplingParams == nil || !*s.SamplingParams {
		t.Errorf("suggested sampling_params = %v, want true from the hint's drop rule", s.SamplingParams)
	}
}

// A 200 error envelope on a sampling request is not an acceptance: the probe
// reports sampling_params unknown rather than reading the envelope as a yes.
func TestAnthropicSamplingEnvelopeIsNotAnAcceptance(t *testing.T) {
	p, _ := setupAnthropic(t, &fakeAnthropicServer{model: "claude-opus-4-5", manualOK: true, tempOK: true, topPOK: true, badSampling: true}, "")
	r := probeAnthropicOne(t, p, "anthropic-test/claude-opus-4-5")
	if r.Error != "" {
		t.Fatalf("probe error = %q; the baseline answered, so the probe ran", r.Error)
	}
	c := checkOf(r, "sampling_params")
	if !c.Unknown || c.Value != nil {
		t.Errorf("sampling_params check = %+v, want unknown on a 200 error envelope", c)
	}
	if s := suggested(r); s.SamplingParams != nil {
		t.Errorf("suggested sampling_params = %v, want nil", s.SamplingParams)
	}
}

// Probeable: the two chat wires are probeable, anything else is not.
func TestProbeableDialects(t *testing.T) {
	load := func(t *testing.T, dialects string) *config.ProviderConfig {
		t.Helper()
		cfg, err := config.Load([]byte("version: 2\nserver: { allow_anonymous: true }\nproviders:\n  p:\n    endpoint: { dialects: ["+dialects+"], base_url: https://example.com }\n    keys: [\"k\"]\n"), config.LoadOptions{})
		if err != nil {
			t.Fatalf("load %s: %v", dialects, err)
		}
		return cfg.Providers["p"]
	}
	if why := Probeable(load(t, "openai")); why != "" {
		t.Errorf("openai: %s", why)
	}
	if why := Probeable(load(t, "anthropic")); why != "" {
		t.Errorf("anthropic: %s", why)
	}
	if why := Probeable(load(t, "typesafe")); why == "" || !strings.Contains(why, "typesafe") {
		t.Errorf("typesafe: %q; the TypeSafe wire is not a chat API", why)
	}
	if why := Probeable(nil); why == "" {
		t.Error("nil provider: no reason")
	}
}
