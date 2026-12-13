package proxy

import (
	"context"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/mwpastore/marv/internal/catalog"
	"github.com/mwpastore/marv/internal/config"
	"github.com/mwpastore/marv/internal/dialect"
	"github.com/mwpastore/marv/internal/router"
	"github.com/mwpastore/marv/internal/telemetry"
)

// Issue #102: Gemini answers a tool-call history that lacks thought signatures
// with 400. marv adds the documented placeholder for a Gemini upstream, on
// translated requests and on same-dialect passthrough, and nowhere else.
func TestGeminiThoughtSignaturePlaceholder(t *testing.T) {
	var mu sync.Mutex
	lastBody := map[string]string{}
	upstream := func(name string) *httptest.Server {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if strings.HasSuffix(r.URL.Path, "/v1/models") {
				w.Write([]byte(`{"data":[{"id":"models/gemini-4-neon"},{"id":"plain-model"}]}`))
				return
			}
			if r.URL.Path == "/v1beta/models" {
				w.Write([]byte(`{"models":[]}`))
				return
			}
			if !strings.HasSuffix(r.URL.Path, "/chat/completions") {
				// Like Gemini, no Responses API: marv retries as Chat Completions.
				http.NotFound(w, r)
				return
			}
			b, _ := io.ReadAll(r.Body)
			mu.Lock()
			lastBody[name] = r.URL.Path + " " + string(b)
			mu.Unlock()
			w.Header().Set("Content-Type", "application/json")
			w.Write([]byte(`{"id":"c","object":"chat.completion","created":1,"model":"m",
				"choices":[{"index":0,"message":{"role":"assistant","content":"18C and sunny."},"finish_reason":"stop"}],
				"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}`))
		}))
		t.Cleanup(srv.Close)
		return srv
	}
	gemini, plain := upstream("gemini"), upstream("plain")

	cfg, err := config.Load([]byte(`
version: 2
server:
  allow_anonymous: true
providers:
  google:
    endpoint:
      engine: gemini
      base_url: `+gemini.URL+`/v1beta/openai
    keys: ["g-key"]
    passthrough: ["gemini-4-neon"]
  plain:
    endpoint:
      base_url: `+plain.URL+`
    keys: ["p-key"]
    passthrough: ["plain-model"]
`), config.LoadOptions{})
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
	srv := httptest.NewServer(New(rt, cat, telemetry.New(cfg.Telemetry, nil)).DataHandler())
	defer srv.Close()

	post := func(path, body string) string {
		t.Helper()
		resp, err := http.Post(srv.URL+path, "application/json", strings.NewReader(body))
		if err != nil {
			t.Fatalf("post %s: %v", path, err)
		}
		out, _ := io.ReadAll(resp.Body)
		resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("%s: expected 200, got %d: %s", path, resp.StatusCode, out)
		}
		return string(out)
	}
	sent := func(name string) string {
		mu.Lock()
		defer mu.Unlock()
		return lastBody[name]
	}
	placeholder := `"thought_signature":"` + dialect.GeminiSkipThoughtSignature + `"`

	anthropicHistory := func(model string) string {
		return `{"model":"` + model + `","max_tokens":100,
		"tools":[{"name":"get_weather","input_schema":{"type":"object","properties":{"city":{"type":"string"}}}}],
		"messages":[
			{"role":"user","content":"weather in Paris?"},
			{"role":"assistant","content":[{"type":"tool_use","id":"call_1","name":"get_weather","input":{"city":"Paris"}}]},
			{"role":"user","content":[{"type":"tool_result","tool_use_id":"call_1","content":"18C"}]}]}`
	}
	openAIHistory := func(model, extra string) string {
		return `{"model":"` + model + `","messages":[
			{"role":"user","content":"weather in Paris?"},
			{"role":"assistant","tool_calls":[{"id":"call_1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}` + extra + `}]},
			{"role":"tool","tool_call_id":"call_1","content":"18C"}]}`
	}

	// Translated from the Anthropic dialect: the tool_use block has nowhere to carry a signature.
	post("/v1/messages", anthropicHistory("google/gemini-4-neon"))
	if got := sent("gemini"); !strings.HasPrefix(got, "/v1beta/openai/v1/chat/completions ") || !strings.Contains(got, placeholder) || !strings.Contains(got, `"model":"gemini-4-neon"`) {
		t.Fatalf("translated request should carry the placeholder and the bare model ID, got %s", got)
	}

	// Translated from the Responses API.
	post("/v1/responses", `{"model":"google/gemini-4-neon","input":[
		{"role":"user","content":"weather in Paris?"},
		{"type":"function_call","call_id":"call_1","name":"get_weather","arguments":"{\"city\":\"Paris\"}"},
		{"type":"function_call_output","call_id":"call_1","output":"18C"}]}`)
	if got := sent("gemini"); !strings.Contains(got, "/chat/completions ") || !strings.Contains(got, placeholder) {
		t.Fatalf("translated Responses request should carry the placeholder, got %s", got)
	}

	// Passthrough from a client that dropped extra_content.
	post("/v1/chat/completions", openAIHistory("google/gemini-4-neon", ""))
	if got := sent("gemini"); !strings.Contains(got, placeholder) {
		t.Fatalf("passthrough request without a signature should carry the placeholder, got %s", got)
	}

	// Passthrough from a client that kept the real signature: left alone.
	post("/v1/chat/completions", openAIHistory("google/gemini-4-neon", `,"extra_content":{"google":{"thought_signature":"REAL"}}`))
	if got := sent("gemini"); !strings.Contains(got, `"thought_signature":"REAL"`) || strings.Contains(got, dialect.GeminiSkipThoughtSignature) {
		t.Fatalf("a real signature must be passed through untouched, got %s", got)
	}

	// Any other provider never sees the placeholder, translated or not.
	post("/v1/chat/completions", openAIHistory("plain/plain-model", ""))
	if got := sent("plain"); strings.Contains(got, "thought_signature") {
		t.Fatalf("a non-Gemini provider must not get a thought signature, got %s", got)
	}
	post("/v1/messages", anthropicHistory("plain/plain-model"))
	if got := sent("plain"); strings.Contains(got, "thought_signature") {
		t.Fatalf("a non-Gemini provider must not get a thought signature, got %s", got)
	}
}

// Issue #112: the OpenAI fields Gemini's compat layer 400s on as unknown (live
// probe, 2026-12-13) are dropped from every gemini-bound chat-completions body
// (passthrough and translated) and from nowhere else.
func TestGeminiRequestFieldScrub(t *testing.T) {
	var mu sync.Mutex
	lastBody := map[string]string{}
	upstream := func(name string) *httptest.Server {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if strings.HasSuffix(r.URL.Path, "/v1/models") {
				w.Write([]byte(`{"data":[{"id":"models/gemini-4-neon"},{"id":"plain-model"}]}`))
				return
			}
			if r.URL.Path == "/v1beta/models" {
				w.Write([]byte(`{"models":[]}`))
				return
			}
			if !strings.HasSuffix(r.URL.Path, "/chat/completions") {
				http.NotFound(w, r)
				return
			}
			b, _ := io.ReadAll(r.Body)
			mu.Lock()
			lastBody[name] = r.URL.Path + " " + string(b)
			mu.Unlock()
			w.Header().Set("Content-Type", "application/json")
			w.Write([]byte(`{"id":"c","object":"chat.completion","created":1,"model":"m",
				"choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],
				"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}`))
		}))
		t.Cleanup(srv.Close)
		return srv
	}
	gemini, plain := upstream("gemini"), upstream("plain")

	cfg, err := config.Load([]byte(`
version: 2
server:
  allow_anonymous: true
providers:
  google:
    endpoint:
      engine: gemini
      base_url: `+gemini.URL+`/v1beta/openai
    keys: ["g-key"]
    passthrough: ["gemini-4-neon"]
  plain:
    endpoint:
      base_url: `+plain.URL+`
    keys: ["p-key"]
    passthrough: ["plain-model"]
`), config.LoadOptions{})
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
	logs := &debugCapture{}
	s := New(rt, cat, telemetry.New(cfg.Telemetry, nil))
	s.logger = slog.New(logs)
	srv := httptest.NewServer(s.DataHandler())
	defer srv.Close()

	post := func(path, body string) string {
		t.Helper()
		resp, err := http.Post(srv.URL+path, "application/json", strings.NewReader(body))
		if err != nil {
			t.Fatalf("post %s: %v", path, err)
		}
		out, _ := io.ReadAll(resp.Body)
		resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("%s: expected 200, got %d: %s", path, resp.StatusCode, out)
		}
		return string(out)
	}
	sent := func(name string) string {
		mu.Lock()
		defer mu.Unlock()
		return lastBody[name]
	}
	dirty := `{"model":"google/gemini-4-neon","messages":[{"role":"user","content":"hi"}],
		"store":false,"logprobs":true,"top_logprobs":3,"seed":42,"frequency_penalty":0.5,
		"logit_bias":{"1":2},"prediction":{"type":"content"},"functions":[{"name":"f"}],
		"function_call":"auto","prompt_cache_key":"pk",
		"presence_penalty":0.5,"parallel_tool_calls":true,"temperature":0.7,"stream":false}`

	droppedFields := []string{"store", "logprobs", "top_logprobs", "seed", "frequency_penalty",
		"logit_bias", "prediction", "functions", "function_call", "prompt_cache_key"}

	// Same-dialect passthrough: the ten are gone, the safe fields survive —
	// presence_penalty and parallel_tool_calls included (live probe: known fields,
	// accepted or model-gated, never scrubbed).
	post("/v1/chat/completions", dirty)
	got := sent("gemini")
	for _, f := range droppedFields {
		if strings.Contains(got, `"`+f+`"`) {
			t.Fatalf("gemini passthrough should drop %q, got %s", f, got)
		}
	}
	for _, keep := range []string{`"temperature":0.7`, `"stream":false`, `"messages":[{"role":"user","content":"hi"}]`, `"model":"gemini-4-neon"`,
		`"presence_penalty":0.5`, `"parallel_tool_calls":true`} {
		if !strings.Contains(got, keep) {
			t.Fatalf("gemini passthrough should keep %s, got %s", keep, got)
		}
	}

	// Positive control for the debug capture itself: the passthrough POST above
	// performed a real drop, so its drop message must already be captured. If it
	// is not, the negative check below could stay green while verifying nothing
	// (a reworded log message or a regressed capture level filter).
	if !slices.Contains(logs.messages(), geminiScrubDropLogMsg) {
		t.Fatalf("the scrub's drop message %q should be captured from the passthrough POST, got %q", geminiScrubDropLogMsg, logs.messages())
	}

	// Translated from the Responses API: since issue #115 the translator itself
	// omits prompt_cache_key toward a gemini-engine target (the proxy sets
	// RequestOptions.RejectsPromptCacheKey from Endpoint.Engine at the call
	// site), so the field never reaches the scrub — the scrub stays as defense
	// in depth for client-forwarded bodies. The debug-log assertion below is
	// what pins the call-site wiring: the field is the only gemini-rejected
	// field the translator can synthesize, so a correct translation produces no
	// "dropped gemini-rejected request fields" log at all, while a mis-threaded
	// fact (translator emits, scrub drops) would log one. The translator's
	// parallel_tool_calls (emitted when the request declares tools AND
	// parallel_tool_calls) SURVIVES translation: the live probe showed Gemini
	// accepts it.
	logs.reset()
	post("/v1/responses", `{"model":"google/gemini-4-neon","input":[{"role":"user","content":"weather?"}],
		"tools":[{"type":"function","name":"get_weather","parameters":{"type":"object"}}],
		"parallel_tool_calls":true,"prompt_cache_key":"pk"}`)
	got = sent("gemini")
	if strings.Contains(got, `"prompt_cache_key"`) {
		t.Fatalf("translated responses request should not carry prompt_cache_key, got %s", got)
	}
	for _, msg := range logs.messages() {
		if msg == geminiScrubDropLogMsg {
			t.Fatal("the gemini scrub dropped a field on a translated responses request: the translator must not emit prompt_cache_key toward gemini in the first place (issue #115)")
		}
	}
	if !strings.Contains(got, `"parallel_tool_calls":true`) {
		t.Fatalf("translated responses request should keep parallel_tool_calls (Gemini accepts it), got %s", got)
	}
	if !strings.Contains(got, `"tools":[`) || !strings.Contains(got, `"messages":[`) {
		t.Fatalf("translated responses request should keep tools and messages, got %s", got)
	}

	// Positive control for the prompt_cache_key pin above: the SAME Responses
	// request to a non-gemini provider must arrive with marv-synthesized
	// prompt_cache_key INTACT — otherwise the absence assertion above could pass
	// because the translator never emitted the field at all.
	post("/v1/responses", `{"model":"plain/plain-model","input":[{"role":"user","content":"weather?"}],
		"tools":[{"type":"function","name":"get_weather","parameters":{"type":"object"}}],
		"parallel_tool_calls":true,"prompt_cache_key":"pk"}`)
	got = sent("plain")
	if !strings.Contains(got, `"prompt_cache_key":"pk"`) {
		t.Fatalf("non-gemini translated request should keep marv-synthesized prompt_cache_key, got %s", got)
	}
	if !strings.Contains(got, `"parallel_tool_calls":true`) {
		t.Fatalf("non-gemini translated request should keep parallel_tool_calls, got %s", got)
	}

	// Scrub and thought-signature hook compose: a dirty body with an unsigned
	// assistant tool call still gets the placeholder, with the drop-fields gone.
	post("/v1/chat/completions", `{"model":"google/gemini-4-neon","seed":42,"messages":[
		{"role":"user","content":"weather in Paris?"},
		{"role":"assistant","tool_calls":[{"id":"call_1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}}]},
		{"role":"tool","tool_call_id":"call_1","content":"18C"}]}`)
	got = sent("gemini")
	if !strings.Contains(got, `"thought_signature":"`+dialect.GeminiSkipThoughtSignature+`"`) {
		t.Fatalf("scrubbed body should still carry the thought-signature placeholder, got %s", got)
	}
	if strings.Contains(got, `"seed"`) {
		t.Fatalf("scrubbed body should drop seed, got %s", got)
	}

	// A non-gemini provider keeps every field: passthrough is untouched.
	post("/v1/chat/completions", strings.Replace(dirty, "google/gemini-4-neon", "plain/plain-model", 1))
	got = sent("plain")
	for _, f := range append(droppedFields, "presence_penalty", "parallel_tool_calls") {
		if !strings.Contains(got, `"`+f+`"`) {
			t.Fatalf("non-gemini provider must keep %q, got %s", f, got)
		}
	}
}

// debugCapture is a slog.Handler keeping every record's message at Debug level
// and above. Unlike captureHandler in count_tokens_test.go (Warn and above), it
// lets a test observe the proxy's debug logs — e.g. the gemini scrub's
// "dropped gemini-rejected request fields", whose presence means a
// gemini-rejected field reached the choke point instead of being suppressed at
// its source (issue #115).
type debugCapture struct {
	mu   sync.Mutex
	msgs []string
}

func (c *debugCapture) Enabled(_ context.Context, l slog.Level) bool { return l >= slog.LevelDebug }
func (c *debugCapture) WithAttrs([]slog.Attr) slog.Handler           { return c }
func (c *debugCapture) WithGroup(string) slog.Handler                { return c }
func (c *debugCapture) Handle(_ context.Context, r slog.Record) error {
	c.mu.Lock()
	c.msgs = append(c.msgs, r.Message)
	c.mu.Unlock()
	return nil
}

func (c *debugCapture) reset() {
	c.mu.Lock()
	c.msgs = nil
	c.mu.Unlock()
}

func (c *debugCapture) messages() []string {
	c.mu.Lock()
	defer c.mu.Unlock()
	return append([]string(nil), c.msgs...)
}
