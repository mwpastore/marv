package proxy

import (
	"context"
	"io"
	"net/http"
	"net/http/httptest"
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

// Issue #112: the six OpenAI fields Gemini's compat layer 400s on as unknown
// are dropped from every gemini-bound chat-completions body (passthrough and
// translated) and from nowhere else.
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
	dirty := `{"model":"google/gemini-4-neon","messages":[{"role":"user","content":"hi"}],
		"store":false,"logprobs":true,"seed":42,"presence_penalty":0.5,"frequency_penalty":0.5,
		"parallel_tool_calls":true,"temperature":0.7,"stream":false}`

	// Same-dialect passthrough: the six are gone, the safe fields survive.
	post("/v1/chat/completions", dirty)
	got := sent("gemini")
	for _, f := range []string{"store", "logprobs", "seed", "presence_penalty", "frequency_penalty", "parallel_tool_calls"} {
		if strings.Contains(got, `"`+f+`"`) {
			t.Fatalf("gemini passthrough should drop %q, got %s", f, got)
		}
	}
	for _, keep := range []string{`"temperature":0.7`, `"stream":false`, `"messages":[{"role":"user","content":"hi"}]`, `"model":"gemini-4-neon"`} {
		if !strings.Contains(got, keep) {
			t.Fatalf("gemini passthrough should keep %s, got %s", keep, got)
		}
	}

	// Translated from the Responses API: the translator emits parallel_tool_calls
	// when the request declares tools AND parallel_tool_calls (responses.go); the
	// scrub must strip it before egress. `store` is not asserted absent: the
	// translator never emits it toward chat (store: true is untranslatable).
	post("/v1/responses", `{"model":"google/gemini-4-neon","input":[{"role":"user","content":"weather?"}],
		"tools":[{"type":"function","name":"get_weather","parameters":{"type":"object"}}],
		"parallel_tool_calls":true}`)
	got = sent("gemini")
	if strings.Contains(got, `"parallel_tool_calls"`) {
		t.Fatalf("translated responses request should drop parallel_tool_calls, got %s", got)
	}
	if !strings.Contains(got, `"tools":[`) || !strings.Contains(got, `"messages":[`) {
		t.Fatalf("translated responses request should keep tools and messages, got %s", got)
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
	for _, f := range []string{"store", "logprobs", "seed", "presence_penalty", "frequency_penalty", "parallel_tool_calls"} {
		if !strings.Contains(got, `"`+f+`"`) {
			t.Fatalf("non-gemini provider must keep %q, got %s", f, got)
		}
	}
}
