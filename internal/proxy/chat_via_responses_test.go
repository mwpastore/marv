package proxy

import (
	"encoding/json"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

// newChatViaResponsesHarness has a model declared chat_completions: false (only/m, whose
// mock would also answer Chat Completions), one with the same declaration whose server
// lacks /v1/responses (gone/m), and a plain Chat Completions model to fall back to.
func newChatViaResponsesHarness(t *testing.T) (h *countHarness, only, gone, chat *responsesMock) {
	t.Helper()
	only = newResponsesMock(t, "flaky", true) // the mock name that honours fail-*
	gone = newResponsesMock(t, "gone", false)
	chat = newResponsesMock(t, "chat", false)
	for _, m := range []*responsesMock{only, gone, chat} {
		m.serveChat.Store(true)
	}
	provider := func(name string, m *responsesMock, caps string) string {
		return "  " + name + ":\n    endpoint: { base_url: " + m.srv.URL + " }\n    keys: [k]\n    passthrough: [m]\n    default_capabilities: {" + caps + "}\n"
	}
	vm := func(name, target string) string {
		return "      " + name + ": { type: simple, route: { target: " + target + ", fallbacks: [{ target: chat/m, weight: 100 }] } }\n"
	}
	h = newCountHarness(t, "version: 2\nserver: { allow_anonymous: true }\ncircuit_breakers: { default: { consecutive_errors: 100 } }\nproviders:\n"+
		provider("only", only, "chat_completions: false")+provider("gone", gone, "chat_completions: false")+provider("chat", chat, "")+
		"virtual_providers:\n  virtual:\n    models:\n"+vm("only-first", "only/m")+vm("gone-first", "gone/m"), nil)
	return h, only, gone, chat
}

// Every client dialect reaches a chat_completions: false model through /v1/responses, with
// store: false, and gets an answer in its own shape.
func TestChatViaResponses(t *testing.T) {
	h, only, _, _ := newChatViaResponsesHarness(t)
	for _, tc := range []struct{ path, body, want, streamWant string }{
		{"/v1/chat/completions", `"messages":[{"role":"user","content":"q"}]`, `"content":"from-flaky"`, "data: [DONE]"},
		{"/v1/messages", `"max_tokens":100,"messages":[{"role":"user","content":"q"}]`, `"type":"text","text":"from-flaky"`, "event: message_stop"},
	} {
		for _, stream := range []bool{false, true} {
			only.resetPaths()
			res := h.post(t, tc.path, "", fmt.Sprintf(`{"model":"only/m",%s,"stream":%v}`, tc.body, stream), nil)
			if res.status != http.StatusOK || !strings.Contains(res.body, "from-flaky") {
				t.Fatalf("%s stream=%v: %d %s", tc.path, stream, res.status, res.body)
			}
			if want := map[bool]string{false: tc.want, true: tc.streamWant}[stream]; !strings.Contains(res.body, want) {
				t.Errorf("%s stream=%v: want %s in %s", tc.path, stream, want, res.body)
			}
			if strings.Contains(res.body, "response.") || strings.Contains(res.body, `"object":"response"`) {
				t.Errorf("%s stream=%v: Responses API shape leaked: %s", tc.path, stream, res.body)
			}
			if p := only.pathsSeen(); len(p) != 1 || p[0] != responsesPath {
				t.Errorf("%s stream=%v: upstream was asked %v, want one %s", tc.path, stream, p, responsesPath)
			}
			var sent struct {
				Model string
				Store *bool
				Input []any
			}
			if err := json.Unmarshal([]byte(only.lastBody()), &sent); err != nil || sent.Model != "m" || sent.Store == nil || *sent.Store || len(sent.Input) != 1 {
				t.Errorf("%s stream=%v: upstream body %s", tc.path, stream, only.lastBody())
			}
			if rec := h.tel.RingBuffer().Recent(1)[0]; !rec.Translated || rec.UpstreamDialect != "openai" || rec.StatePin != "" {
				t.Errorf("%s stream=%v: record translated=%v upstream_dialect=%q", tc.path, stream, rec.Translated, rec.UpstreamDialect)
			}
		}
	}
	// Nothing was stored, so there is nothing to remember.
	if n := h.rt.ResponseStates().Approx(); n != 0 {
		t.Errorf("%d translated responses were remembered as upstream state", n)
	}

	// The model's own /v1/responses clients are still relayed unchanged.
	const native = `,"input":"hi","stop":"kept as is"}`
	if res := h.post(t, responsesPath, "", `{"model":"only/m"`+native, nil); res.status != http.StatusOK || !strings.Contains(res.body, `"object":"response"`) {
		t.Errorf("native: %d %s", res.status, res.body)
	}
	if got := only.lastBody(); got != `{"model":"m"`+native {
		t.Errorf("native request was changed: %s", got)
	}
}

// What the Responses API cannot do, a missing route and a failed answer each move the
// request on; with nowhere to go the client gets an error in its own dialect.
func TestChatViaResponsesFallback(t *testing.T) {
	h, only, gone, _ := newChatViaResponsesHarness(t)
	chat := func(model, rest string) countResult {
		return h.post(t, "/v1/chat/completions", "", `{"model":"`+model+`",`+rest+`}`, nil)
	}
	const q = `"messages":[{"role":"user","content":"q"}]`
	for _, tc := range []struct{ name, model, rest string }{
		{"stop", "virtual/only-first", `"stop":"x",` + q},
		{"missing route", "virtual/gone-first", q},
		{"failed body", "virtual/only-first", `"messages":[{"role":"user","content":"fail-body"}]`},
		{"failed stream", "virtual/only-first", `"stream":true,"messages":[{"role":"user","content":"fail-before-output"}]`},
	} {
		if res := chat(tc.model, tc.rest); res.status != http.StatusOK || res.header.Get("X-Marv-Model") != "chat/m" {
			t.Errorf("%s: %d model=%q %s", tc.name, res.status, res.header.Get("X-Marv-Model"), res.body)
		}
	}
	for _, p := range append(only.pathsSeen(), gone.pathsSeen()...) {
		if p != responsesPath {
			t.Errorf("a chat_completions: false model was asked %s", p)
		}
	}

	before := only.hits.Load()
	if res := chat("only/m", `"stop":"x",`+q); res.status != http.StatusBadRequest || !strings.Contains(res.body, "stop sequences") {
		t.Errorf("stop alone: %d %s", res.status, res.body)
	}
	if only.hits.Load() != before {
		t.Errorf("an untranslatable request reached the upstream")
	}
	if res := chat("gone/m", q); res.status != http.StatusNotFound {
		t.Errorf("missing route alone: %d %s", res.status, res.body)
	}
	if res := chat("only/m", `"messages":[{"role":"user","content":"fail-body"}]`); res.status != http.StatusBadGateway || strings.Contains(res.body, `"object":"response"`) {
		t.Errorf("failed body alone: %d %s", res.status, res.body)
	}
	if rec := h.tel.RingBuffer().Recent(1)[0]; !strings.Contains(rec.Error, "failed: boom") || strings.Contains(rec.Error, "translate") {
		t.Errorf("failed body recorded as %q", rec.Error)
	}

	// After output the failure reaches the client as an error, and the record.
	for path, clean := range map[string]string{"/v1/chat/completions": `"finish_reason":"`, "/v1/messages": "message_stop"} {
		res := h.post(t, path, "", `{"model":"only/m","max_tokens":50,"stream":true,"messages":[{"role":"user","content":"fail-after-output"}]}`, nil)
		rec := h.tel.RingBuffer().Recent(1)[0]
		if !strings.Contains(res.body, "partial") || !strings.Contains(res.body, `"error"`) || strings.Contains(res.body, clean) || rec.StatusCode != http.StatusBadGateway {
			t.Errorf("%s failed after output: recorded %d, %s", path, rec.StatusCode, res.body)
		}
	}
}

// An upstream 400 keeps its code and param for Chat clients and becomes the Messages
// envelope for Messages clients.
func TestChatViaResponsesUpstreamError(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		if r.URL.Path == "/v1/models" {
			_, _ = w.Write([]byte(`{"data":[{"id":"m"}]}`))
			return
		}
		w.WriteHeader(http.StatusBadRequest)
		_, _ = w.Write([]byte(`{"error":{"message":"bad temperature","type":"invalid_request_error","param":"temperature","code":"unsupported_parameter"}}`))
	}))
	t.Cleanup(srv.Close)
	h := newCountHarness(t, "version: 2\nserver: { allow_anonymous: true }\nproviders:\n  p:\n    endpoint: { base_url: "+srv.URL+" }\n    keys: [k]\n    passthrough: [m]\n    default_capabilities: { chat_completions: false }\n", nil)
	for path, want := range map[string]string{
		"/v1/chat/completions": `"param":"temperature","code":"unsupported_parameter"`,
		"/v1/messages":         `"type":"error"`,
	} {
		res := h.post(t, path, "", `{"model":"p/m","max_tokens":50,"messages":[{"role":"user","content":"q"}]}`, nil)
		if res.status != http.StatusBadRequest || !strings.Contains(res.body, want) || !strings.Contains(res.body, "bad temperature") {
			t.Errorf("%s: %d %s", path, res.status, res.body)
		}
	}
}

// The declaration moves only what would have gone to Chat Completions: a provider that
// speaks the client's dialect still gets its request unchanged, and true changes nothing.
func TestChatViaResponsesOnlyReplacesChatCompletions(t *testing.T) {
	both, on := newResponsesMock(t, "both", true), newResponsesMock(t, "on", true)
	both.serveChat.Store(true)
	on.serveChat.Store(true)
	var logs strings.Builder
	logger := slog.New(slog.NewTextHandler(&logs, &slog.HandlerOptions{Level: slog.LevelDebug}))
	h := newCountHarness(t, "version: 2\nserver: { allow_anonymous: true }\nproviders:\n"+
		"  both:\n    endpoint: { dialects: [openai, anthropic], base_url: "+both.srv.URL+" }\n    keys: [k]\n    passthrough: [m]\n    default_capabilities: { chat_completions: false }\n"+
		"  on:\n    endpoint: { base_url: "+on.srv.URL+" }\n    keys: [k]\n    passthrough: [m]\n    default_capabilities: { chat_completions: true }\n",
		nil, func(s *Server) { s.logger = logger })
	for _, tc := range []struct {
		path, model string
		mock        *responsesMock
		want        string
	}{
		{"/v1/messages", "both/m", both, "/v1/messages"},
		{"/v1/chat/completions", "both/m", both, responsesPath},
		{"/v1/chat/completions", "on/m", on, "/v1/chat/completions"},
		{"/v1/messages", "on/m", on, "/v1/chat/completions"},
	} {
		tc.mock.resetPaths()
		res := h.post(t, tc.path, "", `{"model":"`+tc.model+`","max_tokens":50,"seed":1,"messages":[{"role":"user","content":"q"}]}`, nil)
		if p := tc.mock.pathsSeen(); res.status != http.StatusOK || len(p) != 1 || p[0] != tc.want {
			t.Errorf("%s %s: %d, upstream asked %v, want %s", tc.path, tc.model, res.status, p, tc.want)
		}
	}
	if n := strings.Count(logs.String(), "fields=seed"); n != 1 {
		t.Errorf("the dropped seed was logged %d times, want once (the translated request): %s", n, logs.String())
	}
}

// A /v1/systemone request is answered through the Responses API too.
func TestSystemOneViaResponses(t *testing.T) {
	var sent string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		if r.URL.Path != responsesPath {
			_, _ = w.Write([]byte(`{"data":[{"id":"m"}]}`))
			return
		}
		b, _ := io.ReadAll(r.Body)
		sent = string(b)
		_, _ = w.Write([]byte(`{"id":"r","model":"m","status":"completed","output":[{"type":"message","content":[{"type":"output_text","text":"{\"q\":{\"yes\":90,\"no\":10}}"}]}],"usage":{"input_tokens":3,"output_tokens":2}}`))
	}))
	t.Cleanup(srv.Close)
	h := newCountHarness(t, "version: 2\nserver: { allow_anonymous: true }\nproviders:\n  p:\n    endpoint: { base_url: "+srv.URL+" }\n    keys: [k]\n    passthrough: [m]\n    default_capabilities: { chat_completions: false }\n", nil)
	res := h.post(t, systemOnePath, "", `{"model":"p/m","state":"s","questions":{"q":{"type":"choice","instructions":"i","criteria":{"yes":"y","no":"n"}}}}`, nil)
	if res.status != http.StatusOK || !strings.Contains(res.body, `"choice":"yes"`) || !strings.Contains(res.body, `"input_tokens":3`) {
		t.Errorf("answer: %d %s", res.status, res.body)
	}
	if !strings.Contains(sent, `"store":false`) || !strings.Contains(sent, `"input":[`) {
		t.Errorf("upstream request: %s", sent)
	}
}
