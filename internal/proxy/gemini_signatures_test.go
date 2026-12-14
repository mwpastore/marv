package proxy

import (
	"context"
	"fmt"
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
	"github.com/mwpastore/marv/internal/store"
	"github.com/mwpastore/marv/internal/telemetry"
)

// geminiSigServer is a fake gemini-engine OpenAI-compat upstream whose answer
// the test switches between a plain text completion, a non-streaming tool call
// and a streaming tool-call SSE, each tool call carrying a thought signature.
type geminiSigServer struct {
	srv  *httptest.Server
	mu   sync.Mutex
	last string // the last chat-completions request marv sent, as "path body"
	mode string // "text" (default), "tool" or "sse"
	id   string // tool-call ID the mode's answer carries
	sig  string // thought signature the mode's answer carries
}

func newGeminiSigServer(t *testing.T) *geminiSigServer {
	g := &geminiSigServer{}
	g.srv = httptest.NewServer(http.HandlerFunc(g.handle))
	t.Cleanup(g.srv.Close)
	return g
}

func (g *geminiSigServer) set(mode, callID, sig string) {
	g.mu.Lock()
	g.mode, g.id, g.sig = mode, callID, sig
	g.mu.Unlock()
}

func (g *geminiSigServer) sent() string {
	g.mu.Lock()
	defer g.mu.Unlock()
	return g.last
}

func (g *geminiSigServer) handle(w http.ResponseWriter, r *http.Request) {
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
	g.mu.Lock()
	g.last = r.URL.Path + " " + string(b)
	mode, callID, sig := g.mode, g.id, g.sig
	g.mu.Unlock()
	switch mode {
	case "tool":
		w.Header().Set("Content-Type", "application/json")
		fmt.Fprintf(w, `{"id":"c","object":"chat.completion","created":1,"model":"m",
			"choices":[{"index":0,"message":{"role":"assistant","content":null,"tool_calls":[
				{"id":%q,"type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"},
				 "extra_content":{"google":{"thought_signature":%q}}}]},
			 "finish_reason":"tool_calls"}],
			"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}`, callID, sig)
	case "sse":
		w.Header().Set("Content-Type", "text/event-stream")
		// The signature rides on the FIRST tool_calls delta of the turn; later
		// deltas carry no signature (measured Gemini behaviour, issue #105).
		// The arguments match toolTurn below: the recorded entry is fingerprinted
		// by the call's function name and arguments, and a later turn restores it
		// only for the same call.
		fmt.Fprintf(w, "data: {\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":[{\"index\":0,\"id\":%q,\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\":\\\"Paris\\\"}\"},\"extra_content\":{\"google\":{\"thought_signature\":%q}}}]},\"finish_reason\":\"tool_calls\"}]}\n\n", callID, sig)
		fmt.Fprint(w, "data: [DONE]\n\n")
	default:
		w.Header().Set("Content-Type", "application/json")
		w.Write([]byte(`{"id":"c","object":"chat.completion","created":1,"model":"m",
			"choices":[{"index":0,"message":{"role":"assistant","content":"18C and sunny."},"finish_reason":"stop"}],
			"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}`))
	}
}

// Issue #105: marv remembers the real thought signature a gemini-engine
// upstream returns with a tool call — on a non-streaming body, a passthrough
// SSE stream and a translated SSE stream alike — and restores it on a later
// turn instead of the placeholder. Signatures are scoped per (provider,
// virtual key): one provider's or one tenant's signature is never attached to
// another's request, and a miss falls back to the placeholder.
func TestGeminiThoughtSignaturePreservation(t *testing.T) {
	g1, g2, plain := newGeminiSigServer(t), newGeminiSigServer(t), newGeminiSigServer(t)

	cfg, err := config.Load([]byte(`
version: 2
server:
  allow_anonymous: true
virtual_keys:
  open:
    name: Open
    key: vk-open
  narrow:
    name: Narrow
    key: vk-narrow
providers:
  google:
    endpoint:
      engine: gemini
      base_url: `+g1.srv.URL+`/v1beta/openai
    keys: ["g-key"]
    passthrough: ["gemini-4-neon"]
  google2:
    endpoint:
      engine: gemini
      base_url: `+g2.srv.URL+`/v1beta/openai
    keys: ["g2-key"]
    passthrough: ["gemini-4-neon"]
  plain:
    endpoint:
      base_url: `+plain.srv.URL+`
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

	post := func(path, body, bearer string) string {
		t.Helper()
		req, err := http.NewRequest(http.MethodPost, srv.URL+path, strings.NewReader(body))
		if err != nil {
			t.Fatalf("build %s: %v", path, err)
		}
		req.Header.Set("Content-Type", "application/json")
		if bearer != "" {
			req.Header.Set("Authorization", "Bearer "+bearer)
		}
		resp, err := http.DefaultClient.Do(req)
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
	placeholder := `"thought_signature":"` + dialect.GeminiSkipThoughtSignature + `"`
	restored := func(sig string) func(string) {
		return func(got string) {
			t.Helper()
			if !strings.Contains(got, `"thought_signature":"`+sig+`"`) {
				t.Fatalf("expected the real signature %q, got %s", sig, got)
			}
			if strings.Contains(got, placeholder) {
				t.Fatalf("a real signature must replace the placeholder, got %s", got)
			}
		}
	}
	userTurn := `{"model":"%s","messages":[{"role":"user","content":"weather in Paris?"}]}`
	toolTurn := func(model, callID string) string {
		return `{"model":"` + model + `","messages":[
			{"role":"user","content":"weather in Paris?"},
			{"role":"assistant","tool_calls":[{"id":"` + callID + `","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}}]},
			{"role":"tool","tool_call_id":"` + callID + `","content":"18C"}]}`
	}

	// Non-streaming passthrough: the signature on the answer's tool call is
	// recorded and restored on the next turn.
	g1.set("tool", "call_real", "SIG-REAL-1")
	post("/v1/chat/completions", fmt.Sprintf(userTurn, "google/gemini-4-neon"), "vk-open")
	g1.set("text", "", "vk-open")
	post("/v1/chat/completions", toolTurn("google/gemini-4-neon", "call_real"), "vk-open")
	restored("SIG-REAL-1")(g1.sent())

	// Passthrough SSE: the signature on the first tool_calls delta is recorded.
	g1.set("sse", "call_stream", "SIG-STREAM-1")
	post("/v1/chat/completions", `{"model":"google/gemini-4-neon","stream":true,"messages":[{"role":"user","content":"weather in Paris?"}]}`, "vk-open")
	g1.set("text", "", "vk-open")
	post("/v1/chat/completions", toolTurn("google/gemini-4-neon", "call_stream"), "vk-open")
	restored("SIG-STREAM-1")(g1.sent())

	// Translated SSE (Anthropic client): recorded from the upstream OpenAI
	// chunks before translation, restored on the next translated turn.
	g1.set("sse", "call_anth", "SIG-ANTH-1")
	post("/v1/messages", `{"model":"google/gemini-4-neon","max_tokens":100,"stream":true,"messages":[{"role":"user","content":"weather in Paris?"}]}`, "vk-open")
	g1.set("text", "", "vk-open")
	post("/v1/messages", `{"model":"google/gemini-4-neon","max_tokens":100,
		"tools":[{"name":"get_weather","input_schema":{"type":"object"}}],
		"messages":[{"role":"user","content":"weather in Paris?"},
			{"role":"assistant","content":[{"type":"tool_use","id":"call_anth","name":"get_weather","input":{"city":"Paris"}}]},
			{"role":"user","content":[{"type":"tool_result","tool_use_id":"call_anth","content":"18C"}]}]}`, "vk-open")
	restored("SIG-ANTH-1")(g1.sent())

	// Translated non-streaming (Anthropic client) records too.
	g1.set("tool", "call_x", "SIG-X")
	post("/v1/messages", `{"model":"google/gemini-4-neon","max_tokens":100,"messages":[{"role":"user","content":"weather in Paris?"}]}`, "vk-open")
	g1.set("text", "", "vk-open")
	post("/v1/messages", `{"model":"google/gemini-4-neon","max_tokens":100,
		"tools":[{"name":"get_weather","input_schema":{"type":"object"}}],
		"messages":[{"role":"user","content":"weather in Paris?"},
			{"role":"assistant","content":[{"type":"tool_use","id":"call_x","name":"get_weather","input":{"city":"Paris"}}]},
			{"role":"user","content":[{"type":"tool_result","tool_use_id":"call_x","content":"18C"}]}]}`, "vk-open")
	restored("SIG-X")(g1.sent())

	// Cross-provider scoping: a signature recorded for google2 is never attached
	// to a google request, even for the same tool-call ID; google falls back to
	// the placeholder.
	g2.set("tool", "shared-id", "SIG-G2")
	post("/v1/chat/completions", fmt.Sprintf(userTurn, "google2/gemini-4-neon"), "vk-open")
	g1.set("text", "", "vk-open")
	post("/v1/chat/completions", toolTurn("google/gemini-4-neon", "shared-id"), "vk-open")
	if got := g1.sent(); !strings.Contains(got, placeholder) || strings.Contains(got, "SIG-G2") {
		t.Fatalf("another provider's signature must not be restored, got %s", got)
	}
	// The recording provider still restores its own.
	g2.set("text", "", "vk-open")
	post("/v1/chat/completions", toolTurn("google2/gemini-4-neon", "shared-id"), "vk-open")
	restored("SIG-G2")(g2.sent())

	// Cross-virtual-key scoping: a signature recorded under one virtual key is
	// never attached to a request made under another, on the same provider.
	g1.set("tool", "vk-id", "SIG-VK1")
	post("/v1/chat/completions", fmt.Sprintf(userTurn, "google/gemini-4-neon"), "vk-open")
	g1.set("text", "", "vk-open")
	post("/v1/chat/completions", toolTurn("google/gemini-4-neon", "vk-id"), "vk-narrow")
	if got := g1.sent(); !strings.Contains(got, placeholder) || strings.Contains(got, "SIG-VK1") {
		t.Fatalf("another virtual key's signature must not be restored, got %s", got)
	}
	post("/v1/chat/completions", toolTurn("google/gemini-4-neon", "vk-id"), "vk-open")
	restored("SIG-VK1")(g1.sent())

	// A tool call ID marv never saw takes the placeholder, as before.
	g1.set("text", "", "vk-open")
	post("/v1/chat/completions", toolTurn("google/gemini-4-neon", "call_unknown"), "vk-open")
	if got := g1.sent(); !strings.Contains(got, placeholder) {
		t.Fatalf("an unknown tool call must fall back to the placeholder, got %s", got)
	}

	// A client that reuses a tool-call ID within the TTL for a DIFFERENT call
	// (different function arguments here) gets the placeholder: the recorded
	// fingerprint must match the call being restored.
	g1.set("tool", "call_fp", "SIG-FP")
	post("/v1/chat/completions", fmt.Sprintf(userTurn, "google/gemini-4-neon"), "vk-open")
	g1.set("text", "", "vk-open")
	post("/v1/chat/completions", `{"model":"google/gemini-4-neon","messages":[
		{"role":"user","content":"weather in Paris?"},
		{"role":"assistant","tool_calls":[{"id":"call_fp","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Rome\"}"}}]},
		{"role":"tool","tool_call_id":"call_fp","content":"18C"}]}`, "vk-open")
	if got := g1.sent(); !strings.Contains(got, placeholder) || strings.Contains(got, "SIG-FP") {
		t.Fatalf("a reused tool-call ID with different arguments must fall back to the placeholder, got %s", got)
	}

	// A non-gemini upstream neither records nor restores: the signature on the
	// plain provider's answer is not stored, and a tool-call ID recorded under
	// the google provider is neither restored as a signature nor signed with the
	// placeholder on a plain request.
	before := rt.ThoughtSignatures().Len()
	plain.set("tool", "call_plain", "SIG-PLAIN")
	post("/v1/chat/completions", fmt.Sprintf(userTurn, "plain/plain-model"), "vk-open")
	if after := rt.ThoughtSignatures().Len(); after != before {
		t.Fatalf("a non-gemini upstream must not record signatures: Len %d -> %d", before, after)
	}
	plain.set("text", "", "vk-open")
	post("/v1/chat/completions", toolTurn("plain/plain-model", "call_real"), "vk-open")
	if got := plain.sent(); strings.Contains(got, "SIG-REAL-1") || strings.Contains(got, placeholder) {
		t.Fatalf("a plain upstream must see neither the google signature nor the placeholder, got %s", got)
	}
}

// Issue #105: Gemini may split a tool call's ID, function and signature across
// SSE deltas (measured Gemini puts the ID and signature on the same first
// delta, but a split must not lose the signature). The recorder pairs a
// signature-only delta with the pending call at the delta's index and stores
// the pair once the stream reports its finish_reason (or ends with [DONE]),
// fingerprinted by the accumulated function name and arguments.
func TestGeminiSignatureRecorderPairsSplitDeltas(t *testing.T) {
	st := store.NewMemoryThoughtSignatures(0, 0)
	r := &geminiSignatureRecorder{store: st, providerID: "google", virtualKeyID: "vk-open"}

	// First delta: ID and function, no signature yet.
	r.sseData([]byte(`{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_split","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}}]}}]}`))
	if st.Len() != 0 {
		t.Fatalf("nothing may be recorded before the signature arrives, Len=%d", st.Len())
	}
	// Later delta: the signature, with neither ID nor function.
	r.sseData([]byte(`{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"extra_content":{"google":{"thought_signature":"SIG-SPLIT"}}}]}}]}`))
	if st.Len() != 0 {
		t.Fatalf("nothing may be recorded before the stream finishes, Len=%d", st.Len())
	}
	// The finish chunk completes the pair.
	r.sseData([]byte(`{"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}`))
	sig, ok := r.lookup("call_split", dialect.GeminiToolCallFingerprint("get_weather", `{"city":"Paris"}`))
	if !ok || sig != "SIG-SPLIT" {
		t.Fatalf("split deltas must pair the ID with the signature: %q, %v", sig, ok)
	}
	// A client that reuses the ID for a different call is a miss (placeholder).
	if _, ok := r.lookup("call_split", dialect.GeminiToolCallFingerprint("get_weather", `{"city":"Rome"}`)); ok {
		t.Fatal("a reused tool-call ID with different arguments must be a miss")
	}

	// [DONE] also completes the pair, via the raw-line passthrough entry point.
	r2 := &geminiSignatureRecorder{store: st, providerID: "google", virtualKeyID: "vk-open"}
	r2.sseData([]byte(`{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_done","function":{"name":"f","arguments":"{}"},"extra_content":{"google":{"thought_signature":"SIG-DONE"}}}]}}]}`))
	r2.sseLine([]byte("data: [DONE]\n\n"))
	if sig, ok := r2.lookup("call_done", dialect.GeminiToolCallFingerprint("f", "{}")); !ok || sig != "SIG-DONE" {
		t.Fatalf("[DONE] must complete the pending pair: %q, %v", sig, ok)
	}
}

// Issue #105 (follow-up): a streamed tool call's arguments arrive in pieces;
// the recorder must accumulate them across deltas so the stored fingerprint
// matches only the FULL arguments. A signature-only delta carries neither ID
// nor name. A lookup with a truncated arguments prefix is a miss.
func TestGeminiSignatureRecorderAccumulatesSplitArguments(t *testing.T) {
	st := store.NewMemoryThoughtSignatures(0, 0)
	r := &geminiSignatureRecorder{store: st, providerID: "google", virtualKeyID: "vk-open"}
	// First delta: ID, name and the first half of the arguments.
	r.sseData([]byte(`{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_accum","type":"function","function":{"name":"get_weather","arguments":"{\"city\":"}}]}}]}`))
	// Second delta: the rest of the arguments, no ID or name.
	r.sseData([]byte(`{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"Paris\"}"}}]}}]}`))
	// Third delta: the signature, with neither ID nor name nor arguments.
	r.sseData([]byte(`{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"extra_content":{"google":{"thought_signature":"SIG-ACCUM"}}}]}}]}`))
	r.sseData([]byte(`{"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}`))
	if sig, ok := r.lookup("call_accum", dialect.GeminiToolCallFingerprint("get_weather", `{"city":"Paris"}`)); !ok || sig != "SIG-ACCUM" {
		t.Fatalf("the full accumulated arguments must match the stored fingerprint: %q, %v", sig, ok)
	}
	if _, ok := r.lookup("call_accum", dialect.GeminiToolCallFingerprint("get_weather", `{"city":`)); ok {
		t.Fatal("a truncated arguments prefix must be a miss")
	}
}

// Issue #105 (follow-up): a provider may stream several tool calls
// interleaved, routing each delta by the tool call's index (the shape this
// repo's own dialect stream fixtures use). Pending state is keyed by index,
// so each call's signature pairs only with its own ID and accumulated
// arguments: one call's deltas never contaminate the other's, and a call's
// signature is never stored under the other call.
func TestGeminiSignatureRecorderInterleavedParallelToolCalls(t *testing.T) {
	st := store.NewMemoryThoughtSignatures(0, 0)
	r := &geminiSignatureRecorder{store: st, providerID: "google", virtualKeyID: "vk-open"}
	// Call 0 opens with ID, name, an arguments prefix and its signature…
	r.sseData([]byte(`{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_a","type":"function","function":{"name":"read","arguments":"{\"p\":"},"extra_content":{"google":{"thought_signature":"SIG-A"}}}]}}]}`))
	// …call 1 interleaves on its own index, ID and function first…
	r.sseData([]byte(`{"choices":[{"index":0,"delta":{"tool_calls":[{"index":1,"id":"call_b","type":"function","function":{"name":"list","arguments":"{\"d\":"}}]}}]}`))
	// …call 1's signature then arrives in a standalone delta on the same index,
	// after another call's ID delta — it must attach to call 1, not call 0.
	r.sseData([]byte(`{"choices":[{"index":0,"delta":{"tool_calls":[{"index":1,"extra_content":{"google":{"thought_signature":"SIG-B"}}}]}}]}`))
	// …then each call's arguments complete on its own index.
	r.sseData([]byte(`{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"a.go\"}"}}]}}]}`))
	r.sseData([]byte(`{"choices":[{"index":0,"delta":{"tool_calls":[{"index":1,"function":{"arguments":"\"/tmp\"}"}}]}}]}`))
	r.sseData([]byte(`{"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}`))
	if st.Len() != 2 {
		t.Fatalf("both calls must be recorded, Len=%d", st.Len())
	}
	if sig, ok := r.lookup("call_a", dialect.GeminiToolCallFingerprint("read", `{"p":"a.go"}`)); !ok || sig != "SIG-A" {
		t.Fatalf("call 0 must restore with its fully accumulated arguments: %q, %v", sig, ok)
	}
	if sig, ok := r.lookup("call_b", dialect.GeminiToolCallFingerprint("list", `{"d":"/tmp"}`)); !ok || sig != "SIG-B" {
		t.Fatalf("call 1 must restore with its OWN signature and fully accumulated arguments, not call 0's: %q, %v", sig, ok)
	}
	// Call 1 must not match call 0's fingerprint, and vice versa: with wrong
	// pairing, a stored signature would hit under the wrong call's fingerprint.
	if _, ok := r.lookup("call_b", dialect.GeminiToolCallFingerprint("read", `{"p":"a.go"}`)); ok {
		t.Fatal("call 1 must not match call 0's fingerprint")
	}
	if _, ok := r.lookup("call_a", dialect.GeminiToolCallFingerprint("list", `{"d":"/tmp"}`)); ok {
		t.Fatal("call 0 must not match call 1's fingerprint")
	}

	// A signature that arrives before the call's ID is kept: the later ID
	// belongs to the same call and must not discard the pending signature.
	r2 := &geminiSignatureRecorder{store: st, providerID: "google", virtualKeyID: "vk-open"}
	r2.sseData([]byte(`{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"extra_content":{"google":{"thought_signature":"SIG-C"}}}]}}]}`))
	r2.sseData([]byte(`{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_c","type":"function","function":{"name":"f","arguments":"{}"}}]}}]}`))
	r2.sseData([]byte(`{"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}`))
	if sig, ok := r2.lookup("call_c", dialect.GeminiToolCallFingerprint("f", "{}")); !ok || sig != "SIG-C" {
		t.Fatalf("a signature before the ID must still pair with that call: %q, %v", sig, ok)
	}
}

// Issue #105: a nil recorder is safe on every method — it records and answers
// nothing — so the non-gemini path (which never builds one) needs no guards.
func TestNilGeminiSignatureRecorderRecordsAndAnswersNothing(t *testing.T) {
	var r *geminiSignatureRecorder
	if sig, ok := r.lookup("call_1", "fp"); sig != "" || ok {
		t.Fatalf("nil recorder lookup: %q, %v", sig, ok)
	}
	r.body([]byte(`{"choices":[{"message":{"tool_calls":[{"id":"c","function":{"name":"f","arguments":"{}"},"extra_content":{"google":{"thought_signature":"S"}}}]}}]}`))
	r.sseData([]byte(`{"choices":[{"delta":{"tool_calls":[{"id":"c","extra_content":{"google":{"thought_signature":"S"}}}]}}]}`))
	r.sseLine([]byte("data: [DONE]\n\n"))
}

// Issue #105: a recorder is built only for a gemini-engine target on the OpenAI
// Chat Completions path, and only when the router holds a thought-signature
// store; every other resolved target gets nil, which records and restores
// nothing.
func TestNewGeminiSignatureRecorderNil(t *testing.T) {
	s := &Server{} // no router: ThoughtSignatures() is nil
	gemini := router.ResolvedTarget{
		ProviderID:  "google",
		ProviderCfg: &config.ProviderConfig{Endpoint: config.ProviderEndpoint{Engine: config.EngineGemini}},
	}
	openaiPath := dialect.EndpointPath(dialect.OpenAI)
	if rec := s.newGeminiSignatureRecorder(gemini, openaiPath, "vk-open"); rec != nil {
		t.Fatalf("a router with no thought-signature store must yield nil, got %+v", rec)
	}
	other := router.ResolvedTarget{ProviderID: "openai", ProviderCfg: &config.ProviderConfig{}}
	if rec := s.newGeminiSignatureRecorder(other, openaiPath, "vk-open"); rec != nil {
		t.Fatalf("a non-gemini-engine target must yield nil, got %+v", rec)
	}
	if rec := s.newGeminiSignatureRecorder(gemini, "/v1/responses", "vk-open"); rec != nil {
		t.Fatalf("a non-OpenAI path must yield nil, got %+v", rec)
	}
}
