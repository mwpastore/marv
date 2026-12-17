package proxy

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
)

// reasoningUpstream is a Responses API server that returns encrypted reasoning with a tool
// call and records what it is sent. refuse makes it reject reasoning sent back to it.
type reasoningUpstream struct {
	mu     sync.Mutex
	bodies []string
	refuse bool
	silent bool // answer without reasoning
	url    string
}

func newReasoningUpstream(t *testing.T, enc string) *reasoningUpstream {
	t.Helper()
	u := &reasoningUpstream{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		if r.URL.Path != responsesPath {
			_, _ = w.Write([]byte(`{"data":[{"id":"m"}]}`))
			return
		}
		b, _ := io.ReadAll(r.Body)
		u.mu.Lock()
		u.bodies = append(u.bodies, string(b))
		refuse, silent := u.refuse, u.silent
		u.mu.Unlock()
		if refuse && strings.Contains(string(b), `"type":"reasoning"`) {
			w.WriteHeader(http.StatusBadRequest)
			_, _ = w.Write([]byte(`{"error":{"message":"could not be verified","type":"invalid_request_error","param":null,"code":"invalid_encrypted_content"}}`))
			return
		}
		reasoning := `{"type":"reasoning","encrypted_content":"` + enc + `","summary":[]}`
		if silent {
			reasoning = `{"type":"reasoning","summary":[]}`
		}
		call := func(args string) string {
			return `{"type":"function_call","call_id":"call_1","name":"f","arguments":"` + args + `"}`
		}
		if !strings.Contains(string(b), `"stream":true`) {
			fmt.Fprintf(w, `{"id":"r","model":"m","status":"completed","output":[%s,%s]}`, reasoning, call("{}"))
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		for _, ev := range []string{
			`{"type":"response.created","response":{"id":"r","model":"m"}}`,
			`{"type":"response.output_item.added","output_index":0,"item":{"type":"reasoning"}}`,
			`{"type":"response.output_item.done","output_index":0,"item":` + reasoning + `}`,
			`{"type":"response.output_item.added","output_index":1,"item":` + call("") + `}`,
			`{"type":"response.output_item.done","output_index":1,"item":` + call("{}") + `}`,
			`{"type":"response.completed","response":{"id":"r"}}`,
		} {
			fmt.Fprintf(w, "data: %s\n\n", ev)
		}
	}))
	t.Cleanup(srv.Close)
	u.url = srv.URL
	return u
}

// sent returns the encrypted reasoning in each request since the last call.
func (u *reasoningUpstream) sent(t *testing.T) (out []string) {
	t.Helper()
	u.mu.Lock()
	defer u.mu.Unlock()
	for _, b := range u.bodies {
		var req struct {
			Input []struct {
				EncryptedContent string `json:"encrypted_content"`
			}
		}
		if err := json.Unmarshal([]byte(b), &req); err != nil {
			t.Fatal(err)
		}
		enc := ""
		for _, i := range req.Input {
			enc += i.EncryptedContent
		}
		out = append(out, enc)
	}
	u.bodies = nil
	return out
}

func newReasoningHarness(t *testing.T) (h *countHarness, a, b *reasoningUpstream, claude, plain *responsesMock) {
	t.Helper()
	a, b = newReasoningUpstream(t, "ENC-A"), newReasoningUpstream(t, "ENC-B")
	claude = newResponsesMock(t, "claude", false)
	claude.serveChat.Store(true)
	plain = newResponsesMock(t, "plain", false)
	plain.serveChat.Store(true)
	provider := func(name, dialect, url, caps string) string {
		return "  " + name + ":\n    endpoint: { dialects: [" + dialect + "], base_url: " + url + " }\n    keys: [k]\n    passthrough: [m]\n    default_capabilities: {" + caps + "}\n"
	}
	h = newCountHarness(t, "version: 2\nproviders:\n"+
		provider("a", "openai", a.url, "chat_completions: false")+provider("b", "openai", b.url, "chat_completions: false")+provider("claude", "anthropic", claude.srv.URL, "")+provider("plain", "openai", plain.srv.URL, "")+
		"virtual_keys:\n  one: { name: One, key: vk-1 }\n  two: { name: Two, key: vk-2 }\n", nil)
	return h, a, b, claude, plain
}

const chatToolTurn = `{"model":"%s","messages":[{"role":"user","content":"q"},{"role":"assistant","tool_calls":[{"id":"call_1","type":"function","function":{"name":"f","arguments":"{}"}}]},{"role":"tool","tool_call_id":"call_1","content":"r"}]}`

func TestReasoningCarriedForChatClients(t *testing.T) {
	for _, stream := range []bool{false, true} {
		h, a, b, _, _ := newReasoningHarness(t)
		turn := func(key, model string, up *reasoningUpstream) string {
			t.Helper()
			if res := h.post(t, "/v1/chat/completions", key, fmt.Sprintf(chatToolTurn, model), nil); res.status != http.StatusOK {
				t.Fatalf("%s: %d %s", model, res.status, res.body)
			}
			return strings.Join(up.sent(t), ",")
		}
		res := h.post(t, "/v1/chat/completions", "vk-1", fmt.Sprintf(`{"model":"a/m","stream":%v,"messages":[{"role":"user","content":"q"}]}`, stream), nil)
		if res.status != http.StatusOK || strings.Contains(res.body, "ENC") {
			t.Fatalf("stream=%v first turn: %d %s", stream, res.status, res.body)
		}
		a.sent(t)
		if r, g := h.rt.EncryptedReasoning().Len(), h.rt.ThoughtSignatures().Len(); r != 1 || g != 0 {
			t.Errorf("stream=%v: %d answers remembered and %d Gemini signatures, want 1 and 0", stream, r, g)
		}
		// Another virtual key or provider does not get it. (Each turn answers with the same
		// call ID, so the misses come first: they record reasoning of their own.)
		if got := turn("vk-2", "a/m", a); got != "" {
			t.Errorf("stream=%v: another virtual key was sent %q", stream, got)
		}
		if got := turn("vk-1", "b/m", b); got != "" {
			t.Errorf("stream=%v: another provider was sent %q", stream, got)
		}
		if got := turn("vk-1", "a/m", a); got != "ENC-A" {
			t.Errorf("stream=%v: second turn sent %q, want ENC-A", stream, got)
		}
		// The same ID on a different call is not the call it was remembered for.
		other := strings.Replace(fmt.Sprintf(chatToolTurn, "a/m"), `"arguments":"{}"`, `"arguments":"{\"x\":1}"`, 1)
		h.post(t, "/v1/chat/completions", "vk-1", other, nil)
		if got := strings.Join(a.sent(t), ","); got != "" {
			t.Errorf("stream=%v: a reused call ID was sent %q", stream, got)
		}
	}
}

func TestReasoningCarriedForMessagesClients(t *testing.T) {
	h, a, b, claude, plain := newReasoningHarness(t)
	res := h.post(t, "/v1/messages", "vk-1", `{"model":"a/m","max_tokens":50,"messages":[{"role":"user","content":"q"}]}`, nil)
	var first struct{ Content json.RawMessage }
	if err := json.Unmarshal([]byte(res.body), &first); err != nil || !strings.Contains(res.body, "ENC-A") || strings.Contains(res.body, `"a/m.`) {
		t.Fatalf("first turn: %d %s", res.status, res.body)
	}
	a.sent(t)
	next := func(model string) string {
		return `{"model":"` + model + `","max_tokens":50,"messages":[{"role":"user","content":"q"},{"role":"assistant","content":` + string(first.Content) + `},{"role":"user","content":[{"type":"tool_result","tool_use_id":"call_1","content":"r"}]}]}`
	}
	// It is the client's to send, under any virtual key, but only for the provider it is from.
	for model, want := range map[string]string{"a/m": "ENC-A", "b/m": ""} {
		up := map[string]*reasoningUpstream{"a/m": a, "b/m": b}[model]
		if res := h.post(t, "/v1/messages", "vk-2", next(model), nil); res.status != http.StatusOK {
			t.Fatalf("%s: %d %s", model, res.status, res.body)
		}
		if got := strings.Join(up.sent(t), ","); got != want {
			t.Errorf("%s was sent %q, want %q", model, got, want)
		}
	}
	// A Chat Completions upstream gets nothing of it.
	asking := strings.Replace(next("plain/m"), `{`, `{"thinking":{"type":"adaptive","display":"summarized"},`, 1)
	if res := h.post(t, "/v1/messages", "vk-1", asking, nil); res.status != http.StatusOK {
		t.Fatalf("plain/m: %d %s", res.status, res.body)
	}
	if body := plain.lastBody(); strings.Contains(body, "marv") || strings.Contains(body, "ENC-A") || strings.Contains(body, "summary") || !strings.Contains(body, `"tool_calls"`) {
		t.Errorf("plain/m sent %s", body)
	}
	// A native Anthropic upstream never sees marv's blocks, on either route.
	for _, path := range []string{"/v1/messages", "/v1/messages/count_tokens"} {
		h.post(t, path, "vk-1", next("claude/m"), nil)
		if body := claude.lastBody(); strings.Contains(body, "marv.reasoning") || strings.Contains(body, "ENC-A") || !strings.Contains(body, `"tool_use"`) {
			t.Errorf("%s sent %s", path, body)
		}
	}
	if p := claude.pathsSeen(); len(p) != 2 {
		t.Errorf("claude was asked %v, want both routes", p)
	}
}

// Reasoning the upstream refuses costs one retry without it, never the request, and is not
// offered again.
func TestReasoningRefusedIsRetriedWithout(t *testing.T) {
	for _, stream := range []string{"", `"stream":true,`} {
		h, a, _, _, _ := newReasoningHarness(t)
		h.post(t, "/v1/chat/completions", "vk-1", `{"model":"a/m","messages":[{"role":"user","content":"q"}]}`, nil)
		a.sent(t)
		a.mu.Lock()
		a.refuse, a.silent = true, true
		a.mu.Unlock()
		body := strings.Replace(fmt.Sprintf(chatToolTurn, "a/m"), `{`, `{`+stream, 1)
		if res := h.post(t, "/v1/chat/completions", "vk-1", body, nil); res.status != http.StatusOK {
			t.Fatalf("%d %s", res.status, res.body)
		}
		if got := a.sent(t); len(got) != 2 || got[0] != "ENC-A" || got[1] != "" {
			t.Errorf("upstream was sent %q, want the reasoning and then none", got)
		}
		rec := h.tel.RingBuffer().Recent(1)[0]
		if rec.StatusCode != http.StatusOK || rec.Attempts != 2 {
			t.Errorf("record: status %d attempts %d", rec.StatusCode, rec.Attempts)
		}
		h.post(t, "/v1/chat/completions", "vk-1", body, nil)
		if got := a.sent(t); len(got) != 1 || got[0] != "" {
			t.Errorf("next turn sent %q, want one request without reasoning", got)
		}
	}
}
