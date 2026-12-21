package proxy

import (
	"encoding/json"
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

// WI-16 (issue #153): tool-result clearing emulation on routes whose
// capability does not name clear_tool_uses. The capability is the arbiter: a
// native route carries the client's edit and is never emulated; a no-native
// route emulates and the entry is stripped from the forwarded body so the
// upstream cannot act on it twice.

type emuUpstream struct {
	mu     sync.Mutex
	bodies []string
	answer string
}

func (u *emuUpstream) handler(t *testing.T) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/v1/models" {
			w.Write([]byte(`{"data":[{"id":"m"}]}`))
			return
		}
		b, _ := io.ReadAll(r.Body)
		u.mu.Lock()
		u.bodies = append(u.bodies, string(b))
		u.mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		if u.answer != "" {
			w.Write([]byte(u.answer))
			return
		}
		w.Write([]byte(`{"id":"msg_1","type":"message","role":"assistant","model":"m","content":[{"type":"text","text":"Hello"}],"stop_reason":"end_turn","stop_sequence":null,"usage":{"input_tokens":10,"output_tokens":5}}`))
	}
}

func (u *emuUpstream) lastBody(t *testing.T) string {
	t.Helper()
	u.mu.Lock()
	defer u.mu.Unlock()
	if len(u.bodies) == 0 {
		t.Fatal("upstream saw no request")
	}
	return u.bodies[len(u.bodies)-1]
}

// newEmuProxy builds a proxy over one provider with the given dialect,
// capabilities and provider-level YAML tail, routed through a simple virtual
// model, and returns both the HTTP server and the *Server (for helper-level
// assertions).
func newEmuProxy(t *testing.T, up *emuUpstream, dialects, caps, providerTail string) (*httptest.Server, *Server, *telemetry.Collector) {
	t.Helper()
	srv := httptest.NewServer(up.handler(t))
	t.Cleanup(srv.Close)
	rawYAML := `
version: 2
server:
  allow_anonymous: true
providers:
  up:
    endpoint:
      dialects: [` + dialects + `]
      base_url: ` + srv.URL + `
    local: false
    keys: ["sk-test"]
    passthrough: ["m"]
` + caps + providerTail + `
virtual_providers:
  virtual:
    models:
      emu-m:
        type: simple
        route:
          target: up/m
`
	cfg, err := config.Load([]byte(rawYAML), config.LoadOptions{})
	if err != nil {
		t.Fatalf("config load: %v\n%s", err, rawYAML)
	}
	cat, err := catalog.New(cfg, nil)
	if err != nil {
		t.Fatalf("catalog: %v", err)
	}
	cat.RefreshAll(t.Context())
	rt, err := router.New(cfg, cat, nil)
	if err != nil {
		t.Fatalf("router: %v", err)
	}
	tel := telemetry.New(cfg.Telemetry, nil)
	s := New(rt, cat, tel)
	return httptest.NewServer(s.DataHandler()), s, tel
}

// emuAnthropicBody builds an Anthropic-shaped body with n tool results, each
// comfortably over the ~48-byte floor.
func emuAnthropicBody(model string, n int, ask string) string {
	var sb strings.Builder
	sb.WriteString(`{"model":"` + model + `","max_tokens":64,"messages":[`)
	for i := range n {
		id := "tu" + string(rune('0'+i))
		if i > 0 {
			sb.WriteString(",")
		}
		sb.WriteString(`{"role":"assistant","content":[{"type":"tool_use","id":"` + id + `","name":"search","input":{"q":"query"}}]}`)
		sb.WriteString(",")
		sb.WriteString(`{"role":"user","content":[{"type":"tool_result","tool_use_id":"` + id + `","content":"result ` + strings.Repeat("payload line. ", 12) + `"}]}`)
	}
	sb.WriteString("]}")
	if ask != "" {
		return sb.String()[:sb.Len()-1] + `,"context_management":` + ask + `}`
	}
	return sb.String()
}

const emuAskEdit = `{"edits":[{"type":"clear_tool_uses_20250919","clear_tool_inputs":true,"clear_at_least":{"type":"input_tokens","value":10}}]}`

// localColumnCM keeps the sweep deterministic in tests: no gate, a tiny floor.
// The two columns are economics, not cache presence (design section 6).
const localColumnCM = `
    context_management:
      mode: on
      defaults:
        column: local
        floor_tokens: 10
        keep_recent: 3
`

// A route whose capability names clear_tool_uses CARRIES the client's edit and
// is never emulated: the entry survives in the forwarded body and no marker
// appears. A route declaring no native support EMULATES: the entry is stripped
// and old tool results carry the marker. One clearing pass per request, on
// both routes.
func TestEmulationOnePassPerRequestNativeVsNoNative(t *testing.T) {
	nativeUp := &emuUpstream{}
	nativeSrv, _, nativeTel := newEmuProxy(t, nativeUp, "anthropic",
		"    default_capabilities:\n      context_editing: [clear_tool_uses]\n", localColumnCM)
	noNativeUp := &emuUpstream{}
	noNativeSrv, _, noNativeTel := newEmuProxy(t, noNativeUp, "anthropic",
		"    default_capabilities:\n      context_editing: []\n", localColumnCM)

	body := emuAnthropicBody("virtual/emu-m", 5, emuAskEdit)

	resp, err := http.Post(nativeSrv.URL+"/v1/messages", "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	io.Copy(io.Discard, resp.Body)
	resp.Body.Close()
	if resp.StatusCode != 200 {
		t.Fatalf("native route: want 200, got %d", resp.StatusCode)
	}
	nativeFwd := nativeUp.lastBody(t)
	if !strings.Contains(nativeFwd, "clear_tool_uses_20250919") {
		t.Errorf("native route: the client's entry must be carried, forwarded body lost it")
	}
	if strings.Contains(nativeFwd, dialect.ToolResultClearedMarker) {
		t.Errorf("native route: marv must not emulate, but the marker appears")
	}
	// The native route carries the ask: the record says carried with a native
	// context source, never emulated.
	if recs := nativeTel.RingBuffer().Recent(1); len(recs) != 1 ||
		recs[0].ContextManagement != telemetry.ContextManagementCarried ||
		recs[0].ContextSource != telemetry.ContextSourceNative {
		t.Errorf("native route: want carried + native source, got %+v", recs)
	}

	resp2, err := http.Post(noNativeSrv.URL+"/v1/messages", "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	noNativeRespBody, _ := io.ReadAll(resp2.Body)
	resp2.Body.Close()
	if resp2.StatusCode != 200 {
		t.Fatalf("no-native route: want 200, got %d", resp2.StatusCode)
	}
	noNativeFwd := noNativeUp.lastBody(t)
	if strings.Contains(noNativeFwd, "context_management") {
		t.Errorf("no-native route: the emulated entry must be stripped from the forwarded body")
	}
	// Newest 3 completed results survive; with 5 results and clear_tool_inputs,
	// the two oldest are cleared.
	if got := strings.Count(noNativeFwd, dialect.ToolResultClearedMarker); got != 2 {
		t.Errorf("no-native route: want 2 cleared results, got %d", got)
	}
	// The client asked, non-streaming: the synthesised applied_edits report
	// goes in the response body.
	if !strings.Contains(string(noNativeRespBody), "applied_edits") {
		t.Errorf("no-native route: asked client must get applied_edits in the body: %s", noNativeRespBody)
	}
	// Header and decision record.
	if h := resp2.Header.Get("X-Marv-Context-Management"); !strings.HasPrefix(h, "cleared=2;tokens=") {
		t.Errorf("no-native route: header = %q, want cleared=2;tokens=<n>", h)
	}
	recs := noNativeTel.RingBuffer().Recent(1)
	if len(recs) != 1 {
		t.Fatalf("want one decision record, got %d", len(recs))
	}
	rec := recs[0]
	if rec.ContextSource != telemetry.ContextSourceEmulated {
		t.Errorf("record context_source = %q, want emulated", rec.ContextSource)
	}
	if rec.ClearedToolUses != 2 {
		t.Errorf("record cleared_tool_uses = %d, want 2", rec.ClearedToolUses)
	}
	if rec.ClearedInputTokens <= 0 {
		t.Errorf("record cleared_input_tokens = %d, want > 0", rec.ClearedInputTokens)
	}
}

// An openai-upstream route emulates on the OpenAI wire: role:"tool" contents
// carry the marker and the paired tool_calls arguments are emptied when the
// client asked clear_tool_inputs.
func TestEmulationOpenAIUpstreamRoute(t *testing.T) {
	up := &emuUpstream{answer: `{"id":"chatcmpl-1","object":"chat.completion","model":"m","choices":[{"index":0,"message":{"role":"assistant","content":"Hello"},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}}`}
	srv, _, _ := newEmuProxy(t, up, "openai", "", localColumnCM)
	var sb strings.Builder
	sb.WriteString(`{"model":"virtual/emu-m","messages":[`)
	for i := range 4 {
		id := "call" + string(rune('0'+i))
		if i > 0 {
			sb.WriteString(",")
		}
		sb.WriteString(`{"role":"assistant","tool_calls":[{"id":"` + id + `","type":"function","function":{"name":"search","arguments":"{\"q\":\"query\"}"}}]},`)
		sb.WriteString(`{"role":"tool","tool_call_id":"` + id + `","content":"result ` + strings.Repeat("payload line. ", 12) + `"}`)
	}
	sb.WriteString(`],"context_management":` + emuAskEdit + `}`)
	resp, err := http.Post(srv.URL+"/v1/chat/completions", "application/json", strings.NewReader(sb.String()))
	if err != nil {
		t.Fatal(err)
	}
	io.Copy(io.Discard, resp.Body)
	resp.Body.Close()
	if resp.StatusCode != 200 {
		t.Fatalf("want 200, got %d", resp.StatusCode)
	}
	fwd := up.lastBody(t)
	if strings.Contains(fwd, "context_management") {
		t.Errorf("the emulated entry must be stripped from the forwarded body")
	}
	if got := strings.Count(fwd, dialect.ToolResultClearedMarker); got != 1 {
		t.Errorf("want 1 cleared tool message (newest 3 kept), got %d in %s", got, fwd)
	}
	if !strings.Contains(fwd, `"arguments":"{}"`) {
		t.Errorf("cleared_tool_inputs must empty the paired arguments: %s", fwd)
	}
}

// A local:true route with mode allow emulates when the client asked, and does
// not when it did not (allow gates emulation on the client's ask). Mode off
// would carry and never emulate; the ratchet tests live in the router package.
func TestEmulationLocalRouteAllowGatesOnClientAsk(t *testing.T) {
	up := &emuUpstream{}
	srv := httptest.NewServer(up.handler(t))
	t.Cleanup(srv.Close)
	rawYAML := `
version: 2
server:
  allow_anonymous: true
providers:
  loc:
    endpoint:
      dialects: [anthropic]
      base_url: ` + srv.URL + `
    local: true
    keys: ["sk-test"]
    passthrough: ["m"]
    context_management:
      mode: allow
      defaults:
        floor_tokens: 10
        keep_recent: 3
virtual_providers:
  virtual:
    models:
      loc-m:
        type: simple
        route:
          target: loc/m
`
	cfg, err := config.Load([]byte(rawYAML), config.LoadOptions{})
	if err != nil {
		t.Fatalf("config load: %v", err)
	}
	cat, err := catalog.New(cfg, nil)
	if err != nil {
		t.Fatalf("catalog: %v", err)
	}
	cat.RefreshAll(t.Context())
	rt, err := router.New(cfg, cat, nil)
	if err != nil {
		t.Fatalf("router: %v", err)
	}
	tel := telemetry.New(cfg.Telemetry, nil)
	s := httptest.NewServer(New(rt, cat, tel).DataHandler())
	t.Cleanup(s.Close)

	post := func(body string) *http.Response {
		t.Helper()
		resp, err := http.Post(s.URL+"/v1/messages", "application/json", strings.NewReader(body))
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { resp.Body.Close() })
		return resp
	}

	// Client did not ask: allow must not emulate.
	resp := post(emuAnthropicBody("virtual/loc-m", 5, ""))
	io.Copy(io.Discard, resp.Body)
	if resp.StatusCode != 200 {
		t.Fatalf("want 200, got %d", resp.StatusCode)
	}
	if strings.Contains(up.lastBody(t), dialect.ToolResultClearedMarker) {
		t.Errorf("mode allow without a client ask must not emulate")
	}

	// Client asked: emulate.
	resp2 := post(emuAnthropicBody("virtual/loc-m", 5, emuAskEdit))
	io.Copy(io.Discard, resp2.Body)
	if resp2.StatusCode != 200 {
		t.Fatalf("want 200, got %d", resp2.StatusCode)
	}
	if !strings.Contains(up.lastBody(t), dialect.ToolResultClearedMarker) {
		t.Errorf("mode allow with a client ask must emulate on a local route")
	}
}

// A 200 answer whose body is JSON "null" must not panic the report injection:
// the nil-map guard returns the body unchanged and the request still commits.
func TestEmulationNullResponseBodyNoPanic(t *testing.T) {
	up := &emuUpstream{answer: `null`}
	srv, _, _ := newEmuProxy(t, up, "anthropic",
		"    default_capabilities:\n      context_editing: []\n", localColumnCM)
	body := emuAnthropicBody("virtual/emu-m", 5, emuAskEdit)
	resp, err := http.Post(srv.URL+"/v1/messages", "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	respBody, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if resp.StatusCode != 200 {
		t.Fatalf("want 200, got %d: %s", resp.StatusCode, respBody)
	}
	if strings.Contains(string(up.lastBody(t)), dialect.ToolResultClearedMarker) == false {
		t.Errorf("the forwarded body should still carry the emulation marker")
	}
}

// A chat-shaped request to a Responses-wire upstream (chat_completions: false)
// must NOT have its clear_tool_uses entry stripped by the emulation plan: the
// wire cannot run the pass, so WI-14's named 400 has to fire on what the body
// still carries, and the upstream must never be asked.
func TestEmulationPlanSkippedForResponsesWire(t *testing.T) {
	up := &emuUpstream{}
	srv, _, _ := newEmuProxy(t, up, "openai",
		"    default_capabilities:\n      chat_completions: false\n      context_editing: []\n", localColumnCM)
	body := `{"model":"virtual/emu-m","messages":[{"role":"user","content":"hi"}],"context_management":` + emuAskEdit + `}`
	resp, err := http.Post(srv.URL+"/v1/chat/completions", "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	respBody, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if resp.StatusCode != http.StatusBadRequest {
		t.Fatalf("want a named 400, got %d: %s", resp.StatusCode, respBody)
	}
	if !strings.Contains(string(respBody), "context_management") {
		t.Errorf("400 does not name context_management: %s", respBody)
	}
	up.mu.Lock()
	asked := len(up.bodies)
	up.mu.Unlock()
	if asked != 0 {
		t.Errorf("upstream was asked despite the refusal (%d requests)", asked)
	}
}

// The wire gate must skip only the candidate that cannot serve: a virtual model
// whose primary is a Responses-wire model and whose fallback is an Anthropic
// model still carries the ask on the fallback (200), with the edit intact in
// the forwarded body and the Responses-wire upstream never asked.
func TestEmulationMixedPlanAnthropicFallbackServes(t *testing.T) {
	up := &emuUpstream{}
	srv := httptest.NewServer(up.handler(t))
	t.Cleanup(srv.Close)
	rawYAML := `
version: 2
server:
  allow_anonymous: true
providers:
  resp:
    endpoint:
      dialects: [openai]
      base_url: ` + srv.URL + `
    local: false
    keys: ["sk-test"]
    passthrough: ["m"]
    default_capabilities:
      chat_completions: false
      context_editing: []
  anth:
    endpoint:
      dialects: [anthropic]
      base_url: ` + srv.URL + `
    local: false
    keys: ["sk-test"]
    passthrough: ["m"]
virtual_providers:
  virtual:
    models:
      emu-m:
        type: simple
        route:
          target: resp/m
          fallbacks:
            - target: anth/m
              weight: 100`
	cfg, err := config.Load([]byte(rawYAML), config.LoadOptions{})
	if err != nil {
		t.Fatalf("config load: %v\n%s", err, rawYAML)
	}
	cat, err := catalog.New(cfg, nil)
	if err != nil {
		t.Fatalf("catalog: %v", err)
	}
	cat.RefreshAll(t.Context())
	rt, err := router.New(cfg, cat, nil)
	if err != nil {
		t.Fatalf("router: %v", err)
	}
	tel := telemetry.New(cfg.Telemetry, nil)
	s := New(rt, cat, tel)
	srv2 := httptest.NewServer(s.DataHandler())
	t.Cleanup(srv2.Close)

	body := `{"model":"virtual/emu-m","messages":[{"role":"user","content":"hi"}],"context_management":` + emuAskEdit + `}`
	resp, err := http.Post(srv2.URL+"/v1/chat/completions", "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	respBody, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if resp.StatusCode != 200 {
		t.Fatalf("want 200 from the Anthropic fallback, got %d: %s", resp.StatusCode, respBody)
	}
	up.mu.Lock()
	bodies := append([]string(nil), up.bodies...)
	up.mu.Unlock()
	if len(bodies) != 1 {
		t.Fatalf("want exactly one upstream request (the fallback), got %d: %v", len(bodies), bodies)
	}
	if !strings.Contains(bodies[0], "context_management") || !strings.Contains(bodies[0], "clear_tool_uses_20250919") {
		t.Errorf("fallback body should carry the edit intact: %s", bodies[0])
	}
	if strings.Contains(bodies[0], dialect.ToolResultClearedMarker) {
		t.Errorf("the fallback carried natively; marv must not have emulated: %s", bodies[0])
	}
}

// /v1/responses is relay-only and never emulated: the pass must not touch the
// body on a mode-on route.
func TestEmulationLeavesResponsesUntouched(t *testing.T) {
	up := &emuUpstream{answer: `{"id":"resp_1","object":"response","model":"m","status":"completed","output":[]}`}
	srv, _, _ := newEmuProxy(t, up, "openai", "", localColumnCM)
	body := `{"model":"virtual/emu-m","input":[{"role":"user","content":"hello"}],"context_management":` + emuAskEdit + `}`
	resp, err := http.Post(srv.URL+"/v1/responses", "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	io.Copy(io.Discard, resp.Body)
	resp.Body.Close()
	if resp.StatusCode != 200 {
		t.Fatalf("want 200, got %d", resp.StatusCode)
	}
	fwd := up.lastBody(t)
	if strings.Contains(fwd, dialect.ToolResultClearedMarker) {
		t.Errorf("/v1/responses must never be emulated, but the marker appears")
	}
	if !strings.Contains(fwd, "clear_tool_uses_20250919") {
		t.Errorf("/v1/responses must relay the client's context_management untouched")
	}
}

// /v1/messages/count_tokens counts the post-clearing body: the upstream sees
// the marker, not the original tool results.
func TestCountTokensCountsPostClearingBody(t *testing.T) {
	up := &emuUpstream{answer: `{"input_tokens":42}`}
	srv, _, _ := newEmuProxy(t, up, "anthropic",
		"    default_capabilities:\n      context_editing: []\n", localColumnCM)
	body := emuAnthropicBody("virtual/emu-m", 5, emuAskEdit)
	resp, err := http.Post(srv.URL+"/v1/messages/count_tokens", "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	respBody, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if resp.StatusCode != 200 {
		t.Fatalf("want 200, got %d: %s", resp.StatusCode, respBody)
	}
	fwd := up.lastBody(t)
	if !strings.Contains(fwd, dialect.ToolResultClearedMarker) {
		t.Errorf("count_tokens must count the post-clearing body; forwarded: %s", fwd)
	}
	// The two oldest results are cleared; the newest 3 (keep window) keep their
	// content, so assert per result rather than for the whole body.
	if strings.Contains(fwd[:strings.Index(fwd, "\"tu2\"")], "payload line.") {
		t.Errorf("count_tokens forwarded an uncleared old tool result: %s", fwd)
	}
}

// Emulation never fails a request: a body the pass cannot parse is forwarded
// unchanged, the failure is logged and recorded, and the request still goes
// out. The helper-level pin is direct; the request-level pin runs the same
// body through the full proxy.
func TestEmulationNeverFailsRequest(t *testing.T) {
	up := &emuUpstream{}
	srv, s, tel := newEmuProxy(t, up, "anthropic",
		"    default_capabilities:\n      context_editing: []\n", localColumnCM)

	// Helper level: an unparseable messages field must report failure and
	// return the body byte-for-byte unchanged.
	bad := []byte(`{"model":"virtual/emu-m","messages":"not-an-array"}`)
	res, failed := s.runContextEmulation(contextEmulationPlan{
		Run:     true,
		Body:    bad,
		Options: dialect.ContextEmulateOptions{Wire: "anthropic"},
	}, bad, "test-req", "up/m")
	if !failed {
		t.Errorf("unparseable body must report failure, got %+v", res)
	}
	if string(res.Body) != string(bad) {
		t.Errorf("failed pass must return the body unchanged, got %s", res.Body)
	}

	// Request level: the same body through the full proxy. The model rewrite
	// succeeds, the pass fails, and the request still commits: the upstream is
	// asked with the body unchanged (no marker, messages still a string), the
	// answer is 200, and the decision record names the failure.
	resp, err := http.Post(srv.URL+"/v1/messages", "application/json", strings.NewReader(string(bad)))
	if err != nil {
		t.Fatal(err)
	}
	io.Copy(io.Discard, resp.Body)
	resp.Body.Close()
	if resp.StatusCode != 200 {
		t.Fatalf("failed pass must not fail the request: got %d", resp.StatusCode)
	}
	fwd := up.lastBody(t)
	if strings.Contains(fwd, dialect.ToolResultClearedMarker) || !strings.Contains(fwd, `"messages":"not-an-array"`) {
		t.Errorf("failed pass must forward the body unchanged: %s", fwd)
	}
	recs := tel.RingBuffer().Recent(1)
	if len(recs) != 1 || !strings.Contains(recs[0].ContextManagement, "emulated=failed") {
		t.Errorf("record must name the failed pass, got %+v", recs)
	}
}

// tool_use.input is emptied ONLY when the client asked clear_tool_inputs: a
// client ask with the flag empties the paired input, and the mode-on default
// ask (no context_management at all) clears content but leaves inputs intact.
func TestEmulationClearInputsOnlyWhenClientAsked(t *testing.T) {
	up := &emuUpstream{}
	srv, _, _ := newEmuProxy(t, up, "anthropic",
		"    default_capabilities:\n      context_editing: []\n", localColumnCM)

	// Client asked WITHOUT clear_tool_inputs: content clears, inputs survive.
	askNoInputs := `{"edits":[{"type":"clear_tool_uses_20250919","clear_at_least":{"type":"input_tokens","value":10}}]}`
	resp, err := http.Post(srv.URL+"/v1/messages", "application/json", strings.NewReader(emuAnthropicBody("virtual/emu-m", 5, askNoInputs)))
	if err != nil {
		t.Fatal(err)
	}
	io.Copy(io.Discard, resp.Body)
	resp.Body.Close()
	if resp.StatusCode != 200 {
		t.Fatalf("want 200, got %d", resp.StatusCode)
	}
	fwd := up.lastBody(t)
	if !strings.Contains(fwd, dialect.ToolResultClearedMarker) {
		t.Fatalf("want a sweep, forwarded: %s", fwd)
	}
	if strings.Contains(fwd, `"input":{}`) {
		t.Errorf("inputs must survive when the client did not ask clear_tool_inputs: %s", fwd)
	}

	// Mode-on default ask (no context_management): content clears, inputs intact.
	resp2, err := http.Post(srv.URL+"/v1/messages", "application/json", strings.NewReader(emuAnthropicBody("virtual/emu-m", 5, "")))
	if err != nil {
		t.Fatal(err)
	}
	io.Copy(io.Discard, resp2.Body)
	resp2.Body.Close()
	if resp2.StatusCode != 200 {
		t.Fatalf("want 200, got %d", resp2.StatusCode)
	}
	fwd2 := up.lastBody(t)
	if !strings.Contains(fwd2, dialect.ToolResultClearedMarker) {
		t.Fatalf("mode on must sweep without a client ask, forwarded: %s", fwd2)
	}
	if strings.Contains(fwd2, `"input":{}`) {
		t.Errorf("the default ask must NOT clear inputs: %s", fwd2)
	}

	// Client asked WITH clear_tool_inputs: the paired inputs are emptied.
	resp3, err := http.Post(srv.URL+"/v1/messages", "application/json", strings.NewReader(emuAnthropicBody("virtual/emu-m", 5, emuAskEdit)))
	if err != nil {
		t.Fatal(err)
	}
	io.Copy(io.Discard, resp3.Body)
	resp3.Body.Close()
	if resp3.StatusCode != 200 {
		t.Fatalf("want 200, got %d", resp3.StatusCode)
	}
	fwd3 := up.lastBody(t)
	if !strings.Contains(fwd3, `"input":{}`) {
		t.Errorf("clear_tool_inputs must empty the paired inputs: %s", fwd3)
	}
}

// Replay after restart is byte-identical: the pass is a pure function of the
// body plus route config, so two fresh proxies over the same config forward
// the same bytes.
func TestEmulationReplayAfterRestartByteEqual(t *testing.T) {
	up1 := &emuUpstream{}
	srv1, _, _ := newEmuProxy(t, up1, "anthropic",
		"    default_capabilities:\n      context_editing: []\n", localColumnCM)
	up2 := &emuUpstream{}
	srv2, _, _ := newEmuProxy(t, up2, "anthropic",
		"    default_capabilities:\n      context_editing: []\n", localColumnCM)
	body := emuAnthropicBody("virtual/emu-m", 5, emuAskEdit)
	post := func(url string) {
		t.Helper()
		resp, err := http.Post(url+"/v1/messages", "application/json", strings.NewReader(body))
		if err != nil {
			t.Fatal(err)
		}
		io.Copy(io.Discard, resp.Body)
		resp.Body.Close()
		if resp.StatusCode != 200 {
			t.Fatalf("want 200, got %d", resp.StatusCode)
		}
	}
	post(srv1.URL)
	post(srv2.URL)
	if up1.lastBody(t) != up2.lastBody(t) {
		t.Errorf("replay after restart is not byte-identical")
	}
}

// Mode on emulates even when the client sent no context_management at all, as
// though a default clear_tool_uses ask had been made (design section 4.1).
func TestEmulationModeOnWithoutClientAsk(t *testing.T) {
	up := &emuUpstream{}
	srv, _, tel := newEmuProxy(t, up, "anthropic",
		"    default_capabilities:\n      context_editing: []\n", localColumnCM)
	body := emuAnthropicBody("virtual/emu-m", 5, "")
	resp, err := http.Post(srv.URL+"/v1/messages", "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	respBody, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if resp.StatusCode != 200 {
		t.Fatalf("want 200, got %d: %s", resp.StatusCode, respBody)
	}
	if !strings.Contains(up.lastBody(t), dialect.ToolResultClearedMarker) {
		t.Errorf("mode on must emulate without a client ask")
	}
	// The client did not ask: no applied_edits body key (strict validators),
	// the report travels on the header and the decision record instead.
	if strings.Contains(string(respBody), "applied_edits") {
		t.Errorf("a client that did not ask must not get the body key")
	}
	if h := resp.Header.Get("X-Marv-Context-Management"); !strings.HasPrefix(h, "cleared=") {
		t.Errorf("header = %q, want cleared=<n>;tokens=<n>", h)
	}
	recs := tel.RingBuffer().Recent(1)
	if len(recs) != 1 || recs[0].ContextSource != telemetry.ContextSourceEmulated {
		t.Errorf("record must say emulated: %+v", recs)
	}
}

// cacheReadTokensFromResponse reads the upstream engine's own cache-read
// counter from the three response shapes marv documents: llama.cpp
// timings.cache_n, Ollama prompt_eval_cached_count, and vLLM
// usage.prompt_tokens_details.cached_tokens. Absent or malformed bodies report
// false; the first shape present wins.
func TestCacheReadTokensFromResponse(t *testing.T) {
	for _, tc := range []struct {
		name string
		body string
		want int
		ok   bool
	}{
		{"llama.cpp timings.cache_n", `{"timings":{"cache_n":1234,"prompt_n":50}}`, 1234, true},
		{"ollama prompt_eval_cached_count", `{"prompt_eval_count":50,"prompt_eval_cached_count":777}`, 777, true},
		{"vllm usage.prompt_tokens_details.cached_tokens", `{"usage":{"prompt_tokens":900,"prompt_tokens_details":{"cached_tokens":640}}}`, 640, true},
		{"zero is a value, not an absence", `{"timings":{"cache_n":0}}`, 0, true},
		{"no counter", `{"id":"msg_1","usage":{"input_tokens":10}}`, 0, false},
		{"malformed body", `not json`, 0, false},
		{"null body", `null`, 0, false},
	} {
		n, ok := cacheReadTokensFromResponse([]byte(tc.body))
		if n != tc.want || ok != tc.ok {
			t.Errorf("%s: got (%d, %v), want (%d, %v)", tc.name, n, ok, tc.want, tc.ok)
		}
	}
}

// The synthesised report MERGES with an existing applied_edits report: a
// client that asked clear_thinking + clear_tool_uses on a no-native route
// keeps the upstream's report for clear_thinking alongside marv's synthesized
// clear_tool_uses entry, and both type names survive.
func TestEmulationAppliedEditsMerge(t *testing.T) {
	up := &emuUpstream{answer: `{"id":"msg_1","type":"message","role":"assistant","model":"m","content":[{"type":"text","text":"Hello"}],"stop_reason":"end_turn","usage":{"input_tokens":10,"output_tokens":5},"context_management":{"applied_edits":[{"type":"clear_thinking_20251015","cleared_thinking_turns":1}]}}`}
	srv, _, _ := newEmuProxy(t, up, "anthropic",
		"    default_capabilities:\n      context_editing: []\n", localColumnCM)
	ask := `{"edits":[{"type":"clear_thinking_20251015","keep":{"type":"thinking_turns","value":1}},{"type":"clear_tool_uses_20250919","clear_tool_inputs":true,"clear_at_least":{"type":"input_tokens","value":10}}]}`
	body := emuAnthropicBody("virtual/emu-m", 5, ask)
	resp, err := http.Post(srv.URL+"/v1/messages", "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	respBody, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if resp.StatusCode != 200 {
		t.Fatalf("want 200, got %d: %s", resp.StatusCode, respBody)
	}
	var out struct {
		ContextManagement struct {
			AppliedEdits []struct {
				Type string `json:"type"`
			} `json:"applied_edits"`
		} `json:"context_management"`
	}
	if err := json.Unmarshal(respBody, &out); err != nil {
		t.Fatalf("decode response: %v (%s)", err, respBody)
	}
	var sawThinking, sawToolUses bool
	for _, e := range out.ContextManagement.AppliedEdits {
		if e.Type == "clear_thinking_20251015" {
			sawThinking = true
		}
		if e.Type == dialect.ClearToolUsesEditType {
			sawToolUses = true
		}
	}
	if !sawThinking {
		t.Errorf("the upstream's clear_thinking report must survive the merge: %s", respBody)
	}
	if !sawToolUses {
		t.Errorf("marv's synthesized clear_tool_uses report is missing: %s", respBody)
	}
}
