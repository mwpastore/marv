package control

import (
	"context"
	"encoding/json"
	"fmt"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/modelcontextprotocol/go-sdk/mcp"
	"github.com/mwpastore/marv/internal/catalog"
	"github.com/mwpastore/marv/internal/config"
	"github.com/mwpastore/marv/internal/router"
	"github.com/mwpastore/marv/internal/telemetry"
)

// probeUpstream is the fake model server behind setupProbeControl.
type probeUpstream struct {
	fail atomic.Bool  // answer chat requests with 500
	open atomic.Int32 // connections not yet closed
}

// setupProbeControl serves a control plane over one vLLM-like model, p/m, whose
// server answers every chat request with "ok" once release is closed.
func setupProbeControl(t *testing.T, release <-chan struct{}) (*httptest.Server, *Manager, *probeUpstream) {
	t.Helper()
	pu := &probeUpstream{}
	upstream := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/v1/chat/completions" && pu.fail.Load() {
			http.Error(w, "boom", http.StatusInternalServerError)
			return
		}
		switch r.URL.Path {
		case "/v1/models":
			_, _ = w.Write([]byte(`{"data":[{"id":"m","max_model_len":4096}]}`))
		case "/v1/chat/completions":
			select {
			case <-release:
			case <-r.Context().Done():
				return
			}
			_, _ = w.Write([]byte(`{"choices":[{"finish_reason":"stop","message":{"content":"ok"}}],"usage":{"prompt_tokens":5,"completion_tokens":2}}`))
		default:
			http.NotFound(w, r)
		}
	}))
	upstream.Config.ConnState = func(_ net.Conn, st http.ConnState) {
		switch st {
		case http.StateNew:
			pu.open.Add(1)
		case http.StateClosed, http.StateHijacked:
			pu.open.Add(-1)
		}
	}
	upstream.Start()
	t.Cleanup(upstream.Close)

	cfg, err := config.Load([]byte(`
version: 2
server: { allow_anonymous: true, admin_key: test-admin-secret }
control_plane: { rest_enabled: true, mcp_enabled: true }
providers:
  p:
    endpoint: { engine: vllm, dialects: [openai], base_url: `+upstream.URL+` }
    local: true
    discover: true
    passthrough: ["*"]
virtual_providers:
  virtual:
    models:
      v: { type: simple, route: { target: p/m } }
`), config.LoadOptions{})
	if err != nil {
		t.Fatalf("load config: %v", err)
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
	mgr, err := NewManager(cfg, rt, cat, telemetry.New(cfg.Telemetry, nil))
	if err != nil {
		t.Fatalf("manager: %v", err)
	}
	mux := http.NewServeMux()
	mgr.RegisterRoutes(mux, func(h http.HandlerFunc) http.HandlerFunc { return h })
	srv := httptest.NewServer(mux)
	t.Cleanup(srv.Close)
	return srv, mgr, pu
}

func postProbe(t *testing.T, base, model, contentType, body string) (int, map[string]any) {
	t.Helper()
	req, _ := http.NewRequest(http.MethodPost, base+"/admin/v1/probe/"+model, strings.NewReader(body))
	if contentType != "" {
		req.Header.Set("Content-Type", contentType)
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("POST: %v", err)
	}
	defer resp.Body.Close()
	var out map[string]any
	_ = json.NewDecoder(resp.Body).Decode(&out)
	return resp.StatusCode, out
}

func TestProbeEndpoint(t *testing.T) {
	release := make(chan struct{})
	close(release)
	srv, mgr, _ := setupProbeControl(t, release)

	// The model ID carries a slash: the rest of the path is the model.
	status, out := postProbe(t, srv.URL, "p/m", "application/json", "")
	if status != http.StatusOK {
		t.Fatalf("probe: %d %v", status, out)
	}
	report, _ := out["report"].(map[string]any)
	if report["model"] != "p/m" || report["error"] != nil || len(report["checks"].([]any)) == 0 {
		t.Fatalf("report = %v", report)
	}
	if audit := mgr.AuditLog(1); len(audit) != 1 || audit[0].Action != "probe_capabilities" || audit[0].Detail != "p/m" || audit[0].Actor != "rest" {
		t.Fatalf("audit = %+v", audit)
	}

	for _, tc := range []struct {
		model, contentType, body string
		want                     int
	}{
		{"p/nope", "application/json", "{}", http.StatusNotFound},
		{"virtual/v", "application/json", "{}", http.StatusBadRequest},
		{"p/m", "application/json", `{"timeout":"soon"}`, http.StatusBadRequest},
		{"p/m", "application/json", `{"timeout":"3h"}`, http.StatusBadRequest},
		{"p/m", "", "{}", http.StatusUnsupportedMediaType},
	} {
		if status, out := postProbe(t, srv.URL, tc.model, tc.contentType, tc.body); status != tc.want {
			t.Errorf("%s %q %s: %d %v, want %d", tc.model, tc.contentType, tc.body, status, out, tc.want)
		}
	}
}

func TestProbeEndpointRunsOneAtATime(t *testing.T) {
	release := make(chan struct{})
	srv, mgr, _ := setupProbeControl(t, release)

	done := make(chan int)
	go func() {
		status, _ := postProbe(t, srv.URL, "p/m", "application/json", "{}")
		done <- status
	}()
	// The first probe holds the lock from before its audit entry until it returns.
	deadline := time.Now().Add(5 * time.Second)
	for len(mgr.AuditLog(1)) == 0 {
		if time.Now().After(deadline) {
			t.Fatal("first probe never started")
		}
		time.Sleep(10 * time.Millisecond)
	}
	if status, out := postProbe(t, srv.URL, "p/m", "application/json", "{}"); status != http.StatusConflict {
		t.Errorf("second probe: %d %v, want 409", status, out)
	}
	close(release)
	if status := <-done; status != http.StatusOK {
		t.Errorf("first probe: %d", status)
	}
}

func TestProbeMCPToolIsNotReadOnly(t *testing.T) {
	release := make(chan struct{})
	close(release)
	srv, _, _ := setupProbeControl(t, release)
	ctx := context.Background()

	has := func(endpoint string) (*mcp.ClientSession, bool) {
		client := mcp.NewClient(&mcp.Implementation{Name: "test", Version: "0"}, nil)
		s, err := client.Connect(ctx, &mcp.StreamableClientTransport{Endpoint: srv.URL + endpoint}, nil)
		if err != nil {
			t.Fatalf("connect %s: %v", endpoint, err)
		}
		tools, err := s.ListTools(ctx, &mcp.ListToolsParams{})
		if err != nil {
			t.Fatalf("list %s: %v", endpoint, err)
		}
		for _, tool := range tools.Tools {
			if tool.Name == "marv_probe_capabilities" {
				return s, true
			}
		}
		return s, false
	}
	ro, found := has("/mcp/readonly")
	defer ro.Close()
	if found {
		t.Error("marv_probe_capabilities is on the read-only endpoint; it spends tokens")
	}
	s, found := has("/mcp")
	defer s.Close()
	if !found {
		t.Fatal("marv_probe_capabilities missing from /mcp")
	}
	res, err := s.CallTool(ctx, &mcp.CallToolParams{Name: "marv_probe_capabilities", Arguments: map[string]any{"model": "p/m", "timeout": "10s"}})
	if err != nil || res.IsError {
		t.Fatalf("call: %+v %v", res, err)
	}
	raw, _ := json.Marshal(res.StructuredContent)
	if !strings.Contains(string(raw), `"model":"p/m"`) {
		t.Errorf("structured content = %s", raw)
	}
}

// A probe that cannot finish is a failure to the caller, with the report saying
// how far it got.
func TestFailedProbeIsAnError(t *testing.T) {
	release := make(chan struct{})
	close(release)
	srv, _, pu := setupProbeControl(t, release)
	pu.fail.Store(true)

	status, out := postProbe(t, srv.URL, "p/m", "application/json", "{}")
	report, _ := out["report"].(map[string]any)
	if status != http.StatusBadGateway || !strings.Contains(fmt.Sprint(report["error"]), "baseline") {
		t.Fatalf("REST: %d %v, want 502 with the report's error", status, out)
	}

	ctx := context.Background()
	client := mcp.NewClient(&mcp.Implementation{Name: "test", Version: "0"}, nil)
	s, err := client.Connect(ctx, &mcp.StreamableClientTransport{Endpoint: srv.URL + "/mcp"}, nil)
	if err != nil {
		t.Fatalf("connect: %v", err)
	}
	defer s.Close()
	res, err := s.CallTool(ctx, &mcp.CallToolParams{Name: "marv_probe_capabilities", Arguments: map[string]any{"model": "p/m"}})
	if err != nil || !res.IsError {
		t.Fatalf("MCP: %+v %v, want an error result", res, err)
	}
	raw, _ := json.Marshal(res.Content)
	if !strings.Contains(string(raw), "baseline chat request failed") {
		t.Errorf("MCP error content = %s, want the report", raw)
	}
	res, err = s.CallTool(ctx, &mcp.CallToolParams{Name: "marv_probe_capabilities", Arguments: map[string]any{"model": "p/m", "timeout": "1h"}})
	if err != nil || !res.IsError {
		t.Errorf("MCP timeout over the cap: %+v %v, want an error result", res, err)
	}
}

// The server outlives its probes, so a probe must not leave connections open.
func TestProbeClosesItsConnections(t *testing.T) {
	release := make(chan struct{})
	close(release)
	srv, _, pu := setupProbeControl(t, release)
	before := pu.open.Load() // discovery's own keep-alive connections

	if status, out := postProbe(t, srv.URL, "p/m", "application/json", "{}"); status != http.StatusOK {
		t.Fatalf("probe: %d %v", status, out)
	}
	deadline := time.Now().Add(5 * time.Second)
	for pu.open.Load() > before {
		if time.Now().After(deadline) {
			t.Fatalf("%d upstream connections open after the probe, %d before", pu.open.Load(), before)
		}
		time.Sleep(10 * time.Millisecond)
	}
}
