package proxy

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/mwpastore/marv/internal/catalog"
	"github.com/mwpastore/marv/internal/config"
	"github.com/mwpastore/marv/internal/router"
	"github.com/mwpastore/marv/internal/telemetry"
)

// Issue #152 pin: /v1/models publishes context_editing in marv_capabilities
// when the provider declares it — a stated-empty set as [] — and omits the
// key entirely when nothing is declared, so a future whitelist cannot
// silently drop the field.
func TestContextEditingPublishesInModelList(t *testing.T) {
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte(`{"data":[{"id":"m"}]}`))
	}))
	defer upstream.Close()

	provider := func(name, caps string) string {
		return "  " + name + ":\n    endpoint:\n      dialects: [openai]\n      base_url: " + upstream.URL + `
    local: false
    keys: ["sk-test"]
    passthrough: ["m"]
    default_capabilities: {` + caps + `}
`
	}
	rawYAML := `
version: 2
server:
  allow_anonymous: true
providers:
` +
		provider("declared", "context_editing: [clear_tool_uses, clear_thinking, compact]") +
		provider("empty", "context_editing: []") +
		provider("bare", "")
	cfg, err := config.Load([]byte(rawYAML), config.LoadOptions{})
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
	resp, err := http.Get(srv.URL + "/v1/models")
	if err != nil {
		t.Fatalf("get models: %v", err)
	}
	body, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("want 200, got %d: %s", resp.StatusCode, body)
	}
	var page struct {
		Data []struct {
			ID               string          `json:"id"`
			MarvCapabilities json.RawMessage `json:"marv_capabilities"`
		} `json:"data"`
	}
	if err := json.Unmarshal(body, &page); err != nil {
		t.Fatalf("decode list: %v (%s)", err, body)
	}
	byID := map[string]json.RawMessage{}
	for _, m := range page.Data {
		byID[m.ID] = m.MarvCapabilities
	}
	caps, ok := byID["declared/m"]
	if !ok {
		t.Fatalf("declared/m not listed: %s", body)
	}
	if !strings.Contains(string(caps), `"context_editing":["clear_tool_uses","clear_thinking","compact"]`) {
		t.Fatalf("declared set must publish verbatim, got %s", caps)
	}
	empty, ok := byID["empty/m"]
	if !ok {
		t.Fatalf("empty/m not listed: %s", body)
	}
	if !strings.Contains(string(empty), `"context_editing":[]`) {
		t.Fatalf("stated-empty must publish \"context_editing\":[], got %s", empty)
	}
	if bare, ok := byID["bare/m"]; ok && strings.Contains(string(bare), "context_editing") {
		t.Fatalf("undeclared must omit the key, got %s", bare)
	}
}
