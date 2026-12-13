package catalog

import (
	"context"
	"net/http"
	"net/http/httptest"
	"sync"
	"testing"

	"github.com/mwpastore/marv/internal/config"
)

// geminiUpstream serves the two model lists of the Gemini API: the
// OpenAI-compatibility one (bearer token) and the native one (x-goog-api-key).
func geminiUpstream(t *testing.T, native http.HandlerFunc) (*httptest.Server, func() []string) {
	t.Helper()
	var mu sync.Mutex
	var seen []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		seen = append(seen, r.URL.Path+"?"+r.URL.RawQuery+" bearer="+r.Header.Get("Authorization")+" goog="+r.Header.Get("x-goog-api-key"))
		mu.Unlock()
		switch r.URL.Path {
		case "/v1beta/openai/v1/models":
			w.Write([]byte(`{"object":"list","data":[
				{"id":"models/gemini-4-neon","object":"model","owned_by":"google","display_name":"Gemini 4 Neon"},
				{"id":"models/gemma-4-31b-it","object":"model","owned_by":"google"},
				{"id":"models/gemini-embedding-2","object":"model","owned_by":"google"}]}`))
		case "/v1beta/models":
			native(w, r)
		default:
			http.NotFound(w, r)
		}
	}))
	t.Cleanup(srv.Close)
	return srv, func() []string {
		mu.Lock()
		defer mu.Unlock()
		return append([]string(nil), seen...)
	}
}

func geminiCatalog(t *testing.T, baseURL string) *Catalog {
	t.Helper()
	cfg, err := config.Load([]byte(`
version: 2
server:
  allow_anonymous: true
providers:
  google:
    endpoint:
      engine: gemini
      base_url: `+baseURL+`/v1beta/openai
    keys: ["g-key"]
    passthrough: ["gemini-*", "gemma-*"]
`), config.LoadOptions{})
	if err != nil {
		t.Fatalf("load config: %v", err)
	}
	cat, err := New(cfg, nil)
	if err != nil {
		t.Fatalf("new catalog: %v", err)
	}
	cat.RefreshAll(context.Background())
	return cat
}

func TestGeminiDiscoveryBareIDsAndNativeLimits(t *testing.T) {
	srv, seen := geminiUpstream(t, func(w http.ResponseWriter, r *http.Request) {
		// Two pages, to exercise pageToken.
		if r.URL.Query().Get("pageToken") == "" {
			w.Write([]byte(`{"models":[
				{"name":"models/gemini-4-neon","inputTokenLimit":1048576,"outputTokenLimit":65536,"thinking":true},
				{"name":"models/not-on-the-compat-list","inputTokenLimit":5,"outputTokenLimit":5}],
				"nextPageToken":"p2"}`))
			return
		}
		w.Write([]byte(`{"models":[
			{"name":"models/gemma-4-31b-it","inputTokenLimit":"garbage","outputTokenLimit":8192},
			{"name":"models/gemini-embedding-2","inputTokenLimit":8192,"outputTokenLimit":1}]}`))
	})
	cat := geminiCatalog(t, srv.URL)

	neon, ok := cat.Get("google/gemini-4-neon")
	if !ok {
		t.Fatalf("expected google/gemini-4-neon (bare ID); requests: %v", seen())
	}
	if neon.UpstreamID != "gemini-4-neon" {
		t.Fatalf("upstream ID should be bare, got %q", neon.UpstreamID)
	}
	if _, ok := cat.Get("google/models/gemini-4-neon"); ok {
		t.Fatalf("the models/-prefixed ID must not be listed")
	}
	if _, ok := cat.Get("google/not-on-the-compat-list"); ok {
		t.Fatalf("a model only the native list names must not be added")
	}
	c := neon.Capabilities
	if c == nil || c.ContextWindow == nil || *c.ContextWindow != 1048576 || c.MaxInputTokens == nil || *c.MaxInputTokens != 1048576 ||
		c.MaxOutputTokens == nil || *c.MaxOutputTokens != 65536 || c.Reasoning == nil || !*c.Reasoning {
		t.Fatalf("unexpected gemini-4-neon capabilities: %+v", c)
	}

	gemma, ok := cat.Get("google/gemma-4-31b-it")
	if !ok {
		t.Fatalf("expected google/gemma-4-31b-it")
	}
	// A malformed limit is ignored on its own; an absent `thinking` states nothing.
	if g := gemma.Capabilities; g == nil || g.MaxInputTokens != nil || g.MaxOutputTokens == nil || *g.MaxOutputTokens != 8192 || g.Reasoning != nil {
		t.Fatalf("unexpected gemma capabilities: %+v", g)
	}

	var compat, nativeCalls int
	for _, s := range seen() {
		switch {
		case s == "/v1beta/openai/v1/models? bearer=Bearer g-key goog=":
			compat++
		case s == "/v1beta/models?pageSize=1000 bearer= goog=g-key", s == "/v1beta/models?pageSize=1000&pageToken=p2 bearer= goog=g-key":
			nativeCalls++
		default:
			t.Fatalf("unexpected upstream request %q", s)
		}
	}
	if compat != 1 || nativeCalls != 2 {
		t.Fatalf("expected 1 compat and 2 native list calls, got %d and %d: %v", compat, nativeCalls, seen())
	}
}

func TestGeminiNativeListFailureDoesNotFailDiscovery(t *testing.T) {
	for name, native := range map[string]http.HandlerFunc{
		"http error": func(w http.ResponseWriter, _ *http.Request) { http.Error(w, "nope", http.StatusForbidden) },
		"not json":   func(w http.ResponseWriter, _ *http.Request) { w.Write([]byte(`<html>`)) },
	} {
		srv, _ := geminiUpstream(t, native)
		cat := geminiCatalog(t, srv.URL)
		neon, ok := cat.Get("google/gemini-4-neon")
		if !ok || neon.Status != StatusHealthy {
			t.Fatalf("%s: expected a healthy google/gemini-4-neon, got %+v (found=%v)", name, neon, ok)
		}
	}
}

func TestGeminiNativeModelsURL(t *testing.T) {
	for base, want := range map[string]string{
		config.GeminiDefaultBaseURL:      "https://generativelanguage.googleapis.com/v1beta/models",
		"http://proxy.lab/gemini/openai": "http://proxy.lab/gemini/models",
		"http://proxy.lab/gemini":        "",
	} {
		if got := geminiNativeModelsURL(base); got != want {
			t.Fatalf("geminiNativeModelsURL(%q) = %q, want %q", base, got, want)
		}
	}
}
