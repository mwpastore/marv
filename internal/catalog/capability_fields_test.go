package catalog

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"slices"
	"sort"
	"testing"

	"github.com/mwpastore/marv/internal/config"
)

// newUnionTestCatalog builds a catalog with a single provider "p" (openai
// dialect) so tests can seed pr.discovered directly and exercise the read-side
// union (issue #74).
func newUnionTestCatalog(t *testing.T, baseURL string) *Catalog {
	t.Helper()
	if baseURL == "" {
		baseURL = "http://127.0.0.1:1/v1"
	}
	cfg := loadKnownAsConfig(t, fmt.Sprintf(`
version: 2
virtual_keys:
  k1: { name: test, key: vk-1 }
providers:
  p:
    endpoint:
      dialects: [openai]
      base_url: %s
    local: false
    keys: ["k"]
`, baseURL))
	cat, err := New(cfg, nil)
	if err != nil {
		t.Fatalf("new catalog: %v", err)
	}
	return cat
}

// parseListCaps runs one /v1/models body through the real parser and returns
// the single entry's discovered capabilities.
func parseListCaps(t *testing.T, body string) *config.Capabilities {
	t.Helper()
	models, _, _, err := parseModelsResponse([]byte(body))
	if err != nil {
		t.Fatalf("parseModelsResponse: %v", err)
	}
	dm, ok := models["m"]
	if !ok {
		t.Fatalf("expected model %q in parsed list, got %v", "m", models)
	}
	return dm.capabilities
}

func sortedKeys(m map[string]bool) []string {
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}

// TestDiscoverableCapFieldsVendorShapes pins the observed union (issue #74):
// one representative entry per vendor shape, parsed through the REAL parser
// path for that shape, asserting the exact field set the union reports.
func TestDiscoverableCapFieldsVendorShapes(t *testing.T) {
	tests := []struct {
		name string
		caps func(t *testing.T) *config.Capabilities
		want []string
	}{
		{
			// Anthropic Models API: window pair from max_input_tokens, output
			// cap from max_tokens, capabilities object (image_input,
			// structured_outputs, effort, thinking incl. adaptive form, and
			// context_management incl. a stated per-strategy false).
			name: "anthropic",
			caps: func(t *testing.T) *config.Capabilities {
				return parseListCaps(t, `{"data":[{"id":"m","max_input_tokens":200000,"max_tokens":32000,
					"capabilities":{
						"image_input":{"supported":true},
						"structured_outputs":{"supported":true},
						"effort":{"supported":true,"low":{"supported":true},"high":{"supported":true}},
						"thinking":{"supported":true,"types":{"adaptive":{"supported":true}}},
						"context_management":{"supported":true,"clear_tool_uses_20250919":{"supported":true},"compact_20260112":{"supported":false}}}}]}`)
			},
			want: []string{"context_editing", "context_window", "max_input_tokens", "max_output_tokens", "reasoning", "structured_outputs", "thinking_form", "thinking_levels", "vision"},
		},
		{
			// OpenRouter: context_length window, architecture modalities
			// enumeration, supported_parameters presence flags, reasoning
			// object with supported_efforts.
			name: "openrouter",
			caps: func(t *testing.T) *config.Capabilities {
				return parseListCaps(t, `{"data":[{"id":"m","context_length":131072,
					"architecture":{"input_modalities":["text","image"]},
					"supported_parameters":["tools","structured_outputs","reasoning"],
					"reasoning":{"supported_efforts":["low","medium","high"]}}]}`)
			},
			want: []string{"context_window", "reasoning", "structured_outputs", "thinking_levels", "tools", "vision"},
		},
		{
			// Mistral: plain stated booleans in capabilities, window from
			// max_context_length.
			name: "mistral",
			caps: func(t *testing.T) *config.Capabilities {
				return parseListCaps(t, `{"data":[{"id":"m","max_context_length":32768,
					"capabilities":{"vision":true,"function_calling":true,"reasoning":true}}]}`)
			},
			want: []string{"context_window", "reasoning", "tools", "vision"},
		},
		{
			// DeepSeek: input_modalities enumeration (stated WITHOUT image, so
			// vision=false is a stated union member), effort.supported_levels,
			// context_window + max_output_tokens windows.
			name: "deepseek",
			caps: func(t *testing.T) *config.Capabilities {
				return parseListCaps(t, `{"data":[{"id":"m","input_modalities":["text"],
					"context_window":163840,"max_output_tokens":8192,
					"effort":{"supported_levels":["low","high"]}}]}`)
			},
			want: []string{"context_window", "max_output_tokens", "thinking_levels", "vision"},
		},
		{
			// xAI: capabilities.reasoning_effort levels; default_reasoning_effort
			// is a default and stays unread; context_length via the
			// OpenRouter-shaped field.
			name: "xai",
			caps: func(t *testing.T) *config.Capabilities {
				return parseListCaps(t, `{"data":[{"id":"m","context_length":131072,
					"capabilities":{"reasoning_effort":["high","max"],"default_reasoning_effort":"high"}}]}`)
			},
			want: []string{"context_window", "thinking_levels"},
		},
		{
			// Fireworks: top-level plain stated booleans; supports_chat stays
			// unmapped.
			name: "fireworks",
			caps: func(t *testing.T) *config.Capabilities {
				return parseListCaps(t, `{"data":[{"id":"m","supports_image_input":true,"supports_tools":true,"supports_chat":true}]}`)
			},
			want: []string{"tools", "vision"},
		},
		{
			// vLLM: served window derives the window pair.
			name: "vllm",
			caps: func(t *testing.T) *config.Capabilities {
				return parseListCaps(t, `{"data":[{"id":"m","max_model_len":32768}]}`)
			},
			want: []string{"context_window", "max_input_tokens"},
		},
		{
			// Gemini native model list: token limits + stated thinking.
			name: "gemini native list",
			caps: func(t *testing.T) *config.Capabilities {
				var m geminiNativeModel
				if err := json.Unmarshal([]byte(`{"name":"models/m","inputTokenLimit":1048576,"outputTokenLimit":8192,"thinking":true}`), &m); err != nil {
					t.Fatalf("decode gemini native model: %v", err)
				}
				return m.capabilities()
			},
			want: []string{"context_window", "max_input_tokens", "max_output_tokens", "reasoning"},
		},
		{
			// Cerebras public metadata: plain stated booleans (reasoning stated
			// false still joins the union) + limits.
			name: "cerebras public metadata",
			caps: func(t *testing.T) *config.Capabilities {
				var e cerebrasPublicEntry
				if err := json.Unmarshal([]byte(`{"id":"m",
					"capabilities":{"vision":true,"function_calling":true,"reasoning":false},
					"limits":{"max_context_length":32768,"max_completion_tokens":8192}}`), &e); err != nil {
					t.Fatalf("decode cerebras public entry: %v", err)
				}
				return e.capabilities()
			},
			want: []string{"context_window", "max_output_tokens", "reasoning", "tools", "vision"},
		},
		{
			// llama.cpp /props: modalities + n_ctx (merged into the sweep by
			// refreshProvider in production; probed directly here).
			name: "llama.cpp /props",
			caps: func(t *testing.T) *config.Capabilities {
				srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					w.Write([]byte(`{"total_slots":2,"modalities":{"vision":true},"default_generation_settings":{"n_ctx":32768}}`))
				}))
				t.Cleanup(srv.Close)
				cat := newUnionTestCatalog(t, srv.URL)
				caps, _ := cat.probeLlamaProps(context.Background(), cat.providers["p"])
				if caps == nil {
					t.Fatal("expected /props capabilities")
				}
				return caps
			},
			want: []string{"context_window", "max_input_tokens", "vision"},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			caps := tc.caps(t)
			if caps == nil {
				t.Fatal("shape stated no capabilities")
			}
			cat := newUnionTestCatalog(t, "")
			pr := cat.providers["p"]
			pr.mu.Lock()
			pr.discovered = map[string]*discoveredModel{"m": {upstreamID: "m", capabilities: caps}}
			pr.mu.Unlock()

			union, ok := cat.DiscoverableCapFields("p")
			if !ok {
				t.Fatal("expected ok=true for a provider with a successful sweep")
			}
			got := sortedKeys(union)
			want := slices.Clone(tc.want)
			slices.Sort(want)
			if !slices.Equal(got, want) {
				t.Fatalf("union mismatch:\n got: %v\nwant: %v", got, want)
			}
		})
	}
}

// TestDiscoverableCapFieldsGates pins the ok=false / empty-union gates:
// unknown provider, never-swept provider, a successful sweep that returned no
// models, and a sweep whose entries stated nothing.
func TestDiscoverableCapFieldsGates(t *testing.T) {
	cat := newUnionTestCatalog(t, "")

	if _, ok := cat.DiscoverableCapFields("nope"); ok {
		t.Fatal("unknown provider must report ok=false")
	}
	if union, ok := cat.DiscoverableCapFields("p"); ok || union != nil {
		t.Fatalf("provider with no successful sweep must report ok=false and a nil union, got %v %v", union, ok)
	}

	// A successful sweep that returned an empty model list: also ok=false with
	// a nil union (indistinguishable from never-swept on read, by design).
	pr0 := cat.providers["p"]
	pr0.mu.Lock()
	pr0.discovered = map[string]*discoveredModel{}
	pr0.mu.Unlock()
	if union, ok := cat.DiscoverableCapFields("p"); ok || union != nil {
		t.Fatalf("empty-list sweep must report ok=false and a nil union, got %v %v", union, ok)
	}

	// A successful sweep that stated nothing: ok=true but an empty union, so
	// every gap still classifies as manual.
	pr := cat.providers["p"]
	pr.mu.Lock()
	pr.discovered = map[string]*discoveredModel{"m": {upstreamID: "m"}}
	pr.mu.Unlock()
	union, ok := cat.DiscoverableCapFields("p")
	if !ok || len(union) != 0 {
		t.Fatalf("stated-nothing sweep: expected ok=true and empty union, got %v %v", union, ok)
	}

	// The union is derived on read: mutating the returned map must not leak
	// back into pr.discovered (the #83 wipe-and-replace trap runs the other
	// way too — callers must not be able to write through the copy).
	union["vision"] = true
	again, _ := cat.DiscoverableCapFields("p")
	if len(again) != 0 {
		t.Fatalf("returned union must be a fresh copy, got %v", again)
	}
}

// TestModelEntryDiscoveredFlag pins which rebuildEntries entries count as
// "listed" (backed by the provider's model list): discovered canonical
// entries, exactly-one-hit aliases and collided aliases (their capabilities
// resolve from hits[0] every sweep; ambiguity is carried by the AMBIGUOUS
// status) are true; ensureTracked rows and 0-hit aliases stay false
// (issue #74 decision 2).
func TestModelEntryDiscoveredFlag(t *testing.T) {
	cfg := loadKnownAsConfig(t, `
version: 2
virtual_keys:
  k1: { name: test, key: vk-1 }
providers:
  p:
    endpoint:
      dialects: [openai]
      base_url: http://127.0.0.1:1/v1
    local: false
    keys: ["k"]
    passthrough:
      - "tracked-only"
      - "ghost-*"
    aliases:
      - match: "real-*"
        as: "renamed"
      - match: "missing-*"
        as: "gone"
      - match: "multi-*"
        as: "many"
`)
	cat, err := New(cfg, nil)
	if err != nil {
		t.Fatalf("new catalog: %v", err)
	}

	pr := cat.providers["p"]
	pr.mu.Lock()
	pr.discovered = map[string]*discoveredModel{
		"real-a":    {upstreamID: "real-a"},
		"ghost-x":   {upstreamID: "ghost-x"},
		"multi-one": {upstreamID: "multi-one"},
		"multi-two": {upstreamID: "multi-two"},
	}
	pr.mu.Unlock()
	cat.rebuildEntries()

	// real-a, multi-one and multi-two are absorbed by aliases and not exposed
	// themselves, so they get no canonical entries; the alias rows carry the
	// listed verdicts. A collided alias spans LISTED models — the list names
	// them, ambiguity is not absence — and its caps resolve from hits[0] every
	// sweep, so it is listed too (the AMBIGUOUS status carries the warning).
	want := map[string]bool{
		"p/renamed":      true,  // alias with exactly one hit
		"p/ghost-x":      true,  // discovered, exposed by the glob passthrough
		"p/many":         true,  // collided alias: spans listed models, caps from hits[0]
		"p/gone":         false, // 0-hit alias
		"p/tracked-only": false, // ensureTracked: not in the list
	}
	for canon, wantFlag := range want {
		e, ok := cat.models[canon]
		if !ok {
			t.Fatalf("expected entry %q in the rebuilt table", canon)
		}
		if e.Discovered != wantFlag {
			t.Fatalf("entry %q: Discovered=%v, want %v", canon, e.Discovered, wantFlag)
		}
	}
}
