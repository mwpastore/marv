package catalog

import (
	"context"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/mwpastore/marv/internal/config"
)

func ptr[T any](v T) *T { return &v }

// joinedLevels renders a Capabilities.ThinkingLevels pointer for comparison:
// an unset (nil) set joins to the empty string, so a missing set fails any
// non-empty expectation without a nil dereference.
func joinedLevels(levels *[]string) string {
	if levels == nil {
		return ""
	}
	return strings.Join(*levels, ",")
}

func TestParseModelsResponseAnthropicVendorFields(t *testing.T) {
	body := []byte(`{"data":[
	  {"id":"claude-opus-5-5","type":"model","max_input_tokens":1000000,"max_tokens":128000,
	   "capabilities":{"image_input":{"supported":true},"structured_outputs":{"supported":true},
	     "thinking":{"supported":true},
	     "effort":{"supported":true,"low":{"supported":true},"medium":{"supported":true},"high":{"supported":true},"xhigh":null,"max":{"supported":false}}}},
	  {"id":"claude-legacy-text","max_input_tokens":200000,"max_tokens":null,
	   "capabilities":{"image_input":{"supported":false},"thinking":{"supported":false},
	     "effort":{"supported":false,"high":{"supported":true}}}},
	  {"id":"claude-nuanced-verdicts",
	   "capabilities":{"image_input":{},"structured_outputs":{"supported":null},"thinking":{"supported":true}}},
	  {"id":"claude-plain"},
	  {"id":"","max_input_tokens":5}
	],"has_more":true,"last_id":"claude-plain"}`)

	models, hasMore, lastID, err := parseModelsResponse(body)
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	if !hasMore || lastID != "claude-plain" {
		t.Fatalf("pagination fields changed: hasMore=%v lastID=%q", hasMore, lastID)
	}
	if len(models) != 4 {
		t.Fatalf("expected 4 models (empty ID skipped), got %d", len(models))
	}

	full := models["claude-opus-5-5"].capabilities
	if full == nil || full.ContextWindow == nil || *full.ContextWindow != 1000000 ||
		full.MaxInputTokens == nil || *full.MaxInputTokens != 1000000 ||
		full.MaxOutputTokens == nil || *full.MaxOutputTokens != 128000 {
		t.Fatalf("unexpected limits for full model: %+v", full)
	}
	if full.Vision == nil || !*full.Vision || full.StructuredOutputs == nil || !*full.StructuredOutputs ||
		full.Reasoning == nil || !*full.Reasoning {
		t.Fatalf("unexpected flags for full model: %+v", full)
	}
	if got := joinedLevels(full.ThinkingLevels); got != "low,medium,high" {
		t.Errorf("effort levels = %q, want low,medium,high (xhigh null and max unsupported excluded)", got)
	}

	// stated false stays false; unstated (null max_tokens, no structured_outputs
	// key) stays nil — the API only speaks for what it states.
	textOnly := models["claude-legacy-text"].capabilities
	if textOnly == nil || textOnly.ContextWindow == nil || *textOnly.ContextWindow != 200000 ||
		textOnly.MaxOutputTokens != nil {
		t.Fatalf("unexpected limits for text-only model: %+v", textOnly)
	}
	if textOnly.Vision == nil || *textOnly.Vision || textOnly.Reasoning == nil || *textOnly.Reasoning {
		t.Fatalf("expected stated-false vision/reasoning, got %+v", textOnly)
	}
	if textOnly.StructuredOutputs != nil {
		t.Fatalf("expected unstated structured_outputs to stay nil, got %+v", *textOnly.StructuredOutputs)
	}
	// effort.supported=false states the model accepts no thinking levels: a
	// stated-empty set (pointer to a non-nil empty slice), even when a level
	// flag contradicts it (issue #73).
	if textOnly.ThinkingLevels == nil || *textOnly.ThinkingLevels == nil || len(*textOnly.ThinkingLevels) != 0 {
		t.Fatalf("gated effort must state an empty level set, got %v", textOnly.ThinkingLevels)
	}

	// An object present WITHOUT a verdict ({}, {"supported":null}) states
	// nothing and must not become a known false.
	nuanced := models["claude-nuanced-verdicts"].capabilities
	if nuanced == nil || nuanced.Vision != nil || nuanced.StructuredOutputs != nil {
		t.Fatalf("present-without-verdict must stay nil, got %+v", nuanced)
	}
	if nuanced.Reasoning == nil || !*nuanced.Reasoning {
		t.Fatalf("stated thinking.supported=true must map, got %+v", nuanced)
	}

	// A bare ID with nothing stated yields no capabilities at all.
	if models["claude-plain"].capabilities != nil {
		t.Fatalf("expected nil capabilities for bare model, got %+v", models["claude-plain"].capabilities)
	}
}

// The Anthropic effort gate maps in all three directions (issue #73):
// supported false states the model accepts no thinking levels (stated-empty:
// pointer to a non-nil empty slice, never nil), supported true with per-level
// flags states that set, supported true with no per-level flags stays unknown
// (nothing per-level was ever stated), and no effort key states nothing.
func TestParseModelsResponseAnthropicEffortStatedEmpty(t *testing.T) {
	models, _, _, err := parseModelsResponse([]byte(`{"data":[
	  {"id":"stated-none","capabilities":{"effort":{"supported":false,"high":{"supported":true}}}},
	  {"id":"stated-set","capabilities":{"effort":{"supported":true,"high":{"supported":true}}}},
	  {"id":"supported-no-levels","capabilities":{"effort":{"supported":true}}},
	  {"id":"unstated","capabilities":{"image_input":{"supported":true}}}
	]}`))
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	if e := models["stated-none"].capabilities; e == nil || e.ThinkingLevels == nil ||
		*e.ThinkingLevels == nil || len(*e.ThinkingLevels) != 0 {
		t.Errorf("effort.supported=false must state an empty level set, got %+v", e)
	}
	if e := models["stated-set"].capabilities; e == nil || e.ThinkingLevels == nil ||
		joinedLevels(e.ThinkingLevels) != "high" {
		t.Errorf("effort.supported=true must state the level set, got %+v", e)
	}
	// supported:true alone states nothing per-level: no capabilities block is
	// produced at all, and the level set stays unknown (nil), never stated-empty.
	if m, ok := models["supported-no-levels"]; !ok {
		t.Errorf("supported-no-levels entry missing from the parsed list")
	} else if c := m.capabilities; c != nil && c.ThinkingLevels != nil {
		t.Errorf("effort.supported=true with no per-level flags must stay unknown, got %+v", *c.ThinkingLevels)
	}
	if e := models["unstated"].capabilities; e == nil || e.ThinkingLevels != nil {
		t.Errorf("absent effort must leave levels unset, got %+v", e)
	}
}

// The exact reproduction set from PR #72 review: generically named keys under
// foreign shapes must degrade the field, never fail discovery for the provider.
func TestParseModelsResponseForeignShapesDegradeFieldOnly(t *testing.T) {
	bodies := []string{
		`{"data":[{"id":"m","capabilities":["chat","vision"]}]}`,
		`{"data":[{"id":"m","capabilities":"chat"}]}`,
		`{"data":[{"id":"m","max_tokens":"4096"}]}`,
		`{"data":[{"id":"m","max_tokens":4096.0}]}`,
		`{"data":[{"id":"m","max_input_tokens":1e6}]}`,
		`{"data":[{"id":"m","max_input_tokens":10.5}]}`,
		`{"data":[{"id":"m","architecture":"transformer"}]}`,
		`{"data":[{"id":"m","context_length":"32768"}]}`,
		`{"data":[{"id":"m","supported_parameters":"tools"}]}`,
		`{"data":[{"id":"m","reasoning":null}]}`,
		`{"data":[{"id":"m","reasoning":{}}]}`,
		`{"data":[{"id":"m","reasoning":{"supported":false},"capabilities":{"image_input":{"supported":true}}}]}`,
		`{"data":[{"id":"m","max_tokens":1e300}]}`,
		`{"data":[{"id":"m","max_input_tokens":2147483648}]}`,
		`{"data":[{"id":"m","reasoning":true}]}`,
		`{"data":[{"id":"m","top_provider":"none"},{"id":"n","context_length":100}]}`,
		`{"data":[{"id":"m","capabilities":{"image_input":"yes","thinking":{"supported":"maybe"},"effort":7}}]}`,
	}
	for _, body := range bodies {
		models, _, _, err := parseModelsResponse([]byte(body))
		if err != nil {
			t.Errorf("foreign shape failed discovery: %v\nbody: %s", err, body)
			continue
		}
		if _, ok := models["m"]; !ok && !strings.Contains(body, `"id":""`) {
			t.Errorf("entry lost to foreign shape: %s", body)
		}
		for id, m := range models {
			if m == nil || (m.capabilities != nil && m.capabilities.ContextWindow != nil && *m.capabilities.ContextWindow <= 0) {
				t.Errorf("%s: non-positive window leaked for %q", body, id)
			}
		}
	}

	// Integral floats and exponent notation ARE accepted numbers.
	models, _, _, err := parseModelsResponse([]byte(`{"data":[
	  {"id":"floaty","max_tokens":4096.0},
	  {"id":"sci","max_input_tokens":1e6}
	]}`))
	if err != nil {
		t.Fatalf("integral-number decode failed: %v", err)
	}
	if c := models["floaty"].capabilities; c == nil || c.MaxOutputTokens == nil || *c.MaxOutputTokens != 4096 {
		t.Errorf("max_tokens 4096.0 should map to 4096, got %+v", models["floaty"].capabilities)
	}
	if c := models["sci"].capabilities; c == nil || c.MaxInputTokens == nil || *c.MaxInputTokens != 1000000 {
		t.Errorf("max_input_tokens 1e6 should map to 1000000, got %+v", models["sci"].capabilities)
	}

	// A malformed sibling inside capabilities does not sink its siblings.
	models, _, _, err = parseModelsResponse([]byte(
		`{"data":[{"id":"mixed","capabilities":{"image_input":"yes","thinking":{"supported":true}}}]}`))
	if err != nil {
		t.Fatalf("malformed sibling failed: %v", err)
	}
	c := models["mixed"].capabilities
	if c == nil || c.Vision != nil || c.Reasoning == nil || !*c.Reasoning {
		t.Fatalf("good sibling lost to bad one: %+v", c)
	}
}

// live-shaped OpenRouter entry subset: multimodal+reasoning, text-only, a
// window/top_provider disagreement, and a minimal entry missing everything.
const openRouterFixture = `{"data":[
  {"id":"qwen/qwen4-35b-a3b","canonical_slug":"qwen/qwen4-35b-a3b-20261203","created":1796350868,
   "context_length":1048576,
   "architecture":{"modality":"text+image->text","input_modalities":["text","image"],"output_modalities":["text"],"tokenizer":"Qwen"},
   "top_provider":{"context_length":1048576,"max_completion_tokens":65536,"is_moderated":false},
   "supported_parameters":["temperature","tools","tool_choice","structured_outputs","reasoning"],
   "reasoning":{"mandatory":false,"default_enabled":true,"supported_efforts":["xhigh","high","low","none","ultra"],"default_effort":"high"}},
  {"id":"some/text-only","canonical_slug":"some/text-only-20260101","context_length":32768,
   "architecture":{"input_modalities":["text"]},
   "top_provider":{"context_length":32768,"max_completion_tokens":8192},
   "supported_parameters":["temperature","stop"]},
  {"id":"deepseek/deepseek-chat","context_length":163840,
   "architecture":{"input_modalities":["text"]},
   "top_provider":{"context_length":128000,"max_completion_tokens":16000}},
  {"id":"bare/entry"}
]}`

func TestParseOpenRouterModelsResponseMapping(t *testing.T) {
	models, hasMore, _, err := parseModelsResponse([]byte(openRouterFixture))
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	if hasMore {
		t.Fatal("OpenRouter lists are single-page; hasMore must be false")
	}
	if len(models) != 4 {
		t.Fatalf("expected 4 models, got %d", len(models))
	}

	rich := models["qwen/qwen4-35b-a3b"].capabilities
	if rich == nil || rich.ContextWindow == nil || *rich.ContextWindow != 1048576 {
		t.Fatalf("unexpected window: %+v", rich)
	}
	if rich.MaxInputTokens != nil {
		t.Fatalf("max_input_tokens must never be derived, got %d", *rich.MaxInputTokens)
	}
	// max_completion_tokens describes one endpoint and is often synthesized;
	// it must never become a hard reject limit.
	if rich.MaxOutputTokens != nil {
		t.Fatalf("top_provider.max_completion_tokens must NOT be mapped, got %d", *rich.MaxOutputTokens)
	}
	if rich.Vision == nil || !*rich.Vision || rich.Tools == nil || !*rich.Tools ||
		rich.StructuredOutputs == nil || !*rich.StructuredOutputs || rich.Reasoning == nil || !*rich.Reasoning {
		t.Fatalf("unexpected flags: %+v", rich)
	}
	// Canonical scale order, "none" dropped (request-level decision), unknown
	// names like "ultra" ignored.
	if got := joinedLevels(rich.ThinkingLevels); got != "low,high,xhigh" {
		t.Errorf("supported_efforts mapped to %q, want low,high,xhigh", got)
	}

	textOnly := models["some/text-only"].capabilities
	if textOnly == nil || textOnly.Vision == nil || *textOnly.Vision {
		t.Fatalf("text-only modalities must state vision=false, got %+v", textOnly)
	}
	// Parameters absent from supported_parameters stay unknown (nil), never
	// inferred false: marv's checks fail open on nil.
	if textOnly.Tools != nil || textOnly.StructuredOutputs != nil || textOnly.Reasoning != nil {
		t.Fatalf("absent parameters must stay nil, got %+v", textOnly)
	}
	if textOnly.ThinkingLevels != nil {
		t.Fatalf("no reasoning object must leave thinking levels unset, got %v", textOnly.ThinkingLevels)
	}

	// Window comes from the model-wide top-level figure only; a disagreeing
	// top_provider window must neither win nor mix sources, and its completion
	// cap stays unmapped.
	ds := models["deepseek/deepseek-chat"].capabilities
	if ds == nil || ds.ContextWindow == nil || *ds.ContextWindow != 163840 || ds.MaxOutputTokens != nil {
		t.Fatalf("window must come from top-level context_length: %+v", ds)
	}

	// A bare entry with nothing stated maps to no capabilities at all.
	if models["bare/entry"].capabilities != nil {
		t.Fatalf("expected nil capabilities for bare entry, got %+v", models["bare/entry"].capabilities)
	}
}

// A reasoning OBJECT present does not assert support: mere presence is not a
// positive statement ({"mandatory":false} appears on OpenRouter models with no
// reasoning parameter today). Only non-empty supported_efforts implies it.
func TestReasoningObjectAloneDoesNotAssertSupport(t *testing.T) {
	for name, body := range map[string]string{
		"null":       `{"data":[{"id":"m","reasoning":null}]}`,
		"empty":      `{"data":[{"id":"m","reasoning":{}}]}`,
		"says-false": `{"data":[{"id":"m","reasoning":{"supported":false},"mandatory":false}]}`,
		"no-efforts": `{"data":[{"id":"m","reasoning":{"default_enabled":true}}]}`,
	} {
		models, _, _, err := parseModelsResponse([]byte(body))
		if err != nil {
			t.Fatalf("%s: parse: %v", name, err)
		}
		caps := models["m"].capabilities
		if caps != nil && (caps.Reasoning != nil || caps.ThinkingLevels != nil) {
			t.Errorf("%s: reasoning asserted without a positive statement: %+v", name, caps)
		}
	}

	// The one positive sub-statement DOES imply support, together with its levels.
	models, _, _, err := parseModelsResponse([]byte(
		`{"data":[{"id":"m","reasoning":{"supported_efforts":["high","medium"]}}]}`))
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	caps := models["m"].capabilities
	if caps == nil || caps.Reasoning == nil || !*caps.Reasoning {
		t.Fatalf("supported_efforts must imply reasoning, got %+v", caps)
	}
	if got := joinedLevels(caps.ThinkingLevels); got != "medium,high" {
		t.Errorf("levels = %q, want medium,high", got)
	}
}

// Window + input maximum come from exactly one source per entry, in the fixed
// order max_model_len > Anthropic max_input_tokens > OpenRouter context_length
// (PR #72 review). The reviewer's exact repro pairs must resolve the served /
// stated figure, never mix two sources into one pair.
func TestWindowPrecedenceSingleSource(t *testing.T) {
	cases := []struct {
		name        string
		body        string
		window      int
		inputTokens *int
	}{
		{"vllm beats anthropic input",
			`{"data":[{"id":"m","max_model_len":32768,"max_input_tokens":200000}]}`,
			32768, ptr(32768)},
		{"vllm beats context_length",
			`{"data":[{"id":"m","max_model_len":32768,"context_length":131072}]}`,
			32768, ptr(32768)},
		{"anthropic input beats context_length",
			`{"data":[{"id":"m","max_input_tokens":200000,"context_length":131072}]}`,
			200000, ptr(200000)},
		{"context_length alone states window only",
			`{"data":[{"id":"m","context_length":131072}]}`,
			131072, nil},
	}
	for _, tc := range cases {
		models, _, _, err := parseModelsResponse([]byte(tc.body))
		if err != nil {
			t.Fatalf("%s: parse: %v", tc.name, err)
		}
		caps := models["m"].capabilities
		if caps == nil || caps.ContextWindow == nil || *caps.ContextWindow != tc.window {
			t.Errorf("%s: window = %+v, want %d", tc.name, caps, tc.window)
			continue
		}
		if tc.inputTokens == nil {
			if caps.MaxInputTokens != nil {
				t.Errorf("%s: input maximum must stay unstated, got %d", tc.name, *caps.MaxInputTokens)
			}
		} else if caps.MaxInputTokens == nil || *caps.MaxInputTokens != *tc.inputTokens {
			t.Errorf("%s: input maximum = %+v, want %d", tc.name, caps.MaxInputTokens, *tc.inputTokens)
		}
	}
}

// Out-of-range numbers are rejected by construction, not by platform luck.
func TestLenientIntUpperBound(t *testing.T) {
	for _, body := range [...]string{
		`{"data":[{"id":"m","max_tokens":1e300}]}`,
		`{"data":[{"id":"m","max_input_tokens":2147483648}]}`,
		`{"data":[{"id":"m","context_length":9.3e18}]}`,
	} {
		models, _, _, err := parseModelsResponse([]byte(body))
		if err != nil {
			t.Fatalf("parse: %v", err)
		}
		if caps := models["m"].capabilities; caps != nil {
			t.Errorf("%s: out-of-range number mapped: %+v", body, caps)
		}
	}
}

// Mixed generic + OpenRouter-shaped entries in ONE list: interpretation is
// per entry, so neither shape blinds the other.
func TestParseModelsResponseMixedShapeEntries(t *testing.T) {
	models, _, _, err := parseModelsResponse([]byte(`{"data":[
	  {"id":"local-model","max_model_len":65536},
	  {"id":"vendor/model","context_length":131072,"supported_parameters":["tools"]}
	]}`))
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	local := models["local-model"].capabilities
	if local == nil || local.ContextWindow == nil || *local.ContextWindow != 65536 {
		t.Fatalf("vLLM entry misrouted: %+v", local)
	}
	vendor := models["vendor/model"].capabilities
	if vendor == nil || vendor.ContextWindow == nil || *vendor.ContextWindow != 131072 ||
		vendor.Tools == nil || !*vendor.Tools {
		t.Fatalf("OpenRouter-shaped entry after a plain one discovered nothing: %+v", vendor)
	}
}

func TestDiscoveredVendorCapsOverrideEmbeddedTable(t *testing.T) {
	// claude-opus-5-5 is an embedded-table row (context_window 1000000,
	// max_output_tokens 128000, vision/tools/structured_outputs/reasoning true).
	pCfg := &config.ProviderConfig{}
	discovered := &config.Capabilities{ContextWindow: ptr(200000), MaxInputTokens: ptr(200000), MaxOutputTokens: ptr(64000)}
	caps, prov := resolveCaps(pCfg, "claude-opus-5-5", "claude-opus-5-5", discovered)

	if *caps.ContextWindow != 200000 || *caps.MaxInputTokens != 200000 || *caps.MaxOutputTokens != 64000 {
		t.Fatalf("discovered limits did not win over table: %+v", caps)
	}
	for _, field := range [...]string{"context_window", "max_input_tokens", "max_output_tokens"} {
		if src := prov.Source(field); src == nil || src.Kind != config.SourceDiscovery {
			t.Errorf("field %q provenance = %+v, want discovery", field, src)
		}
	}
	// Discovery set token limits, so the table's limits drop as a set; its
	// non-limit flags survive underneath the discovered layer.
	if caps.Tools == nil || !*caps.Tools {
		t.Fatalf("table tools=true should survive under discovered layer: %+v", caps)
	}
	if src := prov.Source("tools"); src == nil || src.Kind != config.SourceEmbeddedTable {
		t.Errorf("tools provenance = %+v, want embedded_table", src)
	}
}

func TestCatalogDiscoversAnthropicAndOpenRouterMetadata(t *testing.T) {
	anthropicSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		// Vendor fields must survive BOTH pages of a paginated list.
		if r.URL.Query().Get("after_id") == "" {
			w.Write([]byte(`{"data":[
			  {"id":"claude-opus-5-5","max_input_tokens":1000000,"max_tokens":128000,
			   "capabilities":{"image_input":{"supported":true},"thinking":{"supported":true},
			     "effort":{"supported":true,"low":{"supported":true},"medium":{"supported":true},"high":{"supported":true}}}}
			],"has_more":true,"last_id":"claude-opus-5-5"}`))
			return
		}
		w.Write([]byte(`{"data":[
		  {"id":"claude-sonnet-5-5","max_input_tokens":1000000,
		   "capabilities":{"image_input":{"supported":true}}}
		],"has_more":false}`))
	}))
	defer anthropicSrv.Close()
	openRouterSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Write([]byte(openRouterFixture))
	}))
	defer openRouterSrv.Close()

	rawYAML := `
version: 2
providers:
  anthropic:
    endpoint:
      dialects: [anthropic]
      base_url: ` + anthropicSrv.URL + `
    local: false
    keys: ["ant-secret"]
    passthrough:
      - "claude-*-5-5"
  openrouter:
    endpoint:
      dialects: [openai]
      base_url: ` + openRouterSrv.URL + `
    local: false
    keys: ["or-key"]
    passthrough:
      - "qwen/*"
virtual_keys:
  k1: { name: test, key: vk-1 }
`
	cfg, err := config.Load([]byte(rawYAML), config.LoadOptions{})
	if err != nil {
		t.Fatalf("load config: %v", err)
	}
	cat, err := New(cfg, nil)
	if err != nil {
		t.Fatalf("new catalog: %v", err)
	}
	cat.RefreshAll(context.Background())

	opus, ok := cat.Get("anthropic/claude-opus-5-5")
	if !ok || opus.Status != StatusHealthy {
		t.Fatalf("unexpected anthropic entry: %+v", opus)
	}
	if opus.Capabilities == nil || opus.Capabilities.ContextWindow == nil || *opus.Capabilities.ContextWindow != 1000000 ||
		opus.Capabilities.MaxOutputTokens == nil || *opus.Capabilities.MaxOutputTokens != 128000 ||
		opus.Capabilities.Vision == nil || !*opus.Capabilities.Vision ||
		opus.Capabilities.Reasoning == nil || !*opus.Capabilities.Reasoning {
		t.Fatalf("anthropic vendor metadata not discovered: %+v", opus.Capabilities)
	}
	if src := opus.CapSources.Source("context_window"); src == nil || src.Kind != config.SourceDiscovery {
		t.Fatalf("context_window provenance = %+v, want discovery", src)
	}
	if got := joinedLevels(opus.Capabilities.ThinkingLevels); got != "low,medium,high" {
		t.Errorf("discovered effort levels = %q, want low,medium,high", got)
	}
	if src := opus.CapSources.Source("thinking_levels"); src == nil || src.Kind != config.SourceDiscovery {
		t.Fatalf("thinking_levels provenance = %+v, want discovery", src)
	}

	// Page 2 model: same treatment, its own stated fields only. The entry
	// resolves against the embedded-table row for this ID (which still supplies
	// tools et al.), so assert per-field provenance, not absence.
	sonnet, ok := cat.Get("anthropic/claude-sonnet-5-5")
	if !ok || sonnet.Status != StatusHealthy {
		t.Fatalf("unexpected page-2 entry: %+v", sonnet)
	}
	if sonnet.Capabilities == nil || sonnet.Capabilities.ContextWindow == nil || *sonnet.Capabilities.ContextWindow != 1000000 {
		t.Fatalf("page-2 window wrong: %+v", sonnet.Capabilities)
	}
	if src := sonnet.CapSources.Source("context_window"); src == nil || src.Kind != config.SourceDiscovery {
		t.Fatalf("page-2 context_window provenance = %+v, want discovery", src)
	}
	if src := sonnet.CapSources.Source("tools"); src == nil || src.Kind != config.SourceEmbeddedTable {
		t.Fatalf("page-2 tools provenance = %+v, want embedded_table (API states no tools capability)", src)
	}

	orModel, ok := cat.Get("openrouter/qwen/qwen4-35b-a3b")
	if !ok || orModel.Status != StatusHealthy {
		t.Fatalf("unexpected openrouter entry: %+v", orModel)
	}
	if orModel.Capabilities == nil || orModel.Capabilities.ContextWindow == nil || *orModel.Capabilities.ContextWindow != 1048576 ||
		orModel.Capabilities.Tools == nil || !*orModel.Capabilities.Tools ||
		orModel.Capabilities.MaxOutputTokens != nil {
		t.Fatalf("openrouter vendor metadata not discovered: %+v", orModel.Capabilities)
	}
	if src := orModel.CapSources.Source("context_window"); src == nil || src.Kind != config.SourceDiscovery {
		t.Fatalf("context_window provenance = %+v, want discovery", src)
	}
}

// Mistral's GET /v1/models serves a BARE JSON ARRAY of model cards (issue
// #108) — no {data:[...]} envelope. Shape is sniffed per response, not per
// provider name, so the same parser handles both. The first entry's
// "structured_outputs":false key is a DEFENSIVE fabrication, not a copy of
// the live list: Mistral's ModelCapabilities schema (docs.mistral.ai) has no
// structured_outputs field, and the fixture pins that even if a plain boolean
// ever appeared under a key marv maps only from Anthropic's wrapper, it must
// stay unmapped.
const mistralFixture = `[
  {"id":"mistral-large-conversational","object":"model","owned_by":"mistralai",
   "capabilities":{"completion_chat":true,"function_calling":true,"vision":false,
     "reasoning":false,"structured_outputs":false,"audio":false,"tier":"content"},
   "max_context_length":128000,"deprecation":{"status":"active","future_deprecation_date":null}},
  {"id":"magistral-small-conversational","object":"model",
   "capabilities":{"vision":false,"function_calling":true},
   "max_context_length":128000},
  {"max_context_length":1}
]`

func TestParseModelsResponseBareArrayMistral(t *testing.T) {
	models, hasMore, lastID, err := parseModelsResponse([]byte(mistralFixture))
	if err != nil {
		t.Fatalf("bare-array parse failed: %v", err)
	}
	if hasMore {
		t.Fatal("a bare array carries no pagination; hasMore must be false")
	}
	if len(models) != 2 {
		t.Fatalf("expected 2 models, got %d", len(models))
	}
	if lastID != "magistral-small-conversational" {
		t.Errorf("lastID = %q, want last array entry id", lastID)
	}

	caps := models["mistral-large-conversational"].capabilities
	if caps == nil || caps.ContextWindow == nil || *caps.ContextWindow != 128000 {
		t.Fatalf("max_context_length must map to the context window, got %+v", caps)
	}
	// Window-only source: no input maximum is derived from it.
	if caps.MaxInputTokens != nil {
		t.Errorf("MaxInputTokens must stay unstated, got %d", *caps.MaxInputTokens)
	}
	if caps.MaxOutputTokens != nil {
		t.Errorf("MaxOutputTokens must stay unstated, got %d", *caps.MaxOutputTokens)
	}
	// Mistral's capabilities object maps as PLAIN stated booleans (issue
	// #110): vision:false and reasoning:false are vendor-stated verdicts and
	// map to pointer-to-false; function_calling:true maps to Tools. Mistral's
	// live schema has no structured_outputs field; the fixture carries the key
	// only as a defensive case, and it must stay unmapped (nil flag).
	if caps.Vision == nil || *caps.Vision {
		t.Errorf("vision:false must map to a stated false, got %+v", caps.Vision)
	}
	if caps.Tools == nil || !*caps.Tools {
		t.Errorf("function_calling:true must map to tools=true, got %+v", caps.Tools)
	}
	if caps.Reasoning == nil || *caps.Reasoning {
		t.Errorf("reasoning:false must map to a stated false, got %+v", caps.Reasoning)
	}
	if caps.StructuredOutputs != nil {
		t.Errorf("structured_outputs must stay unmapped for Mistral, got %+v", *caps.StructuredOutputs)
	}
	// The second entry states no reasoning: the flag stays nil, not false.
	magistral := models["magistral-small-conversational"].capabilities
	if magistral == nil || magistral.Vision == nil || *magistral.Vision ||
		magistral.Tools == nil || !*magistral.Tools || magistral.Reasoning != nil {
		t.Errorf("unexpected flags for magistral entry: %+v", magistral)
	}
}

// A wrong-typed member under one Mistral capabilities key degrades that one
// flag only; the siblings still map (issue #110 hardening). The second entry
// pins the other direction of every flag (true/false swapped), so the
// "both directions are pinned" claim on vendorEntryCaps holds for all three.
func TestParseModelsResponseMistralCapabilitiesWrongTypeDegradesFlagOnly(t *testing.T) {
	models, _, _, err := parseModelsResponse([]byte(
		`{"data":[
		  {"id":"m","capabilities":{"vision":"yes","function_calling":true,"reasoning":false}},
		  {"id":"m2","capabilities":{"vision":true,"function_calling":false,"reasoning":true}}
		]}`))
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	caps := models["m"].capabilities
	if caps == nil {
		t.Fatal("entry lost its capabilities to a wrong-typed member")
	}
	if caps.Vision != nil {
		t.Errorf("vision:\"yes\" must degrade to nil, got %+v", *caps.Vision)
	}
	if caps.Tools == nil || !*caps.Tools {
		t.Errorf("function_calling:true must still map, got %+v", caps.Tools)
	}
	if caps.Reasoning == nil || *caps.Reasoning {
		t.Errorf("reasoning:false must still map, got %+v", caps.Reasoning)
	}
	// m2: stated trues map to pointer-to-true and stated falses to
	// pointer-to-false — the reverse direction of every flag.
	m2 := models["m2"].capabilities
	if m2 == nil || m2.Vision == nil || !*m2.Vision {
		t.Errorf("vision:true must map to a stated true, got %+v", m2)
	}
	if m2 == nil || m2.Tools == nil || *m2.Tools {
		t.Errorf("function_calling:false must map to a stated false, got %+v", m2)
	}
	if m2 == nil || m2.Reasoning == nil || !*m2.Reasoning {
		t.Errorf("reasoning:true must map to a stated true, got %+v", m2)
	}
}

// An Anthropic-shaped capabilities object in a data envelope still maps as
// before, and the new Mistral/xAI decoders never cross-map it (issue #110
// regression): its effort level flags are not a reasoning_effort array, and
// its structured_outputs wrapper is not a Mistral plain boolean.
func TestParseModelsResponseAnthropicCapabilitiesNotCrossMapped(t *testing.T) {
	models, _, _, err := parseModelsResponse([]byte(`{"data":[
	  {"id":"claude-shape","capabilities":{"image_input":{"supported":true},
	    "structured_outputs":{"supported":true},"thinking":{"supported":true},
	    "effort":{"supported":true,"high":{"supported":true}}}}
	]}`))
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	caps := models["claude-shape"].capabilities
	if caps == nil || caps.Vision == nil || !*caps.Vision ||
		caps.StructuredOutputs == nil || !*caps.StructuredOutputs ||
		caps.Reasoning == nil || !*caps.Reasoning {
		t.Fatalf("Anthropic-shaped capabilities regressed: %+v", caps)
	}
	if got := joinedLevels(caps.ThinkingLevels); got != "high" {
		t.Errorf("effort levels = %q, want high (Anthropic effort wire only)", got)
	}
	// The Mistral/xAI decoders must not read anything out of an Anthropic
	// object: no plain-boolean Tools leak from it.
	if caps.Tools != nil {
		t.Errorf("Anthropic capabilities must not produce Tools, got %+v", *caps.Tools)
	}
}

// DeepSeek per-entry capability fields (issue #110): input_modalities is an
// exhaustive enumeration (image present -> true, present without image ->
// false, absent -> nil), and effort.supported_levels maps through the
// canonical scale in scale order regardless of the vendor's listing order.
func TestParseModelsResponseDeepSeekCapabilityFields(t *testing.T) {
	models, _, _, err := parseModelsResponse([]byte(`{"data":[
	  {"id":"vision-model","input_modalities":["text","image"]},
	  {"id":"text-model","input_modalities":["text"]},
	  {"id":"no-modality"},
	  {"id":"effort-shuffled","effort":{"supported_levels":["max","high"],"default_level":"high"}},
	  {"id":"effort-foreign","effort":{"supported_levels":"high"}},
	  {"id":"effort-unknown-only","effort":{"supported_levels":["ultra"],"default_level":"ultra"}},
	  {"id":"effort-foreign-object","effort":7},
	  {"id":"modalities-foreign","input_modalities":"text+image"},
	  {"id":"empty-modality","input_modalities":[]},
	  {"id":"null-effort","effort":null},
	  {"id":"null-modality","input_modalities":null},
	  {"id":"effort-default-only","effort":{"default_level":"high"}},
	  {"id":"case-modality","input_modalities":["IMAGE"]},
	  {"id":"case-levels","effort":{"supported_levels":["High"]}}
	]}`))
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	if v := models["vision-model"].capabilities; v == nil || v.Vision == nil || !*v.Vision {
		t.Errorf("input_modalities with image must state vision=true, got %+v", v)
	}
	if v := models["text-model"].capabilities; v == nil || v.Vision == nil || *v.Vision {
		t.Errorf("input_modalities [\"text\"] must state vision=false, got %+v", v)
	}
	if v := models["no-modality"].capabilities; v != nil && v.Vision != nil {
		t.Errorf("absent input_modalities must stay nil, got %+v", *v.Vision)
	}
	// canonicalThinkingLevels re-orders onto the canonical scale: high < max.
	if e := models["effort-shuffled"].capabilities; e == nil ||
		joinedLevels(e.ThinkingLevels) != "high,max" {
		t.Errorf("supported_levels must map in canonical scale order, got %+v", e)
	}
	// Foreign values degrade the field only: a non-array supported_levels and
	// a non-object effort both leave ThinkingLevels nil without failing the
	// entry.
	for _, id := range [...]string{"effort-foreign", "effort-foreign-object"} {
		if e := models[id].capabilities; e != nil && e.ThinkingLevels != nil {
			t.Errorf("%s: foreign effort must degrade to nil levels, got %v", id, e.ThinkingLevels)
		}
	}
	// Level names outside the canonical scale are dropped by the helper; with
	// nothing canonical left, no levels are stated.
	if e := models["effort-unknown-only"].capabilities; e != nil && e.ThinkingLevels != nil {
		t.Errorf("non-canonical levels must not state a set, got %v", e.ThinkingLevels)
	}
	if m := models["modalities-foreign"].capabilities; m != nil && m.Vision != nil {
		t.Errorf("foreign input_modalities must degrade to nil, got %+v", *m.Vision)
	}
	// An empty array states nothing: the len>0 guard keeps Vision nil rather
	// than asserting the exhaustive-false.
	if m := models["empty-modality"].capabilities; m != nil && m.Vision != nil {
		t.Errorf("empty input_modalities must stay nil, got %+v", *m.Vision)
	}
	// Explicit nulls under the new keys degrade the field only, like any
	// foreign value (tryDecodeLenient rejects null).
	for _, id := range [...]string{"null-effort", "null-modality"} {
		if e := models[id].capabilities; e != nil &&
			(e.ThinkingLevels != nil || e.Vision != nil) {
			t.Errorf("%s: null must degrade to nil fields, got %+v", id, e)
		}
	}
	// An effort object carrying only default_level states no level set.
	if e := models["effort-default-only"].capabilities; e != nil && e.ThinkingLevels != nil {
		t.Errorf("default_level alone must not state levels, got %v", e.ThinkingLevels)
	}
	// Case sensitivity is deliberate and pre-existing (canonicalThinkingLevels
	// matches the canonical scale names exactly; matching thinking.Normalize's
	// leniency is a possible follow-up, out of scope for issue #110): "IMAGE"
	// is not "image", so the enumeration asserts vision=false, and "High" is
	// not a canonical level, so no set is stated.
	if m := models["case-modality"].capabilities; m == nil || m.Vision == nil || *m.Vision {
		t.Errorf("[\"IMAGE\"] must assert vision=false (case-sensitive), got %+v", m)
	}
	if e := models["case-levels"].capabilities; e != nil && e.ThinkingLevels != nil {
		t.Errorf("[\"High\"] must drop to no levels (case-sensitive), got %v", e.ThinkingLevels)
	}
}

// The union-collision invariant (modelListEntry doc comment): an entry may
// carry BOTH an Anthropic-shaped capabilities.effort AND a top-level
// DeepSeek effort.supported_levels. The top-level block runs after the
// capabilities block in vendorEntryCaps, so the top-level value is the last
// writer and wins — documented here so a future reordering is caught.
func TestParseModelsResponseEffortKeyCollisionLastWriterWins(t *testing.T) {
	models, _, _, err := parseModelsResponse([]byte(`{"data":[
	  {"id":"collide","capabilities":{"effort":{"supported":true,"max":{"supported":true}}},
	    "effort":{"supported_levels":["high"]}}
	]}`))
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	caps := models["collide"].capabilities
	if caps == nil {
		t.Fatal("colliding entry lost its capabilities")
	}
	// Anthropic's capabilities.effort would state ["max"]; the top-level
	// DeepSeek effort block runs later and overwrites with ["high"].
	if got := joinedLevels(caps.ThinkingLevels); got != "high" {
		t.Errorf("ThinkingLevels = %q, want high (top-level effort is the last writer)", got)
	}
}

// A null capabilities object on a Mistral-shaped entry degrades the
// capability flags only (issue #110 null-tolerance): the entry survives and
// its window still maps.
func TestParseModelsResponseMistralNullCapabilitiesDegrade(t *testing.T) {
	models, _, _, err := parseModelsResponse([]byte(
		`[{"id":"m","capabilities":null,"max_context_length":128000}]`))
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	caps := models["m"].capabilities
	if caps == nil || caps.ContextWindow == nil || *caps.ContextWindow != 128000 {
		t.Fatalf("null capabilities must not sink the entry or its window: %+v", caps)
	}
	if caps.Vision != nil || caps.Tools != nil || caps.Reasoning != nil || caps.StructuredOutputs != nil {
		t.Errorf("null capabilities must degrade every flag to nil, got %+v", caps)
	}
}

// xAI capabilities.reasoning_effort maps to ThinkingLevels via the canonical
// scale (issue #110); default_reasoning_effort alone states nothing, and an
// image-generation-shaped entry is unaffected.
func TestParseModelsResponseXAICapabilities(t *testing.T) {
	models, _, _, err := parseModelsResponse([]byte(`{"data":[
	  {"id":"grok-reasoner","context_length":131072,
	    "capabilities":{"reasoning_effort":["high","low","xhigh","medium"],"default_reasoning_effort":"medium"}},
	  {"id":"grok-no-effort","capabilities":{"default_reasoning_effort":"high"}},
	  {"id":"grok-image-gen","capabilities":{}},
	  {"id":"grok-foreign-effort","capabilities":{"reasoning_effort":"high"}}
	]}`))
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	r := models["grok-reasoner"].capabilities
	if r == nil || r.ContextWindow == nil || *r.ContextWindow != 131072 {
		t.Fatalf("xAI context_length regressed: %+v", r)
	}
	// Canonical scale order: low < medium < high < xhigh, whatever order the
	// vendor listed them in.
	if got := joinedLevels(r.ThinkingLevels); got != "low,medium,high,xhigh" {
		t.Errorf("reasoning_effort levels = %q, want low,medium,high,xhigh", got)
	}
	// default_reasoning_effort is a default, not a stated set.
	if n := models["grok-no-effort"].capabilities; n != nil && n.ThinkingLevels != nil {
		t.Errorf("default_reasoning_effort alone must not state levels, got %v", n.ThinkingLevels)
	}
	// An image-generation-shaped entry (empty capabilities) is unaffected.
	if g := models["grok-image-gen"].capabilities; g != nil {
		t.Errorf("empty capabilities must state nothing, got %+v", g)
	}
	// A wrong-typed reasoning_effort degrades the field only.
	if f := models["grok-foreign-effort"].capabilities; f != nil && f.ThinkingLevels != nil {
		t.Errorf("foreign reasoning_effort must degrade to nil, got %v", f.ThinkingLevels)
	}
}

// Fireworks' /inference/v1/models (undocumented but real, probe-verified
// 2026-12-13) carries top-level plain booleans supports_chat,
// supports_image_input and supports_tools, plus context_length and a kind
// label. The live list mixes accounts/fireworks/models/... and
// accounts/fireworks/routers/... entries; both are kept (routers are invocable
// and exposure is passthrough-gated). supports_chat stays unmapped (no marv
// capability field for chat-gating) and kind is a serving-technology label,
// not a capability. supports_image_input/supports_tools map both directions;
// context_length maps through the existing OpenRouter-shaped field with no
// double-map and no MaxInputTokens derivation.
func TestParseModelsResponseFireworksSupportsFields(t *testing.T) {
	models, _, _, err := parseModelsResponse([]byte(`{"object":"list","data":[
	  {"id":"accounts/fireworks/models/llama-v3p3-70b-instruct","object":"model","created":1796350868,
	    "kind":"HF_BASE_MODEL","owned_by":"fireworks",
	    "context_length":131072,"supports_chat":true,"supports_image_input":false,"supports_tools":true},
	  {"id":"accounts/fireworks/models/some-vision-model","object":"model",
	    "kind":"HF_BASE_MODEL","context_length":32768,"supports_chat":true,"supports_image_input":true,"supports_tools":false},
	  {"id":"accounts/fireworks/routers/balanced-router","object":"model",
	    "kind":"HF_BASE_MODEL","context_length":131072,"supports_chat":true,"supports_image_input":false,"supports_tools":true}
	]}`))
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	if len(models) != 3 {
		t.Fatalf("expected 3 models, got %d", len(models))
	}

	textModel := models["accounts/fireworks/models/llama-v3p3-70b-instruct"]
	if textModel == nil {
		t.Fatal("model entry dropped from the discovery map")
	}
	text := textModel.capabilities
	if text == nil || text.ContextWindow == nil || *text.ContextWindow != 131072 {
		t.Fatalf("context_length must still map to the window, got %+v", text)
	}
	// Window-only source: no input maximum is derived from it.
	if text.MaxInputTokens != nil {
		t.Errorf("MaxInputTokens must stay unstated from context_length, got %d", *text.MaxInputTokens)
	}
	if text.Vision == nil || *text.Vision {
		t.Errorf("supports_image_input:false must map to a stated false, got %+v", text.Vision)
	}
	if text.Tools == nil || !*text.Tools {
		t.Errorf("supports_tools:true must map to a stated true, got %+v", text.Tools)
	}

	// The reverse direction of every flag on a second entry.
	visionModel := models["accounts/fireworks/models/some-vision-model"]
	if visionModel == nil {
		t.Fatal("vision model entry dropped from the discovery map")
	}
	vision := visionModel.capabilities
	if vision == nil || vision.Vision == nil || !*vision.Vision {
		t.Errorf("supports_image_input:true must map to a stated true, got %+v", vision)
	}
	if vision == nil || vision.Tools == nil || *vision.Tools {
		t.Errorf("supports_tools:false must map to a stated false, got %+v", vision.Tools)
	}

	// A router entry is kept and read like any other: the same stated booleans
	// map, and the window maps (no router-specific filtering or routing).
	routerModel := models["accounts/fireworks/routers/balanced-router"]
	if routerModel == nil {
		t.Fatal("router entry dropped from the discovery map")
	}
	router := routerModel.capabilities
	if router == nil || router.ContextWindow == nil || *router.ContextWindow != 131072 ||
		router.Vision == nil || *router.Vision || router.Tools == nil || !*router.Tools {
		t.Errorf("router entry not kept and mapped as stated: %+v", router)
	}

	// An entry with neither new key keeps the pre-existing behavior: context_
	// length alone maps the window, the booleans stay nil.
	models, _, _, err = parseModelsResponse([]byte(`{"data":[
	  {"id":"bare-fw","context_length":8192}
	]}`))
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	bareModel := models["bare-fw"]
	if bareModel == nil {
		t.Fatal("bare entry dropped from the discovery map")
	}
	bare := bareModel.capabilities
	if bare == nil || bare.ContextWindow == nil || *bare.ContextWindow != 8192 ||
		bare.Vision != nil || bare.Tools != nil {
		t.Errorf("absent supports_* keys must stay nil, got %+v", bare)
	}

	// supports_chat is unread: no marv capability field exists for chat-gating.
	// Nothing else in the entry changed — exactly the stated fields map — so
	// the fixture pins that reading indirectly.
}

// Fireworks supports_* leniency: wrong-typed and null values degrade the one
// field only (statedBool), never the entry, never a sibling, never the list.
// A single stated key still marks the entry as having stated information: a
// stated true alone (the Fireworks-list-realistic minimum) must not degrade
// to nil capabilities.
func TestParseModelsResponseFireworksSupportsFieldsDegradeOnly(t *testing.T) {
	models, _, _, err := parseModelsResponse([]byte(`{"data":[
	  {"id":"fw-foreign","supports_image_input":"yes","supports_tools":["chat"]},
	  {"id":"fw-null","supports_image_input":null,"supports_tools":null,"context_length":4096},
	  {"id":"fw-good-sibling","supports_image_input":true,"supports_tools":false},
	  {"id":"fw-tools-only","supports_tools":true},
	  {"id":"fw-vision-only","supports_image_input":true},
	  {"id":"fw-partial","supports_image_input":"yes","supports_tools":false}
	]}`))
	if err != nil {
		t.Fatalf("foreign values failed discovery: %v", err)
	}
	for _, id := range [...]string{"fw-foreign", "fw-null"} {
		if _, ok := models[id]; !ok {
			t.Errorf("entry lost to a foreign value: %s", id)
			continue
		}
	}
	// A wrong-typed entry states nothing, so it must not even register as
	// having capabilities; the null entry keeps only its window.
	foreign := models["fw-foreign"]
	if foreign == nil {
		t.Fatal("foreign-value entry dropped from the discovery map")
	}
	if c := foreign.capabilities; c != nil {
		t.Errorf("foreign-only entry must state nothing, got %+v", c)
	}
	nullModel := models["fw-null"]
	if nullModel == nil {
		t.Fatal("null-value entry dropped from the discovery map")
	}
	if c := nullModel.capabilities; c == nil || c.ContextWindow == nil || *c.ContextWindow != 4096 ||
		c.Vision != nil || c.Tools != nil {
		t.Errorf("null supports_* must degrade the flags only, window intact: %+v", c)
	}
	goodModel := models["fw-good-sibling"]
	if goodModel == nil {
		t.Fatal("good-sibling entry dropped from the discovery map")
	}
	good := goodModel.capabilities
	if good == nil || good.Vision == nil || !*good.Vision || good.Tools == nil || *good.Tools {
		t.Errorf("good siblings must still map: %+v", good)
	}
	// One stated boolean alone: stated=true from a single branch marks the
	// entry, so a mutant dropping that assignment must not silently nil the
	// capabilities of a tools-only entry.
	toolsOnlyModel := models["fw-tools-only"]
	if toolsOnlyModel == nil {
		t.Fatal("tools-only entry dropped from the discovery map")
	}
	if c := toolsOnlyModel.capabilities; c == nil || c.Tools == nil || !*c.Tools || c.Vision != nil {
		t.Errorf("a lone stated supports_tools:true must map to Tools=true with Vision nil, got %+v", c)
	}
	// The symmetric case: a lone stated supports_image_input:true must register
	// the entry through the VISION branch's stated=true too — a mutant dropping
	// only that assignment must not silently nil a vision-only entry (every
	// other fixture states both keys or gets stated from another field).
	visionOnlyModel := models["fw-vision-only"]
	if visionOnlyModel == nil {
		t.Fatal("vision-only entry dropped from the discovery map")
	}
	if c := visionOnlyModel.capabilities; c == nil || c.Vision == nil || !*c.Vision || c.Tools != nil {
		t.Errorf("a lone stated supports_image_input:true must map to Vision=true with Tools nil, got %+v", c)
	}
	// A wrong-typed sibling on the SAME entry degrades only its own field: the
	// stated false under supports_tools still maps.
	partialModel := models["fw-partial"]
	if partialModel == nil {
		t.Fatal("partial entry dropped from the discovery map")
	}
	if c := partialModel.capabilities; c == nil || c.Vision != nil || c.Tools == nil || *c.Tools {
		t.Errorf("wrong-typed supports_image_input must degrade Vision only while the stated Tools=false maps, got %+v", c)
	}
}

// DeepSeek's GET /v1/models uses the data envelope but names its fields
// context_window / max_output_tokens (issue #108).
func TestParseModelsResponseDeepSeekShape(t *testing.T) {
	models, _, _, err := parseModelsResponse([]byte(`{"object":"list","data":[
	  {"id":"deepseek-chat","object":"model","context_window":128000,"max_output_tokens":8192,
	   "input_modalities":["text"],"effort":{"supported_levels":["high","max"]}},
	  {"id":"deepseek-reasoner","context_window":128000,"max_output_tokens":64000}
	]}`))
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	chat := models["deepseek-chat"].capabilities
	if chat == nil || chat.ContextWindow == nil || *chat.ContextWindow != 128000 ||
		chat.MaxOutputTokens == nil || *chat.MaxOutputTokens != 8192 {
		t.Fatalf("context_window/max_output_tokens not mapped: %+v", chat)
	}
	if chat.MaxInputTokens != nil {
		t.Errorf("MaxInputTokens must stay unstated from context_window, got %d", *chat.MaxInputTokens)
	}
	// input_modalities and effort.supported_levels map per issue #110: the
	// ["text"] enumeration states vision=false, and the level set maps through
	// the canonical scale.
	if chat.Vision == nil || *chat.Vision {
		t.Errorf("input_modalities [\"text\"] must state vision=false, got %+v", chat.Vision)
	}
	if got := joinedLevels(chat.ThinkingLevels); got != "high,max" {
		t.Errorf("supported_levels = %q, want high,max", got)
	}
	if reasoner := models["deepseek-reasoner"].capabilities; reasoner == nil ||
		reasoner.MaxOutputTokens == nil || *reasoner.MaxOutputTokens != 64000 {
		t.Errorf("second entry misread: %+v", reasoner)
	}
}

// Garbage entries degrade themselves only, in BOTH wire shapes: a string,
// number, null, or object with a wrong-typed id is skipped without failing
// discovery for the rest of the list (issue #108 hardening).
func TestParseModelsResponseGarbageEntriesDegradeEntryOnly(t *testing.T) {
	bodies := []string{
		`{"data":["garbage",42,null,{"id":123},{"id":"good","context_length":1000},{"id":"also-good"}]}`,
		`[{"id":"good","max_context_length":1000},"garbage",42,null,{"id":123},{"id":"also-good"}]`,
	}
	for _, body := range bodies {
		models, _, _, err := parseModelsResponse([]byte(body))
		if err != nil {
			t.Errorf("garbage entries failed discovery: %v\nbody: %s", err, body)
			continue
		}
		if _, ok := models["good"]; !ok {
			t.Errorf("good entry lost to a garbage sibling: %s", body)
		}
		for id := range models {
			if id == "" {
				t.Errorf("malformed entry leaked into the discovery map: %s", body)
			}
		}
	}

	// A wrong-typed max_model_len degrades the window FIELD only (issue #108
	// review): the entry is RETAINED — the model stays routable — without a
	// window, and a lower window tier can still win. No float tolerance:
	// "4096.0" stays rejected exactly like "big".
	retained := [...]string{
		`{"data":[{"id":"bad","max_model_len":"big"},{"id":"good"}]}`,
		`[{"id":"bad","max_model_len":[1,2]},{"id":"good","max_context_length":2048}]`,
		`{"data":[{"id":"bad","max_model_len":4096.0},{"id":"good","context_length":8192}]}`,
	}
	for _, body := range retained {
		models, _, _, err := parseModelsResponse([]byte(body))
		if err != nil {
			t.Errorf("wrong-typed max_model_len failed discovery: %v\nbody: %s", err, body)
			continue
		}
		bad, ok := models["bad"]
		if !ok {
			t.Errorf("entry with wrong-typed max_model_len was dropped: %s", body)
			continue
		}
		if bad.capabilities != nil && (bad.capabilities.ContextWindow != nil || bad.capabilities.MaxInputTokens != nil) {
			t.Errorf("bad max_model_len leaked a window: %+v", bad.capabilities)
		}
		if _, ok := models["good"]; !ok {
			t.Errorf("good sibling lost: %s", body)
		}
	}
}

// A non-empty raw list that decoded ZERO entries is a non-answer (most likely
// a shape marv does not understand), not an empty catalog: it must error so the
// provider goes unhealthy instead of silently discovering nothing (issue #108
// review, the typesafe.go principle). A genuinely empty array stays legitimate.
func TestParseModelsResponseSilentZeroIsAnError(t *testing.T) {
	for _, body := range []string{
		`["gpt-4o"]`,
		`["gpt-4o","gpt-5"]`,
		`{"data":["garbage",42]}`,
	} {
		if _, _, _, err := parseModelsResponse([]byte(body)); err == nil {
			t.Errorf("silent-zero list must error, got nil: %s", body)
		}
	}
	for _, body := range []string{
		`[]`,
		`{"data":[]}`,
	} {
		models, _, _, err := parseModelsResponse([]byte(body))
		if err != nil || len(models) != 0 {
			t.Errorf("empty list must stay legitimate: models=%v err=%v (body %s)", models, err, body)
		}
	}
}

// A "data" value that is not an array is a shape error, in both forms.
func TestParseModelsResponseNonArrayDataErrors(t *testing.T) {
	for _, body := range []string{
		`{"data":{}}`,
		`{"data":"oops"}`,
	} {
		if _, _, _, err := parseModelsResponse([]byte(body)); err == nil {
			t.Errorf("non-array data must error: %s", body)
		}
	}
}

// The bare-array sniff tolerates leading whitespace (bytes.TrimSpace pins it).
func TestParseModelsResponseSniffToleratesLeadingWhitespace(t *testing.T) {
	models, _, _, err := parseModelsResponse([]byte("\n\t  [{\"id\":\"m\",\"max_context_length\":128000}]"))
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	if len(models) != 1 {
		t.Fatalf("expected 1 model, got %d", len(models))
	}
	if caps := models["m"].capabilities; caps == nil || caps.ContextWindow == nil || *caps.ContextWindow != 128000 {
		t.Fatalf("window not mapped: %+v", caps)
	}
}

// The new vendor window fields join the EXISTING lowest precedence tier
// (context_length), so max_model_len and Anthropic max_input_tokens still win
// and no two sources mix into one entry (issue #108).
func TestWindowPrecedenceWithNewVendorFields(t *testing.T) {
	cases := []struct {
		name        string
		body        string
		window      int
		inputTokens *int
	}{
		{"max_model_len beats max_context_length",
			`{"data":[{"id":"m","max_model_len":32768,"max_context_length":128000}]}`,
			32768, ptr(32768)},
		{"unusable max_model_len falls through to context_length",
			`{"data":[{"id":"m","max_model_len":"big","context_length":8192}]}`,
			8192, nil},
		{"zero max_model_len is unstated, not a window",
			`{"data":[{"id":"m","max_model_len":0,"context_length":8192}]}`,
			8192, nil},
		{"max_input_tokens beats context_window",
			`{"data":[{"id":"m","max_input_tokens":200000,"context_window":128000}]}`,
			200000, ptr(200000)},
		{"context_length outranks max_context_length",
			`{"data":[{"id":"m","context_length":64000,"max_context_length":128000}]}`,
			64000, nil},
		{"max_context_length alone states window only",
			`[{"id":"m","max_context_length":128000}]`,
			128000, nil},
		{"context_window alone states window only",
			`{"data":[{"id":"m","context_window":128000}]}`,
			128000, nil},
		{"max_output_tokens never feeds the window",
			`{"data":[{"id":"m","max_output_tokens":8192}]}`,
			0, nil},
		// Out-of-range upper tiers fall through to the next stated source
		// rather than blocking it (issue #108 review).
		{"out-of-range max_input_tokens falls through to context_length",
			`{"data":[{"id":"m","max_input_tokens":2147483648,"context_length":131072}]}`,
			131072, nil},
		{"malformed max_context_length falls through to context_window",
			`[{"id":"m","max_context_length":"huge","context_window":128000}]`,
			128000, nil},
		{"max_context_length outranks context_window in the same tier",
			`{"data":[{"id":"m","max_context_length":128000,"context_window":64000}]}`,
			128000, nil},
	}
	for _, tc := range cases {
		models, _, _, err := parseModelsResponse([]byte(tc.body))
		if err != nil {
			t.Fatalf("%s: parse: %v", tc.name, err)
		}
		caps := models["m"].capabilities
		if tc.window == 0 {
			if caps != nil && (caps.ContextWindow != nil || caps.MaxInputTokens != nil) {
				t.Errorf("%s: nothing window-shaped is stated, got %+v", tc.name, caps)
			}
			continue
		}
		if caps == nil || caps.ContextWindow == nil || *caps.ContextWindow != tc.window {
			t.Errorf("%s: window = %+v, want %d", tc.name, caps, tc.window)
			continue
		}
		if tc.inputTokens == nil {
			if caps.MaxInputTokens != nil {
				t.Errorf("%s: input maximum must stay unstated, got %d", tc.name, *caps.MaxInputTokens)
			}
		} else if caps.MaxInputTokens == nil || *caps.MaxInputTokens != *tc.inputTokens {
			t.Errorf("%s: input maximum = %+v, want %d", tc.name, caps.MaxInputTokens, *tc.inputTokens)
		}
	}
}

// End-to-end through the catalog: an openai-dialect provider serving the
// Mistral bare-array shape must be discovered with its stated window (issue
// #108).
func TestCatalogDiscoversBareArrayProvider(t *testing.T) {
	mistralSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Write([]byte(mistralFixture))
	}))
	defer mistralSrv.Close()

	rawYAML := `
version: 2
providers:
  mistral:
    endpoint:
      dialects: [openai]
      base_url: ` + mistralSrv.URL + `
    local: false
    keys: ["mis-key"]
    passthrough:
      - "mistral-*"
virtual_keys:
  k1: { name: test, key: vk-1 }
`
	cfg, err := config.Load([]byte(rawYAML), config.LoadOptions{})
	if err != nil {
		t.Fatalf("load config: %v", err)
	}
	cat, err := New(cfg, nil)
	if err != nil {
		t.Fatalf("new catalog: %v", err)
	}
	cat.RefreshAll(context.Background())

	e, ok := cat.Get("mistral/mistral-large-conversational")
	if !ok || e.Status != StatusHealthy {
		t.Fatalf("bare-array provider not discovered: %+v", e)
	}
	if e.Capabilities == nil || e.Capabilities.ContextWindow == nil || *e.Capabilities.ContextWindow != 128000 {
		t.Fatalf("max_context_length not discovered: %+v", e.Capabilities)
	}
	if src := e.CapSources.Source("context_window"); src == nil || src.Kind != config.SourceDiscovery {
		t.Fatalf("context_window provenance = %+v, want discovery", src)
	}
	// The Mistral capability booleans discovered end-to-end (issue #110) carry
	// discovery provenance like every other vendor model-list value: this ID
	// matches no embedded-table rule, so each stated flag must trace to the
	// list itself.
	if e.Capabilities.Vision == nil || *e.Capabilities.Vision ||
		e.Capabilities.Tools == nil || !*e.Capabilities.Tools ||
		e.Capabilities.Reasoning == nil || *e.Capabilities.Reasoning {
		t.Fatalf("Mistral capability booleans not discovered: %+v", e.Capabilities)
	}
	for _, field := range [...]string{"vision", "tools", "reasoning"} {
		if src := e.CapSources.Source(field); src == nil || src.Kind != config.SourceDiscovery {
			t.Errorf("%s provenance = %+v, want discovery", field, src)
		}
	}
	// structured_outputs is not in Mistral's live schema and not a capability
	// marv maps for Mistral: the fixture's defensive key must stay absent (no
	// provenance, nil flag).
	if e.Capabilities.StructuredOutputs != nil {
		t.Errorf("structured_outputs must stay unmapped for Mistral, got %+v", *e.Capabilities.StructuredOutputs)
	}
}
