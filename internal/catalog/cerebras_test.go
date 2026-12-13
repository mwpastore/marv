package catalog

import (
	"context"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	"github.com/mwpastore/marv/internal/config"
)

// Cerebras public model-metadata merge (issue #114): the trigger is the
// base_url HOST (config.CerebrasAPIHost), so the tests keep the real host in
// the config and route the client's requests to a local httptest server with
// a rewriting transport — the host check itself is exercised as-is.

// cerebrasRewriteTransport routes every request to the test server while
// leaving the URL host recorded on the request otherwise intact.
type cerebrasRewriteTransport struct {
	srv *httptest.Server
}

func (tr cerebrasRewriteTransport) RoundTrip(r *http.Request) (*http.Response, error) {
	out := r.Clone(r.Context())
	out.URL.Scheme = "http"
	out.URL.Host = tr.srv.Listener.Addr().String()
	return http.DefaultTransport.RoundTrip(out)
}

// cerebrasMainList is the bare authenticated /v1/models shape: IDs and
// nothing else, which is why the public endpoint fills nearly everything.
const cerebrasMainList = `{"object":"list","data":[
	{"id":"qwen-3.8-27b","object":"model","created":0,"owned_by":"Cerebras"},
	{"id":"main-only-model","object":"model","created":0,"owned_by":"Cerebras"}]}`

// cerebrasPublicList is the live-probed (2026-12-13) public endpoint shape:
// nested capabilities booleans and limits, plus fields marv does not map
// (json_mode among them: deliberately not a structured-output signal).
const cerebrasPublicList = `{"object":"list","data":[
	{"id":"qwen-3.8-27b","object":"model",
	 "capabilities":{"streaming":true,"function_calling":true,"structured_outputs":true,"vision":false,"json_mode":true,"tools":true,"tool_choice":true,"parallel_tool_calls":false,"response_format":true,"reasoning":true},
	 "limits":{"max_context_length":131072,"max_completion_tokens":40960,"requests_per_minute":null,"tokens_per_minute":null},
	 "supported_parameters":{"temperature":true},
	 "deprecated":false,"preview":false,"quantization":"FP16/8 (weights only)"},
	{"id":"public-only-model","capabilities":{"vision":true},"limits":{"max_context_length":1024}}]}`

type cerebrasFixture struct {
	mainBody       string
	mainStatus     int // 0 means 200 for the main /v1/models list
	publicBody     string
	publicStatus   int         // 0 means 200 for the public endpoint
	resetPublic    bool        // hijack and close the public connection
	providerName   string      // defaults to "cbtest"; "cerebras" + omitBaseURL exercises the name default
	omitBaseURL    bool        // leave endpoint.base_url out so the provider-name default supplies it
	capturedHeader http.Header // headers of the public request, nil when it was never contacted
}

func cerebrasCatalog(t *testing.T, fx *cerebrasFixture) *Catalog {
	t.Helper()
	var mu sync.Mutex
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/v1/models":
			if fx.mainStatus != 0 {
				w.WriteHeader(fx.mainStatus)
				return
			}
			w.Write([]byte(fx.mainBody))
		case "/public/v1/models":
			mu.Lock()
			fx.capturedHeader = r.Header.Clone()
			mu.Unlock()
			switch {
			case fx.resetPublic:
				hj, ok := w.(http.Hijacker)
				if !ok {
					t.Errorf("server does not support connection hijacking")
					w.WriteHeader(http.StatusInternalServerError)
					return
				}
				conn, _, err := hj.Hijack()
				if err != nil {
					t.Errorf("hijack: %v", err)
					return
				}
				conn.Close()
			case fx.publicStatus != 0:
				w.WriteHeader(fx.publicStatus)
			case fx.publicBody != "":
				w.Write([]byte(fx.publicBody))
			default:
				http.NotFound(w, r)
			}
		default:
			http.NotFound(w, r)
		}
	}))
	t.Cleanup(srv.Close)

	name := fx.providerName
	if name == "" {
		name = "cbtest"
	}
	endpoint := "    endpoint:\n      dialects: [openai]\n      base_url: https://api.cerebras.ai\n"
	if fx.omitBaseURL {
		endpoint = ""
	}
	rawYAML := "\nversion: 2\nserver:\n  allow_anonymous: true\nproviders:\n  " +
		name + ":\n" + endpoint + "    keys: [\"cb-key\"]\n    passthrough: [\"*\"]\n"
	cfg, err := config.Load([]byte(rawYAML), config.LoadOptions{})
	if err != nil {
		t.Fatalf("load config: %v", err)
	}
	cat, err := New(cfg, nil)
	if err != nil {
		t.Fatalf("new catalog: %v", err)
	}
	cat.client = &http.Client{Transport: cerebrasRewriteTransport{srv: srv}}
	cat.RefreshAll(context.Background())
	return cat
}

// The merge success path, per field: booleans in both directions, the
// window-only semantics of max_context_length, the output-cap slot, the
// skip of public-only IDs, main-only IDs untouched, and SourceDiscovery
// provenance end-to-end.
func TestCerebrasPublicEndpointFillsUnstatedFields(t *testing.T) {
	cat := cerebrasCatalog(t, &cerebrasFixture{mainBody: cerebrasMainList, publicBody: cerebrasPublicList})

	e, ok := cat.Get("cbtest/qwen-3.8-27b")
	if !ok || e.Status != StatusHealthy {
		t.Fatalf("model not discovered healthy: %+v", e)
	}
	caps := e.Capabilities
	if caps == nil {
		t.Fatal("capabilities nil after merge")
	}
	// Stated false is vendor knowledge and maps (both directions, #110 pattern).
	if caps.Vision == nil || *caps.Vision {
		t.Errorf("vision = %+v, want stated false", caps.Vision)
	}
	if caps.Tools == nil || !*caps.Tools {
		t.Errorf("tools = %+v, want true", caps.Tools)
	}
	if caps.StructuredOutputs == nil || !*caps.StructuredOutputs {
		t.Errorf("structured_outputs = %+v, want true", caps.StructuredOutputs)
	}
	if caps.Reasoning == nil || !*caps.Reasoning {
		t.Errorf("reasoning = %+v, want true", caps.Reasoning)
	}
	// max_context_length is window-only: it must never derive MaxInputTokens.
	if caps.ContextWindow == nil || *caps.ContextWindow != 131072 {
		t.Errorf("context_window = %+v, want 131072", caps.ContextWindow)
	}
	if caps.MaxInputTokens != nil {
		t.Errorf("max_input_tokens must stay unstated for a window-only source, got %d", *caps.MaxInputTokens)
	}
	if caps.MaxOutputTokens == nil || *caps.MaxOutputTokens != 40960 {
		t.Errorf("max_output_tokens = %+v, want 40960", caps.MaxOutputTokens)
	}
	// Every merged field traces to discovery, like all other runtime layers.
	for _, field := range [...]string{"vision", "tools", "structured_outputs", "reasoning", "context_window", "max_output_tokens"} {
		if src := e.CapSources.Source(field); src == nil || src.Kind != config.SourceDiscovery {
			t.Errorf("%s provenance = %+v, want discovery", field, src)
		}
	}
	// Public-only IDs are NOT added: the main list is authoritative.
	if _, ok := cat.Get("cbtest/public-only-model"); ok {
		t.Error("public-only model must not be added to discovery")
	}
	// A main-list ID absent from the public response keeps its discovery as-is.
	m, ok := cat.Get("cbtest/main-only-model")
	if !ok || m.Status != StatusHealthy {
		t.Fatalf("main-only model not discovered healthy: %+v", m)
	}
	assertNoCerebrasMerge(t, m.Capabilities)
}

// assertNoCerebrasMerge checks that none of the public endpoint's mapped
// fields carry a value (ModelEntry.Capabilities is always allocated, so the
// check is per field, not per pointer).
func assertNoCerebrasMerge(t *testing.T, caps *config.Capabilities) {
	t.Helper()
	if caps == nil {
		return
	}
	for _, f := range [...]struct {
		name string
		set  bool
	}{
		{"vision", caps.Vision != nil},
		{"tools", caps.Tools != nil},
		{"structured_outputs", caps.StructuredOutputs != nil},
		{"reasoning", caps.Reasoning != nil},
		{"context_window", caps.ContextWindow != nil},
		{"max_output_tokens", caps.MaxOutputTokens != nil},
	} {
		if f.set {
			t.Errorf("%s must stay unmerged, got a value in %+v", f.name, caps)
		}
	}
}

// A value the main list stated wins over the public endpoint: the public
// endpoint fills UNSTATED fields only, and each field keeps one source.
func TestCerebrasPublicMergeKeepsMainListStatedValues(t *testing.T) {
	main := `{"object":"list","data":[
		{"id":"stated-model","context_length":65536,"capabilities":{"vision":true}}]}`
	public := `{"object":"list","data":[
		{"id":"stated-model","capabilities":{"vision":false,"reasoning":true},
		 "limits":{"max_context_length":131072,"max_completion_tokens":8192}}]}`
	cat := cerebrasCatalog(t, &cerebrasFixture{mainBody: main, publicBody: public})

	e, ok := cat.Get("cbtest/stated-model")
	if !ok || e.Status != StatusHealthy {
		t.Fatalf("model not discovered healthy: %+v", e)
	}
	caps := e.Capabilities
	if caps == nil {
		t.Fatal("capabilities nil after merge")
	}
	// The main list's context_length (65536) outranks the public figure.
	if caps.ContextWindow == nil || *caps.ContextWindow != 65536 {
		t.Errorf("context_window = %+v, want the main list's 65536", caps.ContextWindow)
	}
	// The main list's stated vision (true) outranks the public false.
	if caps.Vision == nil || !*caps.Vision {
		t.Errorf("vision = %+v, want the main list's true", caps.Vision)
	}
	// Unstated on the main list, so the public endpoint fills them.
	if caps.MaxOutputTokens == nil || *caps.MaxOutputTokens != 8192 {
		t.Errorf("max_output_tokens = %+v, want the public 8192", caps.MaxOutputTokens)
	}
	if caps.Reasoning == nil || !*caps.Reasoning {
		t.Errorf("reasoning = %+v, want the public true", caps.Reasoning)
	}
}

// The public fetch is optional metadata: ANY failure must never fail
// discovery, never mark the provider unhealthy, and never drop main-list
// data.
func TestCerebrasPublicFetchFailureKeepsDiscovery(t *testing.T) {
	// The main list here states a window, so the failure cases also pin that
	// main-list data is never dropped.
	main := `{"object":"list","data":[
		{"id":"qwen-3.8-27b","context_length":32768}]}`
	cases := []struct {
		name string
		fx   cerebrasFixture
	}{
		{"public endpoint 500s", cerebrasFixture{mainBody: main, publicBody: cerebrasPublicList, publicStatus: 500}},
		{"public body malformed", cerebrasFixture{mainBody: main, publicBody: `{"data": [{"id":`}},
		{"public connection reset", cerebrasFixture{mainBody: main, resetPublic: true}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			cat := cerebrasCatalog(t, &tc.fx)
			e, ok := cat.Get("cbtest/qwen-3.8-27b")
			if !ok || e.Status != StatusHealthy {
				t.Fatalf("discovery must stay healthy with main-list data: %+v", e)
			}
			if e.Capabilities == nil || e.Capabilities.ContextWindow == nil || *e.Capabilities.ContextWindow != 32768 {
				t.Errorf("main-list window must survive the failure, got %+v", e.Capabilities)
			}
			// Nothing the public endpoint states that the main list does not may
			// have been merged on top (context_window is exempt: the main list
			// itself states it above).
			if c := e.Capabilities; c.Vision != nil || c.Tools != nil || c.StructuredOutputs != nil ||
				c.Reasoning != nil || c.MaxOutputTokens != nil {
				t.Errorf("nothing from the public endpoint may be merged after a failure, got %+v", c)
			}
		})
	}
}

// The public fetch runs only AFTER the main list succeeds: when /v1/models
// fails, the provider is unhealthy and the public endpoint is never touched.
// This pins the hook ordering in fetchAllModels against a refactor that
// moves the merge before the main-fetch error check.
func TestCerebrasPublicFetchSkippedWhenMainListFails(t *testing.T) {
	fx := &cerebrasFixture{mainBody: cerebrasMainList, publicBody: cerebrasPublicList, mainStatus: 500}
	cat := cerebrasCatalog(t, fx)

	status, _, _, ok := cat.ProviderHealth("cbtest")
	if !ok || status != StatusUnhealthy {
		t.Fatalf("provider must end unhealthy when the main list fails, got %v (ok=%v)", status, ok)
	}
	if fx.capturedHeader != nil {
		t.Errorf("the public endpoint must not be contacted when the main list fails, headers seen: %v", fx.capturedHeader)
	}
}

// The public request must NEVER carry the provider key or any auth header:
// the endpoint is unauthenticated, and forwarding a key would leak it to a
// surface that does not need it. Checked wholesale — no header NAME may
// contain "auth" or "api-key" (any casing), and no VALUE may contain the
// config key — so a leak via any other header name is caught too.
func TestCerebrasPublicRequestCarriesNoAuth(t *testing.T) {
	fx := &cerebrasFixture{mainBody: cerebrasMainList, publicBody: cerebrasPublicList}
	cerebrasCatalog(t, fx)
	if fx.capturedHeader == nil {
		t.Fatal("the public endpoint was never contacted")
	}
	for name, values := range fx.capturedHeader {
		lower := strings.ToLower(name)
		if strings.Contains(lower, "auth") || strings.Contains(lower, "api-key") {
			t.Errorf("public request carried header %q, want no auth-shaped header at all", name)
		}
		for _, v := range values {
			if strings.Contains(v, "cb-key") {
				t.Errorf("public request leaked the provider key in header %q", name)
			}
		}
	}
}

// A provider NAMED cerebras with no endpoint.base_url gets the name-default
// base_url, which must still trigger the merge: this pins the consistency
// between config.CerebrasAPIHost and the providerDefaults "cerebras" row
// end-to-end (a drift between the two would silently disable the merge for
// the documented default config).
func TestCerebrasDefaultBaseURLMerges(t *testing.T) {
	fx := &cerebrasFixture{
		mainBody:     cerebrasMainList,
		publicBody:   cerebrasPublicList,
		providerName: "cerebras",
		omitBaseURL:  true,
	}
	cat := cerebrasCatalog(t, fx)

	if fx.capturedHeader == nil {
		t.Fatal("the name-default base_url must trigger the public endpoint")
	}
	e, ok := cat.Get("cerebras/qwen-3.8-27b")
	if !ok || e.Status != StatusHealthy {
		t.Fatalf("model not discovered healthy: %+v", e)
	}
	if e.Capabilities == nil || e.Capabilities.ContextWindow == nil || *e.Capabilities.ContextWindow != 131072 {
		t.Fatalf("public endpoint not merged for the name-default base_url, got %+v", e.Capabilities)
	}
}

// Synonym precedence and the json_mode guard, pinned: function_calling
// states FALSE while tools states TRUE, so the FIRST stated member wins and
// Tools ends up false (swapping the argument order would flip this); and
// json_mode alone must NOT set StructuredOutputs (spec.md deliberately does
// not treat OpenAI JSON mode as a structured-output signal).
func TestCerebrasPublicToolsPrecedenceAndJSONModeIgnored(t *testing.T) {
	public := `{"object":"list","data":[
		{"id":"qwen-3.8-27b","capabilities":{"function_calling":false,"tools":true,"structured_outputs":true,"json_mode":false}},
		{"id":"main-only-model","capabilities":{"json_mode":true}}]}`
	cat := cerebrasCatalog(t, &cerebrasFixture{mainBody: cerebrasMainList, publicBody: public})

	e, ok := cat.Get("cbtest/qwen-3.8-27b")
	if !ok || e.Status != StatusHealthy {
		t.Fatalf("model not discovered healthy: %+v", e)
	}
	if e.Capabilities == nil {
		t.Fatal("capabilities nil after merge")
	}
	// The first stated member of the pair wins: function_calling false.
	if e.Capabilities.Tools == nil || *e.Capabilities.Tools {
		t.Errorf("tools = %+v, want the first stated member (function_calling false)", e.Capabilities.Tools)
	}
	// structured_outputs is the sole reader of the slot, so its stated true
	// maps even though json_mode states the opposite.
	if e.Capabilities.StructuredOutputs == nil || !*e.Capabilities.StructuredOutputs {
		t.Errorf("structured_outputs = %+v, want the stated true (json_mode must not be read)", e.Capabilities.StructuredOutputs)
	}
	// A json_mode-only statement leaves StructuredOutputs unstated.
	m, ok := cat.Get("cbtest/main-only-model")
	if !ok || m.Status != StatusHealthy {
		t.Fatalf("main-only model not discovered healthy: %+v", m)
	}
	if m.Capabilities != nil && m.Capabilities.StructuredOutputs != nil {
		t.Errorf("json_mode alone must not set structured_outputs, got %+v", *m.Capabilities.StructuredOutputs)
	}
}

// Per-entry and per-field leniency: a member that is not an object at all is
// skipped without touching its siblings, a wrong-typed member degrades that
// one field, and a junk entry whose ID IS in the main list merges nothing.
func TestCerebrasPublicGarbageEntryLeniency(t *testing.T) {
	public := `{"object":"list","data":[
		"not-an-object",
		{"id":"main-only-model","capabilities":123,"limits":"nope"},
		{"id":"qwen-3.8-27b","capabilities":{"vision":"yes","reasoning":true,"function_calling":"sure"},
		 "limits":{"max_context_length":"huge","max_completion_tokens":40960}}]}`
	cat := cerebrasCatalog(t, &cerebrasFixture{mainBody: cerebrasMainList, publicBody: public})

	// The junk entry's ID is in the main list, so it reaches the merge and
	// must degrade to no metadata without dropping anything.
	junk, ok := cat.Get("cbtest/main-only-model")
	if !ok || junk.Status != StatusHealthy {
		t.Fatalf("junk-entry model not discovered healthy: %+v", junk)
	}
	assertNoCerebrasMerge(t, junk.Capabilities)

	e, ok := cat.Get("cbtest/qwen-3.8-27b")
	if !ok || e.Status != StatusHealthy {
		t.Fatalf("model not discovered healthy: %+v", e)
	}
	caps := e.Capabilities
	if caps == nil {
		t.Fatal("capabilities nil after merge")
	}
	if caps.Vision != nil {
		t.Errorf("a wrong-typed vision must degrade that flag only, got %+v", *caps.Vision)
	}
	if caps.Tools != nil {
		t.Errorf("a wrong-typed function_calling/tools pair must degrade that flag only, got %+v", *caps.Tools)
	}
	if caps.ContextWindow != nil {
		t.Errorf("a wrong-typed max_context_length must degrade that limit only, got %+v", *caps.ContextWindow)
	}
	if caps.Reasoning == nil || !*caps.Reasoning {
		t.Errorf("reasoning = %+v, want the stated true", caps.Reasoning)
	}
	if caps.MaxOutputTokens == nil || *caps.MaxOutputTokens != 40960 {
		t.Errorf("max_output_tokens = %+v, want the stated 40960", caps.MaxOutputTokens)
	}
}

// The trigger is host-keyed: a provider on any other host never touches the
// public path, and a gateway-fronted Cerebras (base_url elsewhere) does not
// get the merge. The positive cases pin the EXACT output URL, so a
// path-append implementation (which would also satisfy a suffix check) fails.
func TestCerebrasPublicURLHostKeyed(t *testing.T) {
	for _, base := range [...]string{
		"https://api.cerebras.ai",
		"https://API.Cerebras.AI",
		"https://api.cerebras.ai/some/path",
		"https://api.cerebras.ai/v1",
		"https://api.cerebras.ai:8443",
	} {
		if _, ok := cerebrasPublicModelsURL(base); !ok {
			t.Errorf("base %q must trigger the public endpoint", base)
		}
	}
	for _, tc := range [...]struct{ base, want string }{
		{"https://api.cerebras.ai", "https://api.cerebras.ai/public/v1/models"},
		{"https://api.cerebras.ai/some/path", "https://api.cerebras.ai/public/v1/models"},
		{"https://api.cerebras.ai/v1", "https://api.cerebras.ai/public/v1/models"},
		{"https://api.cerebras.ai:8443", "https://api.cerebras.ai:8443/public/v1/models"},
	} {
		u, ok := cerebrasPublicModelsURL(tc.base)
		if !ok || u != tc.want {
			t.Errorf("cerebrasPublicModelsURL(%q) = %q (ok=%v), want %q", tc.base, u, ok, tc.want)
		}
	}
	for _, base := range [...]string{
		"https://gateway.internal.example.com",
		"https://api.cerebras.ai.gateway.example.com",
		"https://api.openai.com",
		"",
		"not a url",
	} {
		if _, ok := cerebrasPublicModelsURL(base); ok {
			t.Errorf("base %q must not trigger the public endpoint", base)
		}
	}
}
