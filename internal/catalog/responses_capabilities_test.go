package catalog

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/mwpastore/marv/internal/config"
)

// newLearnedOverlayCatalog builds a catalog with three discovered passthrough
// models: "m" with nothing declared, "claimson" with responses_api: true, and
// "tooled" with a declared capability (tools: true) but no responses_api —
// the entry that exercises the overlay's Capabilities-copy branch.
func newLearnedOverlayCatalog(t *testing.T) *Catalog {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/v1/models" {
			w.Write([]byte(`{"data":[{"id":"m"},{"id":"claimson"},{"id":"tooled"}]}`))
			return
		}
		http.NotFound(w, r)
	}))
	t.Cleanup(srv.Close)
	rawYAML := `
version: 2
server:
  allow_anonymous: true
providers:
  learn:
    endpoint:
      engine: vllm
      base_url: ` + srv.URL + `
    keys: ["k"]
    discover: true
    passthrough: ["m", "claimson", "tooled"]
    aliases:
      - match: "m"
        as: "alias"
    models:
      claimson:
        capabilities:
          responses_api: true
      tooled:
        capabilities:
          tools: true
`
	cfg, err := config.Load([]byte(rawYAML), config.LoadOptions{})
	if err != nil {
		t.Fatalf("load config: %v", err)
	}
	cat, err := New(cfg, nil)
	if err != nil {
		t.Fatalf("catalog: %v", err)
	}
	cat.RefreshAll(context.Background())
	return cat
}

// The learned responses_api negative is a read-time overlay: it fills only what
// all four layers left nil, never outranks a declared or discovered value, is
// keyed by provider + upstream model ID, carries `learned` provenance, expires
// with its TTL, and never mutates the shared catalog entry.
func TestLearnedResponsesMissingOverlay(t *testing.T) {
	cat := newLearnedOverlayCatalog(t)

	e, ok := cat.Get("learn/m")
	if !ok || e.Capabilities == nil || e.Capabilities.ResponsesAPI != nil {
		t.Fatalf("precondition: learn/m must start without a responses_api value, got %+v", e)
	}

	cat.NoteResponsesMissing("learn", "m")
	e, _ = cat.Get("learn/m")
	if e.Capabilities == nil || e.Capabilities.ResponsesAPI == nil || *e.Capabilities.ResponsesAPI {
		t.Fatalf("a live learned negative must read as responses_api: false, got %+v", e.Capabilities)
	}
	src := e.CapSources.Source("responses_api")
	if src == nil || src.Kind != config.SourceLearned || src.Note == "" {
		t.Fatalf("learned provenance must carry the learned kind and an operator-facing note, got %+v", src)
	}
	if src.Note != learnedResponsesNote {
		t.Fatalf("the provenance note must be the fixed operator-facing text: %q", src.Note)
	}

	// A declared value always wins: the overlay only fills a nil field.
	cat.NoteResponsesMissing("learn", "claimson")
	e, _ = cat.Get("learn/claimson")
	if e.Capabilities == nil || e.Capabilities.ResponsesAPI == nil || !*e.Capabilities.ResponsesAPI {
		t.Fatalf("declared responses_api: true must not be overruled by a learned negative, got %+v", e.Capabilities)
	}
	if s := e.CapSources.Source("responses_api"); s == nil || s.Kind == config.SourceLearned {
		t.Fatalf("a declared value must keep its own provenance, got %+v", s)
	}

	// The dashboard-facing accessors see the overlay too.
	for name, entries := range map[string][]*ModelEntry{"ListExposed": cat.ListExposed(), "ListAll": cat.ListAll()} {
		found := false
		for _, e := range entries {
			if e.ID != "learn/m" {
				continue
			}
			found = true
			if e.Capabilities == nil || e.Capabilities.ResponsesAPI == nil || *e.Capabilities.ResponsesAPI {
				t.Fatalf("%s must apply the learned overlay, got %+v", name, e.Capabilities)
			}
		}
		if !found {
			t.Fatalf("%s must list learn/m", name)
		}
	}

	// Deep-copy safety: mutating an overlaid copy must not touch the shared
	// entry. Re-fetch first: the copy under test is the overlaid learn/m entry,
	// not the claimson entry the checks above last read into e.
	e, _ = cat.Get("learn/m")
	yes := true
	e.Capabilities.ResponsesAPI = &yes
	// An overlaid entry always carries a non-nil provenance map; the guard only
	// keeps a regressed overlay (one that skips the branch and returns the shared
	// nil map) from panicking here before the assertions below can name the leak.
	if e.CapSources != nil {
		e.CapSources["responses_api"] = config.CapabilitySource{Kind: config.SourceModelConfig}
	}
	e2, _ := cat.Get("learn/m")
	if e2.Capabilities.ResponsesAPI == nil || *e2.Capabilities.ResponsesAPI {
		t.Fatalf("the overlay must deep-copy Capabilities, a later Get saw %+v", e2.Capabilities.ResponsesAPI)
	}
	if s := e2.CapSources.Source("responses_api"); s == nil || s.Kind != config.SourceLearned {
		t.Fatalf("the overlay must deep-copy the provenance map, a later Get saw %+v", s)
	}

	// The same for an entry that already carried a declared capability: the
	// overlay's Capabilities-copy branch (not the nil-entry branch) must isolate
	// the whole struct, and a provenance key the overlay never writes must not
	// leak into the shared map.
	cat.NoteResponsesMissing("learn", "tooled")
	et, ok := cat.Get("learn/tooled")
	if !ok || et.Capabilities == nil || et.Capabilities.Tools == nil || !*et.Capabilities.Tools ||
		et.Capabilities.ResponsesAPI == nil || *et.Capabilities.ResponsesAPI {
		t.Fatalf("precondition: learn/tooled must read tools: true and a learned responses_api: false, got %+v", et)
	}
	no := false
	et.Capabilities.Tools = &no
	et.Capabilities.ResponsesAPI = &yes
	et.CapSources["vision"] = config.CapabilitySource{Kind: config.SourceModelConfig}
	et2, _ := cat.Get("learn/tooled")
	if et2.Capabilities == nil || et2.Capabilities.Tools == nil || !*et2.Capabilities.Tools {
		t.Fatalf("mutating the overlaid copy must not touch the shared Capabilities, a later Get saw tools=%+v", et2.Capabilities.Tools)
	}
	if et2.Capabilities.ResponsesAPI == nil || *et2.Capabilities.ResponsesAPI {
		t.Fatalf("mutating the overlaid copy must not touch the shared Capabilities, a later Get saw responses_api=%+v", et2.Capabilities.ResponsesAPI)
	}
	if _, leaked := et2.CapSources["vision"]; leaked {
		t.Fatalf("mutating the overlaid provenance copy must not touch the shared map, a later Get saw a vision source")
	}

	// Aliases sharing the upstream ID share the learned knowledge: the store is
	// keyed by provider + upstream model ID, not by canonical name.
	ea, ok := cat.Get("learn/alias")
	if !ok || ea.Capabilities == nil || ea.Capabilities.ResponsesAPI == nil || *ea.Capabilities.ResponsesAPI {
		t.Fatalf("an alias of the learned upstream must see the same negative, got %+v", ea)
	}
	if s := ea.CapSources.Source("responses_api"); s == nil || s.Kind != config.SourceLearned {
		t.Fatalf("alias provenance must be learned, got %+v", s)
	}

	// A refresh must not wipe the negative: it is not discovery state.
	cat.NoteResponsesMissing("learn", "m")
	cat.RefreshAll(context.Background())
	e, _ = cat.Get("learn/m")
	if e.Capabilities == nil || e.Capabilities.ResponsesAPI == nil || *e.Capabilities.ResponsesAPI {
		t.Fatalf("RefreshAll must not wipe the learned negative, got %+v", e.Capabilities)
	}
	if s := e.CapSources.Source("responses_api"); s == nil || s.Kind != config.SourceLearned {
		t.Fatalf("RefreshAll lost the learned provenance, got %+v", s)
	}

	// The note states the TTL minute count exactly once, and the number it
	// states is the constant's: a hardcoded note that drifted from the TTL, or
	// a TTL bump that forgot the note, both fail here. (Scanning for OTHER
	// fixed minute counts cannot: "15 minutes" contains "5 minutes", so a
	// legitimate TTL bump to 15 would spuriously fail.)
	minutes := int(ResponsesLearnedTTL.Minutes())
	matches := regexp.MustCompile(`(\d+) minutes`).FindAllStringSubmatch(learnedResponsesNote, -1)
	if len(matches) != 1 || matches[0][1] != strconv.Itoa(minutes) {
		t.Fatalf("the note must state the TTL minute count (%d) exactly once: %q", minutes, learnedResponsesNote)
	}

	// After the TTL lapses the field is unknown again and the route is asked for.
	cat.NoteResponsesMissingForTest("learn", "m", time.Now().Add(-time.Second))
	e, _ = cat.Get("learn/m")
	if e.Capabilities == nil || e.Capabilities.ResponsesAPI != nil {
		t.Fatalf("an expired learned negative must leave the field unknown, got %+v", e.Capabilities)
	}
	if s := e.CapSources.Source("responses_api"); s != nil {
		t.Fatalf("an expired learned negative must leave no provenance, got %+v", s)
	}
}

// Concurrent readers (Get, ListExposed, ListAll) and learned-negative writers
// must not race: the overlay runs on every Get.
func TestLearnedResponsesMissingConcurrentAccess(t *testing.T) {
	cat := newLearnedOverlayCatalog(t)
	var wg sync.WaitGroup
	for i := 0; i < 4; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := 0; j < 200; j++ {
				cat.Get("learn/m")
				cat.ListExposed()
				cat.ListAll()
			}
		}()
	}
	for i := 0; i < 2; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := 0; j < 200; j++ {
				cat.NoteResponsesMissing("learn", "m")
			}
		}()
	}
	wg.Wait()
}

// responses_api and hosted_tools fail open when unknown and reject only on a
// stated mismatch, and only for a request that came in on /v1/responses.
func TestCheckCapabilitiesResponsesAPIAndHostedTools(t *testing.T) {
	yes, no := true, false
	responsesReq := RequestCapabilities{ResponsesAPI: true, HostedTools: []string{"web_search_preview", "mcp"}}

	if err := CheckCapabilities(&config.Capabilities{}, responsesReq); err != nil {
		t.Fatalf("unknown must fail open: %v", err)
	}
	if err := CheckCapabilities(&config.Capabilities{ResponsesAPI: &yes, HostedTools: &[]string{"mcp", "web_search"}}, responsesReq); err != nil {
		t.Fatalf("declared support must pass: %v", err)
	}
	// A model that is not served through the Responses API still takes other requests.
	if err := CheckCapabilities(&config.Capabilities{ResponsesAPI: &no, HostedTools: &[]string{}}, RequestCapabilities{HasTools: true}); err != nil {
		t.Fatalf("a non-Responses request must not be checked: %v", err)
	}

	sources := config.CapabilityProvenance{
		"responses_api": {Kind: config.SourceProviderDefault},
		"hosted_tools":  {Kind: config.SourceModelConfig},
	}
	err := CheckCapabilitiesWithSources(&config.Capabilities{ResponsesAPI: &no}, sources, responsesReq)
	var ce *CapabilityError
	if !errors.As(err, &ce) || ce.Field != "responses_api" || ce.Source == nil || ce.Source.Kind != config.SourceProviderDefault {
		t.Fatalf("responses_api: false must reject with its source, got %v", err)
	}

	err = CheckCapabilitiesWithSources(&config.Capabilities{HostedTools: &[]string{"web_search"}}, sources, responsesReq)
	if !errors.As(err, &ce) || ce.Field != "hosted_tools" || !strings.Contains(ce.Detail, `"mcp"`) {
		t.Fatalf("an undeclared hosted tool must reject naming it, got %v", err)
	}
	if err := CheckCapabilities(&config.Capabilities{HostedTools: &[]string{}}, responsesReq); err == nil {
		t.Fatalf("an empty hosted_tools set supports no hosted tool")
	}
	if err := CheckCapabilities(&config.Capabilities{HostedTools: &[]string{}}, RequestCapabilities{ResponsesAPI: true, HasTools: true}); err != nil {
		t.Fatalf("function tools are not hosted tools: %v", err)
	}

	// The hosted_tools check is scoped to /v1/responses at the check site, not only by callers.
	if err := CheckCapabilities(&config.Capabilities{HostedTools: &[]string{}}, RequestCapabilities{HostedTools: []string{"web_search"}}); err != nil {
		t.Fatalf("hosted tools must not be checked for a non-Responses request: %v", err)
	}
	// Truncation cuts on a character boundary.
	if got := truncateToolType(strings.Repeat("é", 100)); got != strings.Repeat("é", 64)+"..." {
		t.Fatalf("truncateToolType split a character: %q", got)
	}
	if got := truncateToolType(strings.Repeat("é", 64)); got != strings.Repeat("é", 64) {
		t.Fatalf("truncateToolType must leave a 64-character type alone: %q", got)
	}

	long := strings.Repeat("x", 500)
	err = CheckCapabilities(&config.Capabilities{HostedTools: &[]string{}}, RequestCapabilities{ResponsesAPI: true, HostedTools: []string{long}})
	if err == nil || len(err.Error()) > 200 {
		t.Fatalf("a client-supplied tool type must be bounded in the error: %v", err)
	}
}

// Anthropic's Models API states which thinking types a model accepts; that
// becomes the discovered thinking_form, and only when it is fully stated.
func TestVendorEntryCapsAnthropicThinkingForm(t *testing.T) {
	entry := func(thinking string) *config.Capabilities {
		var item modelListEntry
		raw := `{"id":"m","capabilities":{"thinking":` + thinking + `}}`
		if err := json.Unmarshal([]byte(raw), &item); err != nil {
			t.Fatalf("decode %s: %v", raw, err)
		}
		return vendorEntryCaps(item)
	}
	for thinking, want := range map[string]string{
		`{"supported":true,"types":{"adaptive":{"supported":true},"enabled":{"supported":true}}}`:    config.ThinkingFormAdaptive,
		`{"supported":true,"types":{"adaptive":{"supported":true}}}`:                                 config.ThinkingFormAdaptive,
		`{"supported":true,"types":{"adaptive":{"supported":false},"enabled":{"supported":true}}}`:   config.ThinkingFormManual,
		`{"supported":false,"types":{"adaptive":{"supported":false},"enabled":{"supported":false}}}`: config.ThinkingFormNone,
		// Not fully stated: the model-name rule stays in charge.
		`{"supported":true}`: "",
		`{"supported":true,"types":{"enabled":{"supported":true}}}`:    "",
		`{"supported":true,"types":{"adaptive":{"supported":false}}}`:  "",
		`{"supported":true,"types":{"adaptive":"yes","enabled":null}}`: "",
		`{"supported":true,"types":"all"}`:                             "",
		// A foreign sibling does not sink the member that is stated.
		`{"supported":true,"types":{"adaptive":{"supported":true},"enabled":"yes"}}`: config.ThinkingFormAdaptive,
		`{"supported":"yes","types":{"adaptive":{"supported":true}}}`:                config.ThinkingFormAdaptive,
		// The overall gate comes first: unsupported is "none" whatever the types say.
		`{"supported":false}`: config.ThinkingFormNone,
		`{"supported":false,"types":{"adaptive":{"supported":true}}}`: config.ThinkingFormNone,
		`{"supported":false,"types":"all"}`:                           config.ThinkingFormNone,
	} {
		caps := entry(thinking)
		got := ""
		if caps != nil {
			got = caps.ThinkingForm
		}
		if got != want {
			t.Errorf("thinking %s: thinking_form = %q, want %q", thinking, got, want)
		}
	}
	// A discovered form is a valid configured one.
	caps := entry(`{"supported":true,"types":{"adaptive":{"supported":true},"enabled":{"supported":true}}}`)
	if errs := config.ValidateCapabilities("discovered", caps); len(errs) != 0 {
		t.Fatalf("discovered capabilities must validate: %v", errs)
	}
	if caps.Reasoning == nil || !*caps.Reasoning {
		t.Fatalf("thinking.supported must still map to reasoning")
	}

	// A foreign value under types degrades thinking_form only: reasoning, stated by
	// the sibling `supported`, survives.
	for _, thinking := range []string{
		`{"supported":true,"types":{"adaptive":"yes","enabled":null}}`,
		`{"supported":true,"types":{"adaptive":{"supported":"yes"}}}`,
		`{"supported":true,"types":["adaptive"]}`,
	} {
		caps := entry(thinking)
		if caps == nil || caps.Reasoning == nil || !*caps.Reasoning || caps.ThinkingForm != "" {
			t.Errorf("thinking %s: want reasoning true and no thinking_form, got %+v", thinking, caps)
		}
	}
	// And the reverse: a foreign `supported` leaves reasoning unknown without
	// sinking the types.
	caps = entry(`{"supported":"yes","types":{"adaptive":{"supported":false},"enabled":{"supported":true}}}`)
	if caps == nil || caps.Reasoning != nil || caps.ThinkingForm != config.ThinkingFormManual {
		t.Errorf("foreign supported: want reasoning unknown and thinking_form manual, got %+v", caps)
	}
	// Unsupported never leaves reasoning false next to a thinking form that sends one.
	caps = entry(`{"supported":false,"types":{"adaptive":{"supported":true}}}`)
	if caps == nil || caps.Reasoning == nil || *caps.Reasoning || caps.ThinkingForm != config.ThinkingFormNone {
		t.Errorf("unsupported thinking: want reasoning false and thinking_form none, got %+v", caps)
	}
}
