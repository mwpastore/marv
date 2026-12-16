package config

import (
	"encoding/json"
	"reflect"
	"strings"
	"testing"
)

func loadCapsYAML(t *testing.T, capsYAML string) (*Capabilities, error) {
	t.Helper()
	raw := `
version: 2
server:
  allow_anonymous: true
providers:
  p:
    endpoint:
      base_url: http://127.0.0.1:1
    passthrough: ["m"]
    models:
      m:
        capabilities:
` + capsYAML + `
routing:
  catch_all: p/m
`
	cfg, err := Load([]byte(raw), LoadOptions{})
	if err != nil {
		return nil, err
	}
	return cfg.Providers["p"].Models["m"].Capabilities, nil
}

// The request-form and Responses API fields load, and are normalized in place.
func TestCapabilitiesRequestFormsLoadAndNormalize(t *testing.T) {
	caps, err := loadCapsYAML(t, `
          thinking_form: " Adaptive "
          sampling_params: false
          output_limit_field: MAX_COMPLETION_TOKENS
          responses_api: true
          hosted_tools: [web_search, MCP, " code_interpreter", web_search]
`)
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	if caps.ThinkingForm != ThinkingFormAdaptive || caps.OutputLimitField != OutputLimitMaxCompletionTokens {
		t.Fatalf("forms not normalized: %q %q", caps.ThinkingForm, caps.OutputLimitField)
	}
	if caps.SamplingParams == nil || *caps.SamplingParams || caps.ResponsesAPI == nil || !*caps.ResponsesAPI {
		t.Fatalf("flags not loaded: %+v", caps)
	}
	if caps.HostedTools == nil || !reflect.DeepEqual(*caps.HostedTools, []string{"code_interpreter", "mcp", "web_search"}) {
		t.Fatalf("hosted_tools not normalized: %v", caps.HostedTools)
	}
}

// An explicit empty hosted_tools list means "none supported" and is distinct
// from leaving the field out.
func TestCapabilitiesHostedToolsEmptyIsSet(t *testing.T) {
	caps, err := loadCapsYAML(t, "          hosted_tools: []\n")
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	if caps.HostedTools == nil || len(*caps.HostedTools) != 0 {
		t.Fatalf("explicit empty list must load as a set, empty value: %v", caps.HostedTools)
	}
	if got := caps.SetFields(); !reflect.DeepEqual(got, []string{"hosted_tools"}) {
		t.Fatalf("SetFields = %v", got)
	}
	unset, err := loadCapsYAML(t, "          tools: true\n")
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	if unset.HostedTools != nil {
		t.Fatalf("omitted hosted_tools must stay unknown: %v", *unset.HostedTools)
	}

	// The empty set overrides an inherited one, and the merge never aliases either side.
	base := &Capabilities{HostedTools: &[]string{"mcp", "web_search"}}
	merged := base.Merge(caps)
	if merged.HostedTools == nil || len(*merged.HostedTools) != 0 {
		t.Fatalf("empty override must win: %v", merged.HostedTools)
	}
	// A set value always has a non-nil slice behind it, however it was built, so it
	// marshals as [] (none supported) and never as null.
	var nilSlice []string
	for name, c := range map[string]*Capabilities{
		"merge base":     (&Capabilities{HostedTools: &nilSlice}).Merge(nil),
		"merge override": (&Capabilities{}).Merge(&Capabilities{HostedTools: &nilSlice}),
		"clone":          cloneCapabilities(&Capabilities{HostedTools: &nilSlice}),
	} {
		if c.HostedTools == nil || *c.HostedTools == nil {
			t.Fatalf("%s: hosted_tools lost its set-but-empty value", name)
		}
		if b, err := json.Marshal(c); err != nil || string(b) != `{"hosted_tools":[]}` {
			t.Fatalf("%s: marshals as %s (%v), want {\"hosted_tools\":[]}", name, b, err)
		}
	}
	kept := base.Merge(nil)
	(*kept.HostedTools)[0] = "changed"
	if (*base.HostedTools)[0] != "mcp" {
		t.Fatalf("Merge aliased the base hosted_tools")
	}
}

func TestCapabilitiesRequestFormsRejected(t *testing.T) {
	cases := map[string]string{
		`          thinking_form: budget`:                 "thinking_form",
		`          output_limit_field: max_output_tokens`: "output_limit_field",
		`          hosted_tools: [function]`:              "not a hosted tool",
		`          hosted_tools: ["web search"]`:          "not a tool type",
		`          hosted_tools: [""]`:                    "not a tool type",
		`          hosted_tools: [web_search_]`:           "not a tool type",
	}
	for y, want := range cases {
		if _, err := loadCapsYAML(t, y+"\n"); err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("%s: want error containing %q, got %v", strings.TrimSpace(y), want, err)
		}
	}
	// A rejected block is left as written, so validating it again reports the same error.
	caps := &Capabilities{ThinkingForm: "Budget", HostedTools: &[]string{"MCP", "function"}}
	first := ValidateCapabilities("x", caps)
	if len(first) != 2 || caps.ThinkingForm != "Budget" || (*caps.HostedTools)[0] != "MCP" {
		t.Fatalf("rejected block was modified: %+v %v (%v)", caps, *caps.HostedTools, first)
	}
}

func TestSupportsHostedTool(t *testing.T) {
	set := []string{"mcp", "web_search"}
	for typ, want := range map[string]bool{
		"web_search":            true,
		"web_search_preview":    true,
		"web_search_2025_08_26": true,
		"mcp":                   true,
		"web_searching":         false,
		"web":                   false,
		"code_interpreter":      false,
		"":                      false,
	} {
		if got := SupportsHostedTool(set, typ); got != want {
			t.Errorf("SupportsHostedTool(%q) = %v, want %v", typ, got, want)
		}
	}
	// An empty entry (possible only in an unvalidated set) matches nothing.
	for _, typ := range []string{"", "_x", "mcp"} {
		if SupportsHostedTool([]string{""}, typ) {
			t.Errorf("an empty entry must not match %q", typ)
		}
	}
	if SupportsHostedTool(nil, "mcp") {
		t.Errorf("an empty set supports nothing")
	}
}

// chat_completions: false needs a route that is left: an openai provider, and a model not
// declared responses_api: false, as resolved from the provider default and its own block.
func TestChatCompletionsValidation(t *testing.T) {
	for _, tc := range []struct{ name, dialect, defaults, model, errHas string }{
		{"on the model", "openai", "", "chat_completions: false", ""},
		{"with responses_api stated", "openai", "responses_api: true", "chat_completions: false", ""},
		{"as the default", "openai", "chat_completions: false", "tools: true", ""},
		{"true is always fine", "anthropic", "responses_api: false", "chat_completions: true", ""},
		{"model overrides a conflicting default", "openai", "responses_api: false", "chat_completions: false, responses_api: true", ""},
		{"both off on the model", "openai", "", "chat_completions: false, responses_api: false", "no way to reach"},
		{"both off across layers", "openai", "responses_api: false", "chat_completions: false", "models.m.capabilities"},
		{"both off across layers, reversed", "openai", "chat_completions: false", "responses_api: false", "models.m.capabilities"},
		{"both off in the default", "openai", "chat_completions: false, responses_api: false", "tools: true", "default_capabilities"},
		{"provider without openai", "anthropic", "", "chat_completions: false", "speaks openai"},
	} {
		raw := "version: 2\nserver: { allow_anonymous: true }\nproviders:\n  p:\n    endpoint: { dialects: [" + tc.dialect + "], base_url: http://127.0.0.1:1 }\n    passthrough: [m]\n" +
			"    default_capabilities: {" + tc.defaults + "}\n    models: { m: { capabilities: {" + tc.model + "} } }\n"
		_, err := Load([]byte(raw), LoadOptions{})
		if tc.errHas == "" && err != nil || tc.errHas != "" && (err == nil || !strings.Contains(err.Error(), tc.errHas)) {
			t.Errorf("%s: got %v, want %q", tc.name, err, tc.errHas)
		}
	}
}

// A variant inherits its base's block, and chat_completions is about a provider's route,
// so it means nothing on a virtual model.
func TestChatCompletionsValidationElsewhere(t *testing.T) {
	const head = "version: 2\nserver: { allow_anonymous: true }\nproviders:\n  p:\n    endpoint: { base_url: http://127.0.0.1:1 }\n    passthrough: ['*']\n"
	for name, tc := range map[string]struct{ rest, errHas string }{
		"variant inherits responses_api: false": {"    models: { m: { capabilities: { responses_api: false } }, 'm:v': { capabilities: { chat_completions: false } } }\n", "models.m:v.capabilities"},
		"variant overrides it":                  {"    models: { m: { capabilities: { responses_api: false } }, 'm:v': { capabilities: { chat_completions: false, responses_api: true } } }\n", ""},
		"virtual model":                         {"virtual_providers: { virtual: { models: { x: { type: simple, route: { target: p/m }, capabilities: { chat_completions: false } } } } }\n", "declare it on the target"},
	} {
		_, err := Load([]byte(head+tc.rest), LoadOptions{})
		if tc.errHas == "" && err != nil || tc.errHas != "" && (err == nil || !strings.Contains(err.Error(), tc.errHas)) {
			t.Errorf("%s: got %v, want %q", name, err, tc.errHas)
		}
	}
}
