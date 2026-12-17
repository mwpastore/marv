package dialect

import (
	"reflect"
	"testing"
)

// A declared request form overrides the rule derived from the upstream model
// name, in both directions; leaving it unset keeps the name rule.
func TestDeclaredThinkingFormOverridesNameRule(t *testing.T) {
	body := `{"model":"x","reasoning_effort":"high","messages":[{"role":"user","content":"q"}]}`
	thinkingType := func(model string, opts *RequestOptions) string {
		t.Helper()
		out, err := TranslateRequest(OpenAI, Anthropic, []byte(body), model, opts)
		if err != nil {
			t.Fatalf("translate: %v", err)
		}
		th, _ := decodeTranslatable(t, out)["thinking"].(map[string]any)
		if th == nil {
			return ""
		}
		typ, _ := th["type"].(string)
		return typ
	}

	// A deployment name the name rule cannot recognise gets the manual form by default.
	if got := thinkingType("prod-deployment-7", nil); got != "enabled" {
		t.Fatalf("unrecognised name, nothing declared: thinking.type = %q, want enabled", got)
	}
	if got := thinkingType("prod-deployment-7", &RequestOptions{ThinkingForm: "adaptive"}); got != "adaptive" {
		t.Fatalf("declared adaptive: thinking.type = %q", got)
	}
	// And the other way: a name the rule reads as adaptive can be declared manual or none.
	if got := thinkingType("claude-opus-5-5", nil); got != "adaptive" {
		t.Fatalf("name rule: thinking.type = %q, want adaptive", got)
	}
	if got := thinkingType("claude-opus-5-5", &RequestOptions{ThinkingForm: "manual"}); got != "enabled" {
		t.Fatalf("declared manual: thinking.type = %q, want enabled", got)
	}
	if got := thinkingType("claude-opus-5-5", &RequestOptions{ThinkingForm: "none"}); got != "" {
		t.Fatalf("declared none: thinking must not be sent, got type %q", got)
	}
	// An unknown value is not a declaration.
	if got := thinkingType("claude-opus-5-5", &RequestOptions{ThinkingForm: "bogus"}); got != "adaptive" {
		t.Fatalf("unknown form must keep the name rule, got %q", got)
	}

	// "none" also sends no effort, and leaves the output limit alone.
	out, err := TranslateRequest(OpenAI, Anthropic, []byte(body), "claude-opus-5-5", &RequestOptions{ThinkingForm: "none"})
	if err != nil {
		t.Fatalf("translate: %v", err)
	}
	m := decodeTranslatable(t, out)
	if _, ok := m["output_config"]; ok {
		t.Fatalf("declared none must not send output_config: %s", out)
	}
	if got, _ := m["max_tokens"].(float64); int(got) != defaultAnthropicMaxTokens {
		t.Fatalf("declared none must not grow max_tokens for a thinking budget: %v", m["max_tokens"])
	}
}

func TestDeclaredSamplingParamsOverridesNameRule(t *testing.T) {
	body := `{"model":"x","temperature":0.3,"top_p":0.9,"messages":[{"role":"user","content":"q"}]}`
	sent := func(model string, opts *RequestOptions) bool {
		t.Helper()
		out, err := TranslateRequest(OpenAI, Anthropic, []byte(body), model, opts)
		if err != nil {
			t.Fatalf("translate: %v", err)
		}
		m := decodeTranslatable(t, out)
		_, temp := m["temperature"]
		_, topP := m["top_p"]
		if temp != topP {
			t.Fatalf("temperature and top_p must be kept or dropped together: %s", out)
		}
		return temp
	}
	yes, no := true, false
	if !sent("prod-deployment-7", nil) {
		t.Fatalf("unrecognised name, nothing declared: sampling parameters must pass through")
	}
	if sent("prod-deployment-7", &RequestOptions{SamplingParams: &no}) {
		t.Fatalf("declared sampling_params: false must drop temperature and top_p")
	}
	if sent("claude-opus-5-5", nil) {
		t.Fatalf("name rule must drop sampling parameters for claude-opus-5-5")
	}
	if !sent("claude-opus-5-5", &RequestOptions{SamplingParams: &yes}) {
		t.Fatalf("declared sampling_params: true must keep temperature and top_p")
	}
}

// Toward an OpenAI upstream there is no model-name rule, but a declared
// sampling_params: false is honoured there too.
func TestDeclaredSamplingParamsTowardOpenAI(t *testing.T) {
	body := `{"model":"x","max_tokens":10,"temperature":0.3,"top_p":0.9,"messages":[{"role":"user","content":"q"}]}`
	sent := func(opts *RequestOptions) bool {
		t.Helper()
		out, err := TranslateRequest(Anthropic, OpenAI, []byte(body), "gpt-5.4-mini", opts)
		if err != nil {
			t.Fatalf("translate: %v", err)
		}
		m := decodeTranslatable(t, out)
		_, temp := m["temperature"]
		_, topP := m["top_p"]
		if temp != topP {
			t.Fatalf("temperature and top_p must be kept or dropped together: %s", out)
		}
		return temp
	}
	yes, no := true, false
	if !sent(nil) || !sent(&RequestOptions{SamplingParams: &yes}) {
		t.Fatalf("undeclared or true: sampling parameters must pass through to an OpenAI upstream")
	}
	if sent(&RequestOptions{SamplingParams: &no}) {
		t.Fatalf("declared sampling_params: false must drop temperature and top_p toward OpenAI too")
	}
}

func TestDeclaredOutputLimitFieldOverridesNameRule(t *testing.T) {
	body := `{"model":"x","max_tokens":123,"messages":[{"role":"user","content":"q"}]}`
	field := func(model string, opts *RequestOptions) string {
		t.Helper()
		out, err := TranslateRequest(Anthropic, OpenAI, []byte(body), model, opts)
		if err != nil {
			t.Fatalf("translate: %v", err)
		}
		m := decodeTranslatable(t, out)
		_, mt := m["max_tokens"]
		_, mct := m["max_completion_tokens"]
		switch {
		case mt && !mct:
			return "max_tokens"
		case mct && !mt:
			return "max_completion_tokens"
		}
		t.Fatalf("exactly one output-limit field must be sent: %s", out)
		return ""
	}
	if got := field("my-azure-deployment", nil); got != "max_tokens" {
		t.Fatalf("unrecognised name, nothing declared: %s", got)
	}
	if got := field("my-azure-deployment", &RequestOptions{OutputLimitField: "max_completion_tokens"}); got != "max_completion_tokens" {
		t.Fatalf("declared max_completion_tokens: %s", got)
	}
	if got := field("gpt-5.4-mini", nil); got != "max_completion_tokens" {
		t.Fatalf("name rule: %s", got)
	}
	if got := field("gpt-5.4-mini", &RequestOptions{OutputLimitField: "max_tokens"}); got != "max_tokens" {
		t.Fatalf("declared max_tokens: %s", got)
	}
}

// A declared reasoning: false upstream accepts no reasoning at all: effort and
// thinking are dropped silently toward it, without a level adjustment; nil or
// true keeps today's mapping.
func TestDeclaredReasoningFalseDropsReasoningEffort(t *testing.T) {
	yes, no := true, false
	effortBody := `{"model":"x","max_tokens":64,"output_config":{"effort":"high"},"messages":[{"role":"user","content":"q"}]}`
	thinkingBody := `{"model":"x","max_tokens":64,"thinking":{"type":"enabled","budget_tokens":5000},"messages":[{"role":"user","content":"q"}]}`
	effort := func(body string, opts *RequestOptions) (string, bool) {
		t.Helper()
		out, err := TranslateRequest(Anthropic, OpenAI, []byte(body), "gpt-5.4-mini", opts)
		if err != nil {
			t.Fatalf("translate: %v", err)
		}
		m := decodeTranslatable(t, out)
		got, ok := m["reasoning_effort"].(string)
		return got, ok
	}
	for name, body := range map[string]string{"output_config effort": effortBody, "thinking enabled": thinkingBody} {
		if got, ok := effort(body, &RequestOptions{Reasoning: &no}); ok {
			t.Fatalf("declared reasoning: false (%s) must not send reasoning_effort, got %q", name, got)
		}
	}
	// A dropped field must not be observable as a level adjustment. The default
	// {low, medium, high} set maps xhigh to high, so this input WOULD fire
	// OnThinkingAdjustment without the guard: the false arm discriminates.
	xhighBody := `{"model":"x","max_tokens":64,"output_config":{"effort":"xhigh"},"messages":[{"role":"user","content":"q"}]}`
	adjusted := ""
	if got, ok := effort(xhighBody, &RequestOptions{Reasoning: &no, OnThinkingAdjustment: func(requested, effective string) { adjusted = requested + "->" + effective }}); ok {
		t.Fatalf("declared reasoning: false, effort xhigh: must not send reasoning_effort, got %q", got)
	}
	if adjusted != "" {
		t.Fatalf("dropped reasoning_effort must not trigger OnThinkingAdjustment, got %q", adjusted)
	}
	// nil (unknown) and true keep today's mapping.
	for _, opts := range []*RequestOptions{nil, {Reasoning: &yes}} {
		if got, ok := effort(effortBody, opts); !ok || got != "high" {
			t.Fatalf("reasoning nil/true, effort high: reasoning_effort = %q (present %v), want high", got, ok)
		}
		if got, ok := effort(thinkingBody, opts); !ok || got != "medium" {
			t.Fatalf("reasoning nil/true, budget 5000: reasoning_effort = %q (present %v), want medium", got, ok)
		}
	}
	// And the same xhigh input in the nil/true arms DOES map (and fire the hook),
	// so the false arm above proves the guard, not an inert input.
	for _, declared := range []*bool{nil, &yes} {
		fired := ""
		hook := &RequestOptions{Reasoning: declared, OnThinkingAdjustment: func(requested, effective string) { fired = requested + "->" + effective }}
		if got, ok := effort(xhighBody, hook); !ok || got != "high" {
			t.Fatalf("reasoning nil/true, effort xhigh: reasoning_effort = %q (present %v), want high", got, ok)
		}
		if fired != "xhigh->high" {
			t.Fatalf("reasoning nil/true, effort xhigh must fire OnThinkingAdjustment xhigh->high, got %q", fired)
		}
	}
}

// The same declaration toward an Anthropic upstream: neither thinking nor an effort is
// sent, in either thinking form, and what thinking would have displaced (temperature, the
// max_tokens default) is left as if no reasoning had been asked for.
func TestDeclaredReasoningFalseDropsThinking(t *testing.T) {
	yes, no := true, false
	for _, model := range []string{"claude-sonnet-4-6", "claude-sonnet-4-5"} {
		for _, reasoning := range []string{`"reasoning_effort":"xhigh"`, `"reasoning":{"effort":"high"}`, `"reasoning":{"max_tokens":5000}`} {
			const rest = `"model":"x","temperature":0.5,"messages":[{"role":"user","content":"q"}]}`
			translate := func(body string, opts *RequestOptions) map[string]any {
				t.Helper()
				out, err := TranslateRequest(OpenAI, Anthropic, []byte(body), model, opts)
				if err != nil {
					t.Fatalf("translate: %v", err)
				}
				return decodeTranslatable(t, out)
			}
			body := `{` + reasoning + `,` + rest
			adjusted := ""
			got := translate(body, &RequestOptions{Reasoning: &no, OnThinkingAdjustment: func(requested, effective string) { adjusted = requested + "->" + effective }})
			if want := translate(`{`+rest, nil); !reflect.DeepEqual(got, want) {
				t.Errorf("%s %s: reasoning: false sent\n%v\nwant the request without reasoning\n%v", model, reasoning, got, want)
			}
			if adjusted != "" {
				t.Errorf("%s %s: a dropped effort was recorded as an adjustment: %s", model, reasoning, adjusted)
			}
			for _, opts := range []*RequestOptions{nil, {Reasoning: &yes}} {
				if translate(body, opts)["thinking"] == nil {
					t.Errorf("%s %s: reasoning nil/true must still send thinking", model, reasoning)
				}
			}
		}
	}
}
