package dialect

import (
	"encoding/json"
	"strings"
	"testing"
)

// TestKnownAsHintDrivesNameRules checks that a hint-bearing RequestOptions
// runs the three name-based rules against the hinted model while the outgoing
// body still carries the real deployment ID.
func TestKnownAsHintDrivesNameRules(t *testing.T) {
	opts := &RequestOptions{KnownAs: "claude-opus-5-5"}

	// Anthropic direction: adaptive thinking + dropped sampling params, which
	// the deployment name alone would not match.
	out, err := TranslateRequest(OpenAI, Anthropic, []byte(`{
		"model": "az-deployment-7f3a",
		"temperature": 0.2,
		"top_p": 0.9,
		"reasoning_effort": "high",
		"max_tokens": 1024,
		"messages": [{"role": "user", "content": "hi"}]
	}`), "az-deployment-7f3a", opts)
	if err != nil {
		t.Fatalf("TranslateRequest: %v", err)
	}
	var got struct {
		Model       string             `json:"model"`
		Temperature *float64           `json:"temperature"`
		TopP        *float64           `json:"top_p"`
		Thinking    *anthropicThinking `json:"thinking"`
	}
	if err := json.Unmarshal(out, &got); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if got.Model != "az-deployment-7f3a" {
		t.Fatalf("outgoing model must stay the real deployment ID, got %q", got.Model)
	}
	if got.Thinking == nil || got.Thinking.Type != "adaptive" {
		t.Fatalf("expected adaptive thinking from the hint, got %+v", got.Thinking)
	}
	if got.Temperature != nil || got.TopP != nil {
		t.Fatalf("expected temperature and top_p dropped for the hinted model, got temp=%v top_p=%v", got.Temperature, got.TopP)
	}

	// OpenAI direction: max_completion_tokens for the hinted gpt-5 identity.
	out2, err := TranslateRequest(Anthropic, OpenAI, []byte(`{
		"model": "private-finetune-x",
		"max_tokens": 512,
		"messages": [{"role": "user", "content": "hi"}]
	}`), "private-finetune-x", &RequestOptions{KnownAs: "gpt-5.6-terra"})
	if err != nil {
		t.Fatalf("TranslateRequest: %v", err)
	}
	var raw map[string]any
	if err := json.Unmarshal(out2, &raw); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if raw["model"] != "private-finetune-x" {
		t.Fatalf("outgoing model must stay the real deployment ID, got %v", raw["model"])
	}
	if raw["max_completion_tokens"] == nil {
		t.Fatalf("expected max_completion_tokens for the hinted gpt-5 identity, got %v", out2)
	}
	if strings.Contains(string(out2), `"max_tokens"`) {
		t.Fatalf("max_tokens must not be sent alongside max_completion_tokens: %v", out2)
	}
}

// TestKnownAsDeclaredWins checks the declared-wins short-circuits in BOTH
// mechanisms: a declared request form outranks the hint, and the hint is
// irrelevant when the field is declared.
func TestKnownAsDeclaredWins(t *testing.T) {
	// Declared thinking_form manual beats the adaptive-hinted identity.
	out, err := TranslateRequest(OpenAI, Anthropic, []byte(`{
		"model": "az-deployment-7f3a",
		"reasoning_effort": "high",
		"max_tokens": 4096,
		"messages": [{"role": "user", "content": "hi"}]
	}`), "az-deployment-7f3a", &RequestOptions{
		KnownAs:      "claude-opus-5-5",
		ThinkingForm: thinkingFormManual,
	})
	if err != nil {
		t.Fatalf("TranslateRequest: %v", err)
	}
	var got struct {
		Thinking *anthropicThinking `json:"thinking"`
	}
	if err := json.Unmarshal(out, &got); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if got.Thinking == nil || got.Thinking.Type != "enabled" {
		t.Fatalf("declared thinking_form must win over the hint, got %+v", got.Thinking)
	}

	// Declared sampling_params true keeps temperature despite the drop-rule hint.
	out2, err := TranslateRequest(OpenAI, Anthropic, []byte(`{
		"model": "az-deployment-7f3a",
		"temperature": 0.2,
		"max_tokens": 1024,
		"messages": [{"role": "user", "content": "hi"}]
	}`), "az-deployment-7f3a", &RequestOptions{
		KnownAs:        "claude-opus-5-5",
		SamplingParams: boolPtr(true),
	})
	if err != nil {
		t.Fatalf("TranslateRequest: %v", err)
	}
	var got2 struct {
		Temperature *float64 `json:"temperature"`
	}
	if err := json.Unmarshal(out2, &got2); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if got2.Temperature == nil {
		t.Fatalf("declared sampling_params must win over the hint, got %v", out2)
	}

	// Declared output_limit_field max_tokens beats the gpt-5-hinted identity.
	out3, err := TranslateRequest(Anthropic, OpenAI, []byte(`{
		"model": "private-finetune-x",
		"max_tokens": 512,
		"messages": [{"role": "user", "content": "hi"}]
	}`), "private-finetune-x", &RequestOptions{
		KnownAs:          "gpt-5.6-terra",
		OutputLimitField: outputLimitMaxTokens,
	})
	if err != nil {
		t.Fatalf("TranslateRequest: %v", err)
	}
	if strings.Contains(string(out3), "max_completion_tokens") {
		t.Fatalf("declared output_limit_field must win over the hint: %v", out3)
	}
}

// TestKnownAsUnsetKeepsNameRule checks the opt-in default: with no hint the
// rules see the model as given, byte-identical to prior behaviour.
func TestKnownAsUnsetKeepsNameRule(t *testing.T) {
	if (&RequestOptions{}).identityFor("az-deployment-7f3a") != "az-deployment-7f3a" {
		t.Fatal("empty hint must leave the model name untouched")
	}
	if (&RequestOptions{KnownAs: "claude-opus-5-5"}).identityFor("az-deployment-7f3a") != "claude-opus-5-5" {
		t.Fatal("hint must replace the model name for the rules")
	}
	out, err := TranslateRequest(OpenAI, Anthropic, []byte(`{
		"model": "az-deployment-7f3a",
		"max_tokens": 1024,
		"messages": [{"role": "user", "content": "hi"}]
	}`), "az-deployment-7f3a", &RequestOptions{})
	if err != nil {
		t.Fatalf("TranslateRequest: %v", err)
	}
	var got struct {
		Thinking *anthropicThinking `json:"thinking"`
	}
	if err := json.Unmarshal(out, &got); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if got.Thinking != nil && got.Thinking.Type == "adaptive" {
		t.Fatalf("unset hint must keep the manual name rule, got %+v", got.Thinking)
	}
}

func boolPtr(b bool) *bool { return &b }
