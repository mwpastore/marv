package probe

import (
	"context"
	"testing"

	"github.com/mwpastore/marv/internal/config"
)

// TestProbeOutputLimitRuleFollowsKnownAsHint checks the probe's name-rule
// baseline for output_limit_field follows the entry's known_as hint, matching
// the rule marv will actually send, not the deployment's upstream ID. Against a
// server honouring only max_completion_tokens, the hinted entry (whose hint is
// a GPT-5-family table model) sees the name rule already assume
// max_completion_tokens and suggests nothing; the unhinted entry keeps the old
// behavior and suggests declaring the field.
func TestProbeOutputLimitRuleFollowsKnownAsHint(t *testing.T) {
	hinted := &fakeServer{ctx: 32768, outputCap: 8192, promptTokens: 10, completionOnly: true}
	p, cat := setup(t, hinted, `
    aliases:
      - match: "qwen-local"
        as: "az-deployment-7f3a"
    models:
      az-deployment-7f3a:
        known_as: gpt-5.6-terra
`)
	e, ok := cat.Get("vllm[box]/az-deployment-7f3a")
	if !ok {
		t.Fatal("entry vllm[box]/az-deployment-7f3a missing")
	}
	if e.KnownAs != "gpt-5.6-terra" {
		t.Fatalf("KnownAs = %q, want gpt-5.6-terra", e.KnownAs)
	}
	r := p.Probe(context.Background(), e)
	if r.Error != "" {
		t.Fatalf("probe error: %s", r.Error)
	}
	if c := checkOf(r, "output_limit_field"); c.Observed != "only max_completion_tokens honoured, as the name rule assumes" {
		t.Errorf("output_limit_field check = %+v; want the hint-driven name rule to assume max_completion_tokens", c)
	}
	if got := suggested(r).OutputLimitField; got != "" {
		t.Errorf("suggested output_limit_field = %q, want \"\" (the hint's name rule already agrees)", got)
	}

	unhinted := &fakeServer{ctx: 32768, outputCap: 8192, promptTokens: 10, completionOnly: true}
	p2, _ := setup(t, unhinted, "")
	e2 := target(t, p2)
	if e2.KnownAs != "" {
		t.Fatalf("control entry unexpectedly carries a hint: %q", e2.KnownAs)
	}
	r2 := p2.Probe(context.Background(), e2)
	if r2.Error != "" {
		t.Fatalf("probe error: %s", r2.Error)
	}
	if got := suggested(r2).OutputLimitField; got != config.OutputLimitMaxCompletionTokens {
		t.Errorf("unhinted suggested output_limit_field = %q, want %q", got, config.OutputLimitMaxCompletionTokens)
	}
}
