package tokenest

import (
	"strings"
	"testing"
)

// A thinking block's signature is opaque, and a few KB long: it must not count as prompt
// text, whether or not the block shows any.
func TestThinkingSignatureIsNotEstimated(t *testing.T) {
	estimate := func(block string) int {
		t.Helper()
		ins, err := New().InspectBody([]byte(`{"model":"m","max_tokens":9,"messages":[{"role":"assistant","content":[` + block + `]}]}`))
		if err != nil {
			t.Fatal(err)
		}
		return ins.Capabilities.EstimatedInputTokens
	}
	long := strings.Repeat("abcdEFGH", 400)
	for _, text := range []string{"", "some visible thinking"} {
		short := estimate(`{"type":"thinking","thinking":"` + text + `","signature":"s"}`)
		if got := estimate(`{"type":"thinking","thinking":"` + text + `","signature":"` + long + `"}`); got != short {
			t.Errorf("thinking %q: a long signature raised the estimate from %d to %d", text, short, got)
		}
	}
	if estimate(`{"type":"thinking","thinking":"`+strings.Repeat("word ", 100)+`","signature":"s"}`) < 50 {
		t.Errorf("visible thinking is not estimated")
	}
}
