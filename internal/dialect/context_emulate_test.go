package dialect

import (
	"encoding/json"
	"strings"
	"testing"
)

// bigResult is a tool-result content string comfortably over the ~48-byte floor.
func bigResult(tag string) string {
	return strings.Repeat(tag+" tool output line. ", 10)
}

func TestEmulateAnthropicClearsOldKeepsNew(t *testing.T) {
	// Build: assistant(tool_use x4) + user(tool_result x4) shape, one result per turn.
	var msgs []json.RawMessage
	mk := func(v any) json.RawMessage {
		b, err := json.Marshal(v)
		if err != nil {
			t.Fatal(err)
		}
		return b
	}
	for i := range 5 {
		id := "tu" + string(rune('0'+i))
		msgs = append(msgs, mk(map[string]any{
			"role": "assistant",
			"content": []map[string]any{
				{"type": "tool_use", "id": id, "name": "search", "input": map[string]any{"q": "query"}},
			},
		}))
		content := bigResult("result")
		if i == 0 {
			content = "tiny" // under the ~48-byte floor
		}
		msgs = append(msgs, mk(map[string]any{
			"role": "user",
			"content": []map[string]any{
				{"type": "tool_result", "tool_use_id": id, "content": content},
			},
		}))
	}
	body := mk(map[string]any{"model": "m", "messages": msgs})

	opts := ContextEmulateOptions{Wire: Anthropic, KeepRecent: 3, Window: 1000, TargetPct: 35, FloorTokens: 10, EstimatedInput: 900}
	res, err := EmulateToolResultClear(body, opts)
	if err != nil {
		t.Fatalf("pass: %v", err)
	}
	if !res.Changed {
		t.Fatalf("want changed, skipped=%q", res.Skipped)
	}
	// 5 results: newest 3 kept, result 0 too small, so result 1 clears.
	if res.Cleared != 1 {
		t.Fatalf("want 1 cleared, got %d", res.Cleared)
	}
	var out struct {
		Messages []struct {
			Content []struct {
				Content json.RawMessage `json:"content"`
			} `json:"content"`
		} `json:"messages"`
	}
	if err := json.Unmarshal(res.Body, &out); err != nil {
		t.Fatal(err)
	}
	if len(out.Messages) != len(msgs) {
		t.Fatalf("message count changed: %d -> %d", len(msgs), len(out.Messages))
	}
	// Second user message (result 1) carries the marker; the newest does not.
	got := string(out.Messages[3].Content[0].Content)
	if !strings.Contains(got, ToolResultClearedMarker) {
		t.Fatalf("result 1 not cleared: %s", got)
	}
	last := string(out.Messages[9].Content[0].Content)
	if strings.Contains(last, ToolResultClearedMarker) {
		t.Fatalf("newest result cleared: %s", last)
	}
	// Idempotence and replay equality: same input, same output, byte for byte.
	res2, err := EmulateToolResultClear(body, opts)
	if err != nil {
		t.Fatal(err)
	}
	if string(res2.Body) != string(res.Body) {
		t.Fatal("replay not byte-identical")
	}
	// Running the pass over its own output clears nothing further.
	res3, err := EmulateToolResultClear(res.Body, opts)
	if err != nil {
		t.Fatal(err)
	}
	if res3.Changed {
		t.Fatalf("second pass changed the body (cleared %d)", res3.Cleared)
	}
}

func TestEmulateOpenAIRoleTool(t *testing.T) {
	mk := func(v any) json.RawMessage {
		b, err := json.Marshal(v)
		if err != nil {
			t.Fatal(err)
		}
		return b
	}
	var msgs []json.RawMessage
	for i := range 4 {
		id := "call" + string(rune('0'+i))
		msgs = append(msgs, mk(map[string]any{
			"role": "assistant",
			"tool_calls": []map[string]any{
				{"id": id, "type": "function", "function": map[string]any{"name": "search", "arguments": `{"q":"query"}`}},
			},
		}))
		msgs = append(msgs, mk(map[string]any{
			"role":         "tool",
			"tool_call_id": id,
			"content":      bigResult("result"),
		}))
	}
	body := mk(map[string]any{"model": "m", "messages": msgs})

	opts := ContextEmulateOptions{Wire: OpenAI, KeepRecent: 3, FloorTokens: 10}
	res, err := EmulateToolResultClear(body, opts)
	if err != nil {
		t.Fatalf("pass: %v", err)
	}
	if !res.Changed || res.Cleared != 1 {
		t.Fatalf("want 1 cleared, got changed=%v cleared=%d skipped=%q", res.Changed, res.Cleared, res.Skipped)
	}
	if !strings.Contains(string(res.Body), ToolResultClearedMarker) {
		t.Fatal("marker missing from output")
	}
	// ClearInputs empties the paired arguments.
	opts.ClearInputs = true
	res2, err := EmulateToolResultClear(body, opts)
	if err != nil {
		t.Fatalf("pass: %v", err)
	}
	if !strings.Contains(string(res2.Body), `"arguments":"{}"`) {
		t.Fatalf("arguments not emptied: %s", res2.Body)
	}
}

func TestEmulateSkipsBelowFloor(t *testing.T) {
	mk := func(v any) json.RawMessage {
		b, err := json.Marshal(v)
		if err != nil {
			t.Fatal(err)
		}
		return b
	}
	var msgs []json.RawMessage
	for i := range 4 {
		id := "tu" + string(rune('0'+i))
		msgs = append(msgs, mk(map[string]any{
			"role": "user",
			"content": []map[string]any{
				{"type": "tool_result", "tool_use_id": id, "content": bigResult("r")},
			},
		}))
	}
	body := mk(map[string]any{"messages": msgs})
	opts := ContextEmulateOptions{Wire: Anthropic, KeepRecent: 3, FloorTokens: 1_000_000}
	res, err := EmulateToolResultClear(body, opts)
	if err != nil {
		t.Fatal(err)
	}
	if res.Changed || res.Skipped != "below_floor" {
		t.Fatalf("want below_floor skip, got changed=%v skipped=%q", res.Changed, res.Skipped)
	}
	if string(res.Body) != string(body) {
		t.Fatal("skipped pass must return the body unchanged")
	}
}

// The keep window slides: a result kept on turn t becomes eligible on turn
// t+1 and is cleared there. This pins the honest limit of stateless
// determinism — the pass is idempotent, NOT monotonic across a conversation
// (design section 6).
func TestEmulateKeepWindowSlides(t *testing.T) {
	mk := func(v any) json.RawMessage {
		b, err := json.Marshal(v)
		if err != nil {
			t.Fatal(err)
		}
		return b
	}
	result := func(i int) json.RawMessage {
		return mk(map[string]any{
			"role": "user",
			"content": []map[string]any{
				{"type": "tool_result", "tool_use_id": "tu" + string(rune('0'+i)), "content": bigResult("r")},
			},
		})
	}
	turn1 := mk(map[string]any{"messages": []json.RawMessage{result(0), result(1), result(2), result(3)}})
	opts := ContextEmulateOptions{Wire: Anthropic, KeepRecent: 3, FloorTokens: 10}

	res1, err := EmulateToolResultClear(turn1, opts)
	if err != nil {
		t.Fatal(err)
	}
	if !res1.Changed || res1.Cleared != 1 {
		t.Fatalf("turn 1: want 1 cleared (oldest of 4, keep 3), got %+v", res1)
	}

	// Turn 2 appends a fifth result: the previously kept result 1 is now
	// outside the keep window and must be cleared alongside result 0.
	turn2 := mk(map[string]any{"messages": []json.RawMessage{result(0), result(1), result(2), result(3), result(4)}})
	res2, err := EmulateToolResultClear(turn2, opts)
	if err != nil {
		t.Fatal(err)
	}
	if !res2.Changed || res2.Cleared != 2 {
		t.Fatalf("turn 2: want 2 cleared (slide exposed one more), got %+v", res2)
	}
	if !strings.Contains(string(res2.Body), ToolResultClearedMarker) {
		t.Fatal("turn 2: marker missing")
	}
}

// The gain bound, asserted as a bound: a sweep runs only when the emulatable
// mass clears the floor, and what it frees is at least the floor. The pass
// does NOT pace itself — a stateless replay over the same transcript sweeps
// again every time (that is the documented behaviour until WI-09 lands).
func TestEmulateGainBoundNotFrequency(t *testing.T) {
	mk := func(v any) json.RawMessage {
		b, err := json.Marshal(v)
		if err != nil {
			t.Fatal(err)
		}
		return b
	}
	result := func(i int) json.RawMessage {
		return mk(map[string]any{
			"role": "user",
			"content": []map[string]any{
				{"type": "tool_result", "tool_use_id": "tu" + string(rune('0'+i)), "content": bigResult("r")},
			},
		})
	}
	body := mk(map[string]any{"messages": []json.RawMessage{result(0), result(1), result(2), result(3)}})

	// Mass below the floor: skipped, body byte-identical.
	skip, err := EmulateToolResultClear(body, ContextEmulateOptions{Wire: Anthropic, KeepRecent: 3, FloorTokens: 1_000_000})
	if err != nil {
		t.Fatal(err)
	}
	if skip.Changed || string(skip.Body) != string(body) {
		t.Fatalf("below-floor sweep must leave the body unchanged: %+v", skip)
	}

	// Mass at or above the floor: the sweep runs and frees at least the floor.
	run, err := EmulateToolResultClear(body, ContextEmulateOptions{Wire: Anthropic, KeepRecent: 3, FloorTokens: 10})
	if err != nil {
		t.Fatal(err)
	}
	if !run.Changed || run.FreedTokens < 10 {
		t.Fatalf("sweep must free at least the floor: %+v", run)
	}
	// Stateless: the same input sweeps again (no frequency claim).
	again, err := EmulateToolResultClear(body, ContextEmulateOptions{Wire: Anthropic, KeepRecent: 3, FloorTokens: 10})
	if err != nil {
		t.Fatal(err)
	}
	if !again.Changed || again.Cleared != run.Cleared {
		t.Fatalf("stateless pass must sweep the same mass again: %+v vs %+v", again, run)
	}
}

// A status:"running" call is never touched, and a block already carrying the
// marker is never cleared again.
func TestEmulateRunningAndMarkerCarriersUntouched(t *testing.T) {
	mk := func(v any) json.RawMessage {
		b, err := json.Marshal(v)
		if err != nil {
			t.Fatal(err)
		}
		return b
	}
	body := mk(map[string]any{"messages": []json.RawMessage{
		mk(map[string]any{"role": "user", "content": []map[string]any{
			{"type": "tool_result", "tool_use_id": "tu0", "status": "running", "content": bigResult("r")},
		}}),
		mk(map[string]any{"role": "user", "content": []map[string]any{
			{"type": "tool_result", "tool_use_id": "tu1", "content": ToolResultClearedMarker},
		}}),
		mk(map[string]any{"role": "user", "content": []map[string]any{
			{"type": "tool_result", "tool_use_id": "tu2", "content": bigResult("r")},
		}}),
		mk(map[string]any{"role": "user", "content": []map[string]any{
			{"type": "tool_result", "tool_use_id": "tu3", "content": bigResult("r")},
		}}),
	}})
	res, err := EmulateToolResultClear(body, ContextEmulateOptions{Wire: Anthropic, KeepRecent: 3, FloorTokens: 10})
	if err != nil {
		t.Fatal(err)
	}
	// Completed, eligible, outside the keep window: only tu0 (running) and tu1
	// (marker) are exempt, so tu2 is the one clearable result... but the newest
	// completed (tu3) is protected and tu2 sits inside the keep-3 window too,
	// so nothing clears.
	if res.Changed {
		t.Fatalf("running and marker-carrier results must never clear: %+v", res)
	}
}
