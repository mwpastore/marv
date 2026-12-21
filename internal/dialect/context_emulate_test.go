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
	// Assert WHICH block cleared: only tu0 (the oldest, outside keep-3).
	c1 := toolResultContents(t, res1.Body)
	if !strings.Contains(c1[0], ToolResultClearedMarker) {
		t.Errorf("turn 1: tu0 must clear, got %q", c1[0])
	}
	for i := 1; i < 4; i++ {
		if strings.Contains(c1[i], ToolResultClearedMarker) {
			t.Errorf("turn 1: tu%d is inside the keep window, got %q", i, c1[i])
		}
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
	// The slide cleared exactly tu0 and tu1 — tu2..tu4 stay inside keep-3.
	c2 := toolResultContents(t, res2.Body)
	if !strings.Contains(c2[0], ToolResultClearedMarker) || !strings.Contains(c2[1], ToolResultClearedMarker) {
		t.Errorf("turn 2: tu0 and tu1 must clear, got %q %q", c2[0], c2[1])
	}
	for i := 2; i < 5; i++ {
		if strings.Contains(c2[i], ToolResultClearedMarker) {
			t.Errorf("turn 2: tu%d is inside the keep window, got %q", i, c2[i])
		}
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
// marker is never cleared again. The two exempt results sit OUTSIDE the keep
// window and well over the ~48-byte floor, so a real sweep clears the other
// eligible results: deleting either the running guard or the marker guard must
// make this test fail (the exempt result would clear). The marker carrier's
// content is marker + padding (>48 bytes), so the idempotence assertion below
// exercises the marker guard rather than being masked by the size floor.
func TestEmulateRunningAndMarkerCarriersUntouched(t *testing.T) {
	mk := func(v any) json.RawMessage {
		b, err := json.Marshal(v)
		if err != nil {
			t.Fatal(err)
		}
		return b
	}
	result := func(id, content string, running bool) json.RawMessage {
		blk := map[string]any{"type": "tool_result", "tool_use_id": id, "content": content}
		if running {
			blk["status"] = "running"
		}
		return mk(map[string]any{"role": "user", "content": []map[string]any{blk}})
	}
	// tu0 running, tu1 marker carrier (both >48 bytes, oldest => outside keep),
	// tu2..tu4 eligible normal results, tu5 newest (protected by the keep window).
	markerCarrier := ToolResultClearedMarker + " extra padding to clear the size floor"
	runContent := bigResult("run")
	body := mk(map[string]any{"messages": []json.RawMessage{
		result("tu0", runContent, true),
		result("tu1", markerCarrier, false),
		result("tu2", bigResult("a"), false),
		result("tu3", bigResult("b"), false),
		result("tu4", bigResult("d"), false),
		result("tu5", bigResult("c"), false),
	}})
	opts := ContextEmulateOptions{Wire: Anthropic, KeepRecent: 1, FloorTokens: 10}
	res, err := EmulateToolResultClear(body, opts)
	if err != nil {
		t.Fatal(err)
	}
	// The sweep must actually run (tu2..tu4 clear) so the test is not vacuous.
	if !res.Changed || res.Cleared != 3 {
		t.Fatalf("want 3 cleared (tu2..tu4), got changed=%v cleared=%d skipped=%q", res.Changed, res.Cleared, res.Skipped)
	}
	contents := toolResultContents(t, res.Body)
	// The running result and the marker carrier are never touched.
	if contents[0] != runContent {
		t.Errorf("running result was modified: %s", contents[0])
	}
	if contents[1] != markerCarrier {
		t.Errorf("marker-carrier result was modified: %s", contents[1])
	}
	// The eligible results clear; the newest is protected.
	for i := 2; i <= 4; i++ {
		if !strings.Contains(contents[i], ToolResultClearedMarker) {
			t.Errorf("result %d must clear: %q", i, contents[i])
		}
	}
	if strings.Contains(contents[5], ToolResultClearedMarker) {
		t.Errorf("newest result must be protected: %s", contents[5])
	}
	// Idempotence over the >48-byte marker carrier: a second pass clears nothing.
	again, err := EmulateToolResultClear(res.Body, opts)
	if err != nil {
		t.Fatal(err)
	}
	if again.Changed {
		t.Fatalf("second pass changed the body (cleared %d): marker carrier not honoured", again.Cleared)
	}
}

// toolResultContents decodes a body and returns each tool_result block's content
// as a string, in conversation order.
func toolResultContents(t *testing.T, body []byte) []string {
	t.Helper()
	var out struct {
		Messages []struct {
			Content []struct {
				Type    string          `json:"type"`
				Content json.RawMessage `json:"content"`
			} `json:"content"`
		} `json:"messages"`
	}
	if err := json.Unmarshal(body, &out); err != nil {
		t.Fatalf("decode body: %v", err)
	}
	var contents []string
	for _, msg := range out.Messages {
		for _, blk := range msg.Content {
			if blk.Type != "tool_result" {
				continue
			}
			var s string
			if err := json.Unmarshal(blk.Content, &s); err != nil {
				contents = append(contents, string(blk.Content))
				continue
			}
			contents = append(contents, s)
		}
	}
	return contents
}

// The managed column: GatePct skips the sweep below the gate with the
// below_gate reason; FloorPct/TargetPct bound a partial clearing (below_target
// when the estimate is already under the target); and the client's
// clear_at_least wins over the route floor when it is larger (max()).
func TestEmulateManagedColumnGateFloorTarget(t *testing.T) {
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
	body := mk(map[string]any{"messages": []json.RawMessage{result(0), result(1), result(2), result(3), result(4)}})

	// Below the gate: the sweep is skipped with below_gate and the body is
	// byte-identical, even though the mass would clear the floor.
	below := ContextEmulateOptions{Wire: Anthropic, KeepRecent: 3, FloorTokens: 10, Window: 1000, GatePct: 85, EstimatedInput: 500}
	res, err := EmulateToolResultClear(body, below)
	if err != nil {
		t.Fatal(err)
	}
	if res.Changed || res.Skipped != "below_gate" || string(res.Body) != string(body) {
		t.Fatalf("below gate: want unchanged below_gate skip, got %+v", res)
	}
	// At or above the gate: the same body sweeps.
	above := ContextEmulateOptions{Wire: Anthropic, KeepRecent: 3, FloorTokens: 10, Window: 1000, GatePct: 85, EstimatedInput: 900}
	res, err = EmulateToolResultClear(body, above)
	if err != nil {
		t.Fatal(err)
	}
	if !res.Changed {
		t.Fatalf("above gate: want a sweep, got %+v", res)
	}

	// TargetPct partial clearing: with a small target the sweep frees only what
	// is needed; when the estimate is already at or under the target the pass
	// skips with below_target and leaves the body unchanged.
	partial := ContextEmulateOptions{Wire: Anthropic, KeepRecent: 1, FloorTokens: 10, Window: 1000, TargetPct: 50, EstimatedInput: 900}
	res, err = EmulateToolResultClear(body, partial)
	if err != nil {
		t.Fatal(err)
	}
	if !res.Changed {
		t.Fatalf("partial: want a sweep down to target, got %+v", res)
	}
	under := ContextEmulateOptions{Wire: Anthropic, KeepRecent: 3, FloorTokens: 10, Window: 1000, TargetPct: 50, EstimatedInput: 400}
	res, err = EmulateToolResultClear(body, under)
	if err != nil {
		t.Fatal(err)
	}
	if res.Changed || res.Skipped != "below_target" || string(res.Body) != string(body) {
		t.Fatalf("under target: want unchanged below_target skip, got %+v", res)
	}

	// clear_at_least larger than the route floor wins: the client's ask bounds
	// the sweep (max()), so a mass below clear_at_least is skipped even though
	// it clears FloorTokens.
	clientWins := ContextEmulateOptions{Wire: Anthropic, KeepRecent: 3, FloorTokens: 10, ClearAtLeast: 1_000_000}
	res, err = EmulateToolResultClear(body, clientWins)
	if err != nil {
		t.Fatal(err)
	}
	if res.Changed || res.Skipped != "below_floor" {
		t.Fatalf("clear_at_least over the floor: want below_floor skip, got %+v", res)
	}
	// And the route floor wins when it is the larger of the two.
	routeWins := ContextEmulateOptions{Wire: Anthropic, KeepRecent: 3, FloorTokens: 1_000_000, ClearAtLeast: 10}
	res, err = EmulateToolResultClear(body, routeWins)
	if err != nil {
		t.Fatal(err)
	}
	if res.Changed || res.Skipped != "below_floor" {
		t.Fatalf("route floor over clear_at_least: want below_floor skip, got %+v", res)
	}
	// The FloorPct term of the floor (FloorPct * Window / 100) is exercised on
	// its own: 50% of a 10000-token window is 5000, far above the ~200-token
	// eligible mass, so the sweep skips even though FloorTokens is zero.
	pctFloor := ContextEmulateOptions{Wire: Anthropic, KeepRecent: 3, Window: 10_000, FloorPct: 50, EstimatedInput: 9_000}
	res, err = EmulateToolResultClear(body, pctFloor)
	if err != nil {
		t.Fatal(err)
	}
	if res.Changed || res.Skipped != "below_floor" {
		t.Fatalf("FloorPct floor over mass: want below_floor skip, got %+v", res)
	}
}

// Re-marshalling must not HTML-escape the bytes of untouched RawMessage
// content: a message carrying <, > and & outside the cleared blocks keeps its
// original bytes, so the "untouched messages keep their original bytes"
// contract holds through the whole-body re-encode.
func TestEmulatePreservesRawBytesNoHTMLEscape(t *testing.T) {
	mk := func(v any) json.RawMessage {
		b, err := json.Marshal(v)
		if err != nil {
			t.Fatal(err)
		}
		return b
	}
	// Untouched message content with HTML-sensitive characters, delivered as
	// raw JSON so the bytes are exactly what the client sent.
	untouched := json.RawMessage(`{"role":"user","content":[{"type":"text","text":"a < b && c > d"}]}`)
	result := mk(map[string]any{
		"role": "user",
		"content": []map[string]any{
			{"type": "tool_result", "tool_use_id": "tu0", "content": bigResult("r")},
		},
	})
	result2 := mk(map[string]any{
		"role": "user",
		"content": []map[string]any{
			{"type": "tool_result", "tool_use_id": "tu1", "content": bigResult("s")},
		},
	})
	body := append(append([]byte(`{"model":"m","messages":[`), untouched...), []byte(",")...)
	body = append(body, result...)
	body = append(body, []byte(",")...)
	body = append(body, result2...)
	body = append(body, []byte("]}")...)

	res, err := EmulateToolResultClear(body, ContextEmulateOptions{Wire: Anthropic, KeepRecent: 1, FloorTokens: 10})
	if err != nil {
		t.Fatal(err)
	}
	if !res.Changed {
		t.Fatalf("want a sweep, got %+v", res)
	}
	if !strings.Contains(string(res.Body), "a < b && c > d") {
		t.Errorf("untouched message bytes were HTML-escaped: %s", res.Body)
	}
	if strings.Contains(string(res.Body), `\u003c`) || strings.Contains(string(res.Body), `\u0026`) {
		t.Errorf("escaped sequences leaked into the body: %s", res.Body)
	}
}
