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
