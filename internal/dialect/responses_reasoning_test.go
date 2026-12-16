package dialect

import (
	"encoding/json"
	"reflect"
	"strings"
	"testing"
)

const reasoningAnswer = `{"id":"r","status":"completed","output":[
	{"type":"reasoning","encrypted_content":"ENC1","summary":[{"type":"summary_text","text":"a"},{"type":"summary_text","text":"b"}]},
	{"type":"reasoning","encrypted_content":"ENC2","summary":[]},
	{"type":"reasoning","summary":[]},
	{"type":"function_call","call_id":"call_1","name":"f","arguments":"{\"a\": 1}"},
	{"type":"function_call","call_id":"call_2","name":"g","arguments":"{}"}]}`

// memoryCarrier carries reasoning the way the proxy does for Chat Completions clients.
func memoryCarrier() (*ReasoningCarrier, map[string][]string) {
	m := map[string][]string{}
	return &ReasoningCarrier{
		Record: func(id, fp string, r []string) { m[id+"|"+fp] = r },
		Lookup: func(id, fp string) []string { return m[id+"|"+fp] },
	}, m
}

func inputTypes(t *testing.T, req map[string]any) (types, encrypted []string) {
	t.Helper()
	for _, it := range req["input"].([]any) {
		item := it.(map[string]any)
		types = append(types, item["type"].(string))
		if item["type"] == "reasoning" {
			encrypted = append(encrypted, item["encrypted_content"].(string))
			if s, ok := item["summary"].([]any); !ok || len(s) != 0 || len(item) != 3 {
				t.Errorf("reasoning item = %v, want type, encrypted_content and an empty summary", item)
			}
		}
	}
	return types, encrypted
}

// A Messages client returns the content it got; the reasoning in it goes back upstream.
func TestReasoningCarriedInThinkingBlocks(t *testing.T) {
	c := &ReasoningCarrier{Tag: "tag1"}
	out, err := TranslateResponsesAnswer(Anthropic, []byte(reasoningAnswer), "", c)
	if err != nil {
		t.Fatal(err)
	}
	content := decodeTranslatable(t, out)["content"].([]any)
	if len(content) != 4 {
		t.Errorf("want two thinking blocks and two tool calls, none for empty reasoning: %s", out)
	}
	wantJSON(t, "thinking", content[:2], `[
		{"type":"thinking","thinking":"a\n\nb","signature":"marv.reasoning.1.tag1.ENC1"},
		{"type":"thinking","thinking":"","signature":"marv.reasoning.1.tag1.ENC2"}]`)

	raw, _ := json.Marshal(content)
	next := `{"max_tokens":50,"messages":[{"role":"user","content":"q"},{"role":"assistant","content":` + string(raw) + `},
		{"role":"user","content":[{"type":"tool_result","tool_use_id":"call_1","content":"r"},{"type":"tool_result","tool_use_id":"call_2","content":"r"}]}]}`
	types, enc := inputTypes(t, toResponses(t, Anthropic, next, &RequestOptions{ReasoningCarrier: c}))
	if want := []string{"message", "reasoning", "reasoning", "function_call", "function_call", "function_call_output", "function_call_output"}; !reflect.DeepEqual(types, want) {
		t.Errorf("input %v, want %v", types, want)
	}
	if !reflect.DeepEqual(enc, []string{"ENC1", "ENC2"}) {
		t.Errorf("reasoning %v", enc)
	}
	// Not for another provider, not without a carrier, and never to a Chat Completions upstream.
	for name, opts := range map[string]*RequestOptions{"other tag": {ReasoningCarrier: &ReasoningCarrier{Tag: "tag2"}}, "no carrier": nil} {
		if _, enc := inputTypes(t, toResponses(t, Anthropic, next, opts)); enc != nil {
			t.Errorf("%s: reasoning %v was sent", name, enc)
		}
	}
	chat, err := TranslateRequest(Anthropic, OpenAI, []byte(next), "up", nil)
	if err != nil || strings.Contains(string(chat), "ENC1") || strings.Contains(string(chat), "marv") {
		t.Errorf("chat request: %v %s", err, chat)
	}
	// A signature marv did not make, or with nothing in it, is not reasoning to send.
	for _, sig := range []string{"EqQBClaude", "marv.reasoning.1.tag1.", "marv.reasoning.1.tag1"} {
		body := `{"max_tokens":50,"messages":[{"role":"assistant","content":[{"type":"thinking","thinking":"x","signature":"` + sig + `"},{"type":"text","text":"t"}]}]}`
		if _, enc := inputTypes(t, toResponses(t, Anthropic, body, &RequestOptions{ReasoningCarrier: c})); enc != nil {
			t.Errorf("signature %q: sent %v", sig, enc)
		}
	}
	// Text alone is enough to go with.
	withText := `{"max_tokens":50,"messages":[{"role":"user","content":"q"},{"role":"assistant","content":[{"type":"thinking","thinking":"","signature":"marv.reasoning.1.tag1.E"},{"type":"text","text":"t"}]},{"role":"user","content":"q"}]}`
	if types, enc := inputTypes(t, toResponses(t, Anthropic, withText, &RequestOptions{ReasoningCarrier: c})); !reflect.DeepEqual(types, []string{"message", "reasoning", "message", "message"}) || enc[0] != "E" {
		t.Errorf("reasoning before text: input %v %v", types, enc)
	}
	// Reasoning alone, from a turn that was cut short, has nothing to go with.
	alone := `{"max_tokens":50,"messages":[{"role":"user","content":"q"},{"role":"assistant","content":[{"type":"thinking","thinking":"","signature":"marv.reasoning.1.tag1.E"}]},{"role":"user","content":"q"}]}`
	if types, _ := inputTypes(t, toResponses(t, Anthropic, alone, &RequestOptions{ReasoningCarrier: c})); !reflect.DeepEqual(types, []string{"message", "message"}) {
		t.Errorf("reasoning alone: input %v", types)
	}
}

// A Chat Completions client returns only the tool calls; the reasoning is found by them.
func TestReasoningCarriedByToolCall(t *testing.T) {
	next := func(id, args string) string {
		return `{"messages":[{"role":"user","content":"q"},{"role":"assistant","marv_reasoning":["FORGED"],"tool_calls":[{"id":"` + id + `","type":"function","function":{"name":"f","arguments":"` + args + `"}}]},{"role":"tool","tool_call_id":"` + id + `","content":"r"}]}`
	}
	events := []string{
		`{"type":"response.output_item.added","output_index":0,"item":{"type":"reasoning"}}`,
		`{"type":"response.output_item.done","output_index":0,"item":{"type":"reasoning","encrypted_content":"ENC1"}}`,
		`{"type":"response.output_item.done","output_index":1,"item":{"type":"reasoning","encrypted_content":"ENC2"}}`,
		`{"type":"response.output_item.done","output_index":1,"item":{"type":"reasoning"}}`,
		`{"type":"response.output_item.added","output_index":2,"item":{"type":"function_call","call_id":"call_1","name":"f","arguments":""}}`,
		`{"type":"response.output_item.added","output_index":3,"item":{"type":"function_call","call_id":"call_2","name":"g","arguments":""}}`,
		`{"type":"response.function_call_arguments.delta","output_index":3,"delta":"{}"}`,
		`{"type":"response.function_call_arguments.delta","output_index":2,"delta":"{\"a\":"}`,
		`{"type":"response.function_call_arguments.delta","output_index":2,"delta":" 1}"}`,
		`{"type":"response.completed","response":{}}`,
	}
	for _, stream := range []bool{false, true} {
		c, stored := memoryCarrier()
		var out string
		if stream {
			tr, err := NewResponsesStreamTranslator(OpenAI, "", false, c)
			if err != nil {
				t.Fatal(err)
			}
			if out, err = feedAll(t, tr, events...); err != nil {
				t.Fatal(err)
			}
		} else {
			b, err := TranslateResponsesAnswer(OpenAI, []byte(reasoningAnswer), "", c)
			if err != nil {
				t.Fatal(err)
			}
			out = string(b)
		}
		if strings.Contains(out, "ENC") || len(stored) != 1 {
			t.Errorf("stream=%v: stored %v, answer %s", stream, stored, out)
		}
		opts := &RequestOptions{ReasoningCarrier: c}
		// The client may reformat the arguments.
		types, enc := inputTypes(t, toResponses(t, OpenAI, next("call_1", `{\"a\":1}`), opts))
		if !reflect.DeepEqual(enc, []string{"ENC1", "ENC2"}) || types[1] != "reasoning" || types[3] != "function_call" {
			t.Errorf("stream=%v: input %v reasoning %v", stream, types, enc)
		}
		for name, body := range map[string]string{"another call": next("call_9", `{\"a\":1}`), "reused ID": next("call_1", `{\"a\":2}`)} {
			if _, enc := inputTypes(t, toResponses(t, OpenAI, body, opts)); enc != nil {
				t.Errorf("stream=%v %s: reasoning %v was sent", stream, name, enc)
			}
		}
	}

	// A text-only turn has no call to look it up by, and asking for a summary would get a
	// Chat client nothing.
	c, _ := memoryCarrier()
	got := toResponses(t, OpenAI, `{"reasoning":{"effort":"low","summary":"auto"},"messages":[{"role":"user","content":"q"},{"role":"assistant","content":"a"},{"role":"user","content":"q"}]}`, &RequestOptions{ReasoningCarrier: c})
	if types, _ := inputTypes(t, got); !reflect.DeepEqual(types, []string{"message", "message", "message"}) {
		t.Errorf("text-only turn: input %v", types)
	}
	wantJSON(t, "reasoning", got["reasoning"], `{"effort":"low"}`)

	// Nothing to file it under, or nothing to file.
	for _, body := range []string{
		`{"status":"completed","output":[{"type":"reasoning","encrypted_content":"E"},{"type":"message","content":[{"type":"output_text","text":"t"}]}]}`,
		`{"status":"completed","output":[{"type":"function_call","call_id":"c","name":"f","arguments":"{}"}]}`,
		`{"status":"completed","output":[{"type":"reasoning","encrypted_content":"E"},{"type":"function_call","name":"f","arguments":"{}"}]}`,
	} {
		c, stored := memoryCarrier()
		if _, err := TranslateResponsesAnswer(OpenAI, []byte(body), "", c); err != nil || len(stored) != 0 {
			t.Errorf("%s: stored %v, err %v", body, stored, err)
		}
	}
}

func TestReasoningSummaryRequested(t *testing.T) {
	const msgs = `"max_tokens":50,"messages":[{"role":"user","content":"q"}]}`
	no := false
	c := &ReasoningCarrier{Tag: "t"}
	for _, tc := range []struct {
		body string
		opts *RequestOptions
		want string
	}{
		{`{"thinking":{"type":"adaptive","display":"summarized"},`, &RequestOptions{ReasoningCarrier: c}, `{"effort":"medium","summary":"auto"}`},
		{`{"thinking":{"type":"adaptive","display":"omitted"},`, &RequestOptions{ReasoningCarrier: c}, `{"effort":"medium"}`},
		{`{"thinking":{"type":"adaptive"},`, &RequestOptions{ReasoningCarrier: c}, `{"effort":"medium"}`},
		{`{"thinking":{"type":"disabled","display":"summarized"},`, &RequestOptions{ReasoningCarrier: c}, ``},
		{`{"thinking":{"type":"adaptive","display":"summarized"},`, &RequestOptions{ReasoningCarrier: c, Reasoning: &no}, ``},
		{`{"thinking":{"type":"adaptive","display":"summarized"},`, nil, `{"effort":"medium"}`},
	} {
		got, ok := toResponses(t, Anthropic, tc.body+msgs, tc.opts)["reasoning"]
		if tc.want == "" {
			if ok {
				t.Errorf("%s: reasoning %v, want none", tc.body, got)
			}
			continue
		}
		wantJSON(t, tc.body, got, tc.want)
	}
	// It is a Messages feature: a Chat upstream is not sent one.
	if out, err := TranslateRequest(Anthropic, OpenAI, []byte(`{"thinking":{"type":"adaptive","display":"summarized"},`+msgs), "up", nil); err != nil || strings.Contains(string(out), "summary") {
		t.Errorf("chat request: %v %s", err, out)
	}
}

// Each reasoning item streams as one thinking block, signed once and closed before the
// next block starts.
func TestReasoningStreamedAsThinking(t *testing.T) {
	const added = `{"type":"response.output_item.added","output_index":0,"item":{"type":"reasoning"}}`
	const text = `{"type":"response.output_text.delta","output_index":1,"delta":"hi"}`
	const end = `{"type":"response.completed","response":{}}`
	for name, tc := range map[string]struct {
		events []string
		want   string // block kinds and payloads in order
	}{
		"summary": {[]string{added,
			`{"type":"response.reasoning_summary_part.added","output_index":0,"summary_index":0}`,
			`{"type":"response.reasoning_summary_text.delta","output_index":0,"summary_index":0,"delta":"one"}`,
			`{"type":"response.reasoning_summary_part.added","output_index":0,"summary_index":1}`,
			`{"type":"response.reasoning_summary_text.delta","output_index":0,"summary_index":1,"delta":"two"}`,
			`{"type":"response.output_item.done","output_index":0,"item":{"type":"reasoning","encrypted_content":"E"}}`, text, end},
			"start:thinking think:one think:\n\n think:two sign:marv.reasoning.1.t.E stop start:text text:hi stop"},
		"no summary":        {[]string{added, `{"type":"response.output_item.done","output_index":0,"item":{"type":"reasoning","encrypted_content":"E"}}`, text, end}, "start:thinking sign:marv.reasoning.1.t.E stop start:text text:hi stop"},
		"nothing to carry":  {[]string{added, `{"type":"response.output_item.done","output_index":0,"item":{"type":"reasoning"}}`, text, end}, "start:text text:hi stop"},
		"item never done":   {[]string{added, `{"type":"response.reasoning_summary_text.delta","output_index":0,"delta":"one"}`, text, end}, "start:thinking think:one sign:marv.reasoning.1.t. stop start:text text:hi stop"},
		"between two texts": {[]string{text, `{"type":"response.output_item.done","output_index":2,"item":{"type":"reasoning","encrypted_content":"E"}}`, text, end}, "start:text text:hi stop start:thinking sign:marv.reasoning.1.t.E stop start:text text:hi stop"},
		"after a tool call": {[]string{`{"type":"response.output_item.added","output_index":0,"item":{"type":"function_call","call_id":"c","name":"f","arguments":"{}"}}`,
			`{"type":"response.output_item.done","output_index":1,"item":{"type":"reasoning","encrypted_content":"E"}}`, text, end}, "start:tool_use stop start:thinking sign:marv.reasoning.1.t.E stop start:text text:hi stop"},
		"text about summary": {[]string{`{"type":"response.output_text.delta","output_index":1,"delta":"reasoning"}`, end}, "start:text text:reasoning stop"},
	} {
		tr, err := NewResponsesStreamTranslator(Anthropic, "", false, &ReasoningCarrier{Tag: "t"})
		if err != nil {
			t.Fatal(err)
		}
		out, err := feedAll(t, tr, tc.events...)
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		var got []string
		open := map[float64]bool{}
		for _, line := range strings.Split(out, "\n") {
			data, ok := strings.CutPrefix(line, "data: ")
			if !ok {
				continue
			}
			m := decodeTranslatable(t, []byte(data))
			idx, _ := m["index"].(float64)
			switch m["type"] {
			case "content_block_start":
				if len(open) > 0 {
					t.Errorf("%s: a block started inside another:\n%s", name, out)
				}
				open[idx] = true
				got = append(got, "start:"+m["content_block"].(map[string]any)["type"].(string))
			case "content_block_stop":
				delete(open, idx)
				got = append(got, "stop")
			case "content_block_delta":
				if !open[idx] {
					t.Errorf("%s: delta for a block that is not open:\n%s", name, out)
				}
				d := m["delta"].(map[string]any)
				switch d["type"] {
				case "thinking_delta":
					got = append(got, "think:"+d["thinking"].(string))
				case "signature_delta":
					got = append(got, "sign:"+d["signature"].(string))
				case "text_delta":
					got = append(got, "text:"+d["text"].(string))
				}
			}
		}
		if s := strings.Join(got, " "); s != tc.want {
			t.Errorf("%s:\n got %q\nwant %q", name, s, tc.want)
		}
	}
}

func TestStripCarriedReasoning(t *testing.T) {
	const mine = `{"type":"thinking","thinking":"","signature":"marv.reasoning.1.t.E"}`
	const claude = `{ "type":"thinking", "thinking":"x","signature":"EqQB" }`
	for _, tc := range []struct {
		name, body, want string
		n                int
	}{
		{"nothing of marv's", `{"messages": [ {"role":"assistant","content":[` + claude + `]} ] }`, "", 0},
		{"mentioned in text only", `{"messages":[{"role":"user","content":"what is marv.reasoning.1. about?"}, {"role":"user","content":[{"type":"text","text":"marv.reasoning.1."}]}]}`, "", 0},
		{"mixed with others", `{"model":"m", "messages":[{"role":"user","content":"q"},{"role":"assistant", "content":[` + mine + `, ` + claude + `,` + mine + `,{"type":"text","text":"t"}]}], "x":1.0}`,
			`{"model":"m", "messages":[{"role":"user","content":"q"},{"role":"assistant", "content":[` + claude + `,{"type":"text","text":"t"}]}], "x":1.0}`, 2},
		{"escaped", `{"messages":[{"role":"assistant","content":[{"type":"thinking","thinking":"","signature":"\u006darv\u002ereasoning.1.t.E"},{"type":"text","text":"t"}]}]}`,
			`{"messages":[{"role":"assistant","content":[{"type":"text","text":"t"}]}]}`, 1},
		{"escapes elsewhere", `{"messages":[{"role":"assistant","content":[ {"type":"thinking","thinking":"\u00e9","signature":"EqQB"} ]}]}`, "", 0},
		{"message left empty", `{"messages":[{"role":"user","content":"q"},{"role":"assistant","content":[` + mine + `]},{"role":"user","content":"r"}]}`,
			`{"messages":[{"role":"user","content":"q"},{"role":"user","content":"r"}]}`, 1},
		{"not JSON", `marv.reasoning.1.`, "", 0},
	} {
		if tc.want == "" {
			tc.want = tc.body
		}
		got, n := StripCarriedReasoning([]byte(tc.body))
		if string(got) != tc.want || n != tc.n {
			t.Errorf("%s: removed %d\n got %s\nwant %s", tc.name, n, got, tc.want)
		}
	}
}

func TestDropResponsesReasoning(t *testing.T) {
	got, had := DropResponsesReasoning([]byte(`{"store":false,"input":[{"type":"message","role":"user","content":"<q>"},{"type":"reasoning","encrypted_content":"E","summary":[]},{"type":"function_call","call_id":"c"}]}`))
	if !had {
		t.Fatal("the reasoning item was not found")
	}
	wantJSON(t, "request", any(decodeTranslatable(t, got)), `{"store":false,"input":[{"type":"message","role":"user","content":"<q>"},{"type":"function_call","call_id":"c"}]}`)
	for _, body := range []string{string(got), `{"input":"text"}`, `nope`} {
		if same, had := DropResponsesReasoning([]byte(body)); had || string(same) != body {
			t.Errorf("%s: had %v, got %s", body, had, same)
		}
	}
	if !IsRefusedResponsesReasoning([]byte(`{"error":{"code":"invalid_encrypted_content"}}`)) || IsRefusedResponsesReasoning([]byte(`{"error":{"code":"other","message":"invalid_encrypted_content"}}`)) || IsRefusedResponsesReasoning(nil) {
		t.Errorf("IsRefusedResponsesReasoning misreads the error code")
	}
}
