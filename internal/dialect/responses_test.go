package dialect

import (
	"encoding/json"
	"errors"
	"reflect"
	"strings"
	"testing"
)

// toResponses translates body from a client dialect and decodes the result.
func toResponses(t *testing.T, from, body string, opts *RequestOptions) map[string]any {
	t.Helper()
	out, err := TranslateRequest(from, Responses, []byte(body), "up", opts)
	if err != nil {
		t.Fatalf("translate %s: %v", body, err)
	}
	return decodeTranslatable(t, out)
}

func wantJSON(t *testing.T, what string, got any, want string) {
	t.Helper()
	var w any
	if err := json.Unmarshal([]byte(want), &w); err != nil {
		t.Fatalf("bad want %s: %v", want, err)
	}
	if !reflect.DeepEqual(got, w) {
		b, _ := json.Marshal(got)
		t.Errorf("%s:\n got %s\nwant %s", what, b, want)
	}
}

func TestOpenAIToResponsesRequest(t *testing.T) {
	longID := strings.Repeat("c", 65)
	got := toResponses(t, OpenAI, `{"model":"x","stream":true,"stream_options":{"include_usage":true},"store":true,
		"max_completion_tokens":5,"temperature":1,"top_p":1,"reasoning_effort":"High","verbosity":"low",
		"parallel_tool_calls":false,"prompt_cache_key":"k","service_tier":"flex","metadata":{"a":"b"},"user":"u",
		"tools":[{"type":"function","function":{"name":"f","description":"d","parameters":{"type":"object"}}},{"type":"function","function":{"name":"g","strict":true}}],
		"tool_choice":{"type":"function","function":{"name":"f"}},
		"response_format":{"type":"json_schema","json_schema":{"name":"s","schema":{"type":"object"}}},
		"messages":[
			{"role":"developer","content":"sys"},
			{"role":"user","content":[{"type":"text","text":""},{"type":"text","text":"look"},{"type":"image_url","image_url":{"url":"http://i","detail":"low"}},{"type":"file","file":{"filename":"a.pdf","file_data":"data:x"}}]},
			{"role":"assistant","content":"calling","reasoning_content":"secret","tool_calls":[{"id":"call_1","type":"function","function":{"name":"f","arguments":""}},{"id":"`+longID+`","type":"function","function":{"name":"g","arguments":"{\"a\":1}"}}]},
			{"role":"tool","tool_call_id":"call_1","content":""},
			{"role":"tool","tool_call_id":"`+longID+`","content":[{"type":"text","text":"r"}]},
			{"role":"assistant","content":[{"type":"text","text":"ok"}]},
			{"role":"assistant","content":null,"refusal":"no"},
			{"role":"user","content":""}
		]}`, nil)

	input := got["input"].([]any)
	short := input[4].(map[string]any)["call_id"].(string)
	if len(short) > 64 || short == longID[:64] {
		t.Fatalf("an over-long call_id was not shortened: %q", short)
	}
	delete(got, "input")
	wantJSON(t, "request", got, `{"model":"up","store":false,"stream":true,"stream_options":{"include_obfuscation":false},
		"max_output_tokens":16,"reasoning":{"effort":"high"},"parallel_tool_calls":false,
		"prompt_cache_key":"k","service_tier":"flex","metadata":{"a":"b"},"user":"u",
		"text":{"verbosity":"low","format":{"type":"json_schema","name":"s","schema":{"type":"object"},"strict":false}},
		"tools":[{"type":"function","name":"f","description":"d","parameters":{"type":"object"},"strict":false},{"type":"function","name":"g","parameters":{"type":"object","properties":{}},"strict":true}],
		"tool_choice":{"type":"function","name":"f"}}`)
	wantJSON(t, "input", input, `[
		{"type":"message","role":"developer","content":"sys"},
		{"type":"message","role":"user","content":[{"type":"input_text","text":"look"},{"type":"input_image","image_url":"http://i","detail":"low"},{"type":"input_file","filename":"a.pdf","file_data":"data:x"}]},
		{"type":"message","role":"assistant","content":"calling"},
		{"type":"function_call","call_id":"call_1","name":"f","arguments":"{}"},
		{"type":"function_call","call_id":"`+short+`","name":"g","arguments":"{\"a\":1}"},
		{"type":"function_call_output","call_id":"call_1","output":""},
		{"type":"function_call_output","call_id":"`+short+`","output":[{"type":"input_text","text":"r"}]},
		{"type":"message","role":"assistant","content":[{"type":"output_text","text":"ok"}]},
		{"type":"message","role":"assistant","content":[{"type":"refusal","refusal":"no"}]}]`)
}

// Fields with a model-dependent or conditional mapping.
func TestOpenAIToResponsesRequestVariants(t *testing.T) {
	const msgs = `"messages":[{"role":"user","content":"q"}]}`
	yes, no := true, false
	for _, tc := range []struct {
		name, body string
		opts       *RequestOptions
		field      string
		want       string // "" means absent
	}{
		{"no limit", `{`, nil, "max_output_tokens", ""},
		{"max_tokens", `{"max_tokens":500,`, nil, "max_output_tokens", `500`},
		{"non-default temperature", `{"temperature":0.2,`, nil, "temperature", `0.2`},
		{"non-default top_p", `{"top_p":0.5,`, &RequestOptions{SamplingParams: &yes}, "top_p", `0.5`},
		{"sampling_params: false", `{"temperature":0.2,`, &RequestOptions{SamplingParams: &no}, "temperature", ""},
		{"effort passes through undeclared", `{"reasoning_effort":"xhigh",`, nil, "reasoning", `{"effort":"xhigh"}`},
		{"effort object", `{"reasoning":{"effort":"low"},`, nil, "reasoning", `{"effort":"low"}`},
		{"effort mapped to declared levels", `{"reasoning_effort":"xhigh",`, &RequestOptions{ThinkingLevels: []string{"low", "high"}}, "reasoning", `{"effort":"high"}`},
		{"reasoning: false", `{"reasoning_effort":"high",`, &RequestOptions{Reasoning: &no}, "reasoning", ""},
		{"tool_choice string", `{"tool_choice":"required",`, nil, "tool_choice", `"required"`},
		{"allowed_tools", `{"tool_choice":{"type":"allowed_tools","allowed_tools":{"mode":"auto","tools":[{"type":"function","function":{"name":"f"}}]}},`, nil, "tool_choice", `{"type":"allowed_tools","mode":"auto","tools":[{"type":"function","name":"f"}]}`},
		{"json_object", `{"response_format":{"type":"json_object"},`, nil, "text", `{"format":{"type":"json_object"}}`},
		{"text format", `{"response_format":{"type":"text"},`, nil, "text", ""},
		{"not streaming", `{`, nil, "stream_options", ""},
		{"long user", `{"user":"` + strings.Repeat("u", 65) + `",`, nil, "user", `"` + strings.Trim(string(responsesUser(json.RawMessage(`"`+strings.Repeat("u", 65)+`"`))), `"`) + `"`},
		{"user at the limit", `{"user":"` + strings.Repeat("u", 64) + `",`, nil, "user", `"` + strings.Repeat("u", 64) + `"`},
		{"safety_identifier", `{"safety_identifier":"s",`, nil, "safety_identifier", `"s"`},
		{"prompt_cache_retention", `{"prompt_cache_retention":"24h",`, nil, "prompt_cache_retention", `"24h"`},
		{"reasoning_effort wins over reasoning.effort", `{"reasoning_effort":"low","reasoning":{"effort":"high"},`, nil, "reasoning", `{"effort":"low"}`},
		{"tool without a type", `{"tools":[{"function":{"name":"f","strict":false}}],`, nil, "tools", `[{"type":"function","name":"f","parameters":{"type":"object","properties":{}},"strict":false}]`},
		{"strict schema with description", `{"response_format":{"type":"json_schema","json_schema":{"name":"s","description":"d","strict":true,"schema":{"type":"object"}}},`, nil, "text",
			`{"format":{"type":"json_schema","name":"s","description":"d","strict":true,"schema":{"type":"object"}}}`},
		{"store is never the client's", `{"store":true,`, nil, "store", `false`},
	} {
		got, present := toResponses(t, OpenAI, tc.body+msgs, tc.opts)[tc.field]
		if tc.want == "" {
			if present {
				t.Errorf("%s: %s = %v, want absent", tc.name, tc.field, got)
			}
			continue
		}
		wantJSON(t, tc.name, got, tc.want)
	}
	if u := responsesUser(json.RawMessage(`"` + strings.Repeat("u", 65) + `"`)); len(u) != 66 {
		t.Errorf("hashed user is %d characters, want 64 plus quotes", len(u))
	}
}

// What would change the answer the client gets is refused, not dropped; tuning hints are
// dropped and reported.
func TestOpenAIToResponsesRequestUnsupported(t *testing.T) {
	const msgs = `"messages":[{"role":"user","content":"q"}]}`
	for name, body := range map[string]string{
		"n greater than 1":   `{"n":2,` + msgs,
		"stop sequences":     `{"stop":"x",` + msgs,
		"audio output":       `{"audio":{"voice":"a"},` + msgs,
		`"audio" output`:     `{"modalities":["text","audio"],` + msgs,
		"logprobs":           `{"logprobs":true,` + msgs,
		"web_search_options": `{"web_search_options":{},` + msgs,
		"legacy functions":   `{"functions":[{"name":"f"}],` + msgs,
		`"custom"`:           `{"tools":[{"type":"custom","custom":{"name":"c"}}],` + msgs,
		"input_audio":        `{"messages":[{"role":"user","content":[{"type":"input_audio"}]}]}`,
		`role "function"`:    `{"messages":[{"role":"function","name":"f","content":"x"}]}`,
		"no non-empty":       `{"messages":[{"role":"user","content":""}]}`,
		"logprobs is":        `{"top_logprobs":2,` + msgs,
		"function_call":      `{"function_call":"auto",` + msgs,
		"tool_calls":         `{"messages":[{"role":"assistant","function_call":{"name":"f","arguments":"{}"}}]}`,
		`call type "custom"`: `{"messages":[{"role":"assistant","tool_calls":[{"id":"c","type":"custom"}]}]}`,
		"allows a tool":      `{"tool_choice":{"type":"allowed_tools","allowed_tools":{"mode":"auto","tools":[{"type":"custom"}]}},` + msgs,
		`tool_choice type`:   `{"tool_choice":{"type":"custom"},` + msgs,
		`type "image_url"`:   `{"messages":[{"role":"assistant","content":[{"type":"image_url","image_url":{"url":"u"}}]}]}`,
		`type "file"`:        `{"messages":[{"role":"assistant","content":[{"type":"file","file":{"file_id":"f"}}]}]}`,
		`type "refusal"`:     `{"messages":[{"role":"user","content":[{"type":"refusal","refusal":"r"}]}]}`,
		"empty parts":        `{"messages":[{"role":"user","content":[{"type":"text","text":""}]}]}`,
		"json_thing":         `{"response_format":{"type":"json_thing"},` + msgs,
	} {
		_, err := TranslateRequest(OpenAI, Responses, []byte(body), "up", nil)
		if name == "empty parts" {
			name = "no non-empty"
		}
		if !errors.Is(err, ErrUntranslatable) || !strings.Contains(err.Error(), name) {
			t.Errorf("%s: got %v, want an untranslatable error naming it", body, err)
		}
	}

	var dropped []string
	opts := &RequestOptions{OnDroppedParams: func(n []string) { dropped = n }}
	got := toResponses(t, OpenAI, `{"n":1,"stop":[],"logprobs":false,"modalities":["text"],"seed":1,"presence_penalty":0.5,"frequency_penalty":1,"logit_bias":{"1":2},"prediction":{"type":"content"},`+msgs, opts)
	if want := []string{"seed", "presence_penalty", "frequency_penalty", "logit_bias", "prediction"}; !reflect.DeepEqual(dropped, want) {
		t.Errorf("dropped %v, want %v", dropped, want)
	}
	if len(got) != 3 { // model, input, store
		t.Errorf("unexpected fields in %v", got)
	}
	called := false
	opts.OnDroppedParams = func([]string) { called = true }
	toResponses(t, OpenAI, `{"presence_penalty":0,"frequency_penalty":0,"logit_bias":{},"seed":null,`+msgs, opts)
	if called {
		t.Errorf("defaults were reported as dropped")
	}

	// Messages clients meet the same refusals, and a long user_id is shortened for them.
	if _, err := TranslateRequest(Anthropic, Responses, []byte(`{"max_tokens":9,"stop_sequences":["x"],`+msgs), "up", nil); !errors.Is(err, ErrUntranslatable) {
		t.Errorf("stop_sequences: got %v", err)
	}
	if u, _ := toResponses(t, Anthropic, `{"max_tokens":9,"metadata":{"user_id":"`+strings.Repeat("u", 191)+`"},`+msgs, nil)["user"].(string); len(u) != 64 {
		t.Errorf("user from a long user_id = %q", u)
	}
}

func TestAnthropicToResponsesRequest(t *testing.T) {
	got := toResponses(t, Anthropic, `{"model":"x","max_tokens":100,"system":"sys","thinking":{"type":"adaptive"},"output_config":{"effort":"high"},
		"tools":[{"name":"f","input_schema":{"type":"object"}}],"tool_choice":{"type":"any"},
		"messages":[{"role":"user","content":"q"},
			{"role":"assistant","content":[{"type":"thinking","thinking":"t","signature":"s"},{"type":"tool_use","id":"toolu_1","name":"f","input":{"a":1}}]},
			{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_1","content":"r"}]}]}`, nil)
	wantJSON(t, "request", got, `{"model":"up","store":false,"max_output_tokens":100,"reasoning":{"effort":"high"},
		"tools":[{"type":"function","name":"f","parameters":{"type":"object"},"strict":false}],"tool_choice":"required",
		"input":[{"type":"message","role":"system","content":"sys"},{"type":"message","role":"user","content":"q"},
			{"type":"function_call","call_id":"toolu_1","name":"f","arguments":"{\"a\":1}"},
			{"type":"function_call_output","call_id":"toolu_1","output":"r"}]}`)
}

const responsesBody = `{"id":"resp_1","created_at":12,"model":"up","status":"completed","output":[
	{"type":"reasoning","encrypted_content":"e","summary":[]},
	{"type":"message","content":[{"type":"output_text","text":"one"},{"type":"output_text","text":" two"}]},
	{"type":"message","content":[{"type":"output_text","text":"three"}]},
	{"type":"function_call","call_id":"call_1","name":"f","arguments":"{\"a\":1}"},
	{"type":"function_call","call_id":"call_2","name":"g","arguments":"{}"}],
	"usage":{"input_tokens":10,"output_tokens":5,"input_tokens_details":{"cached_tokens":4},"output_tokens_details":{"reasoning_tokens":3}}}`

func TestResponsesToClientResponse(t *testing.T) {
	translate := func(client, body, model string) (map[string]any, error) {
		out, err := TranslateResponse(Responses, client, []byte(body), model)
		if err != nil {
			return nil, err
		}
		return decodeTranslatable(t, out), nil
	}
	got, err := translate(OpenAI, responsesBody, "asked")
	if err != nil {
		t.Fatal(err)
	}
	wantJSON(t, "chat", got, `{"id":"resp_1","object":"chat.completion","created":12,"model":"asked","choices":[{"index":0,"finish_reason":"tool_calls",
		"message":{"role":"assistant","content":"one two\n\nthree","tool_calls":[
			{"id":"call_1","type":"function","function":{"name":"f","arguments":"{\"a\":1}"}},{"id":"call_2","type":"function","function":{"name":"g","arguments":"{}"}}]}}],
		"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15,"prompt_tokens_details":{"cached_tokens":4},"completion_tokens_details":{"reasoning_tokens":3}}}`)

	got, err = translate(Anthropic, responsesBody, "")
	if err != nil {
		t.Fatal(err)
	}
	wantJSON(t, "messages", got, `{"id":"resp_1","type":"message","role":"assistant","model":"up","stop_reason":"tool_use","stop_sequence":null,
		"content":[{"type":"text","text":"one two\n\nthree"},{"type":"tool_use","id":"call_1","name":"f","input":{"a":1}},{"type":"tool_use","id":"call_2","name":"g","input":{}}],
		"usage":{"input_tokens":6,"output_tokens":5,"cache_read_input_tokens":4}}`)

	// How the response ended.
	for status, want := range map[string]string{
		`"status":"completed"`: "stop",
		`"status":"incomplete","incomplete_details":{"reason":"max_output_tokens"}`: "length",
		`"status":"incomplete","incomplete_details":{"reason":"content_filter"}`:    "content_filter",
		`"status":"incomplete","incomplete_details":{"reason":"something_new"}`:     "length",
	} {
		got, err := translate(OpenAI, `{"id":"r",`+status+`,"output":[]}`, "")
		if err != nil {
			t.Fatal(err)
		}
		if fr := got["choices"].([]any)[0].(map[string]any)["finish_reason"]; fr != want {
			t.Errorf("%s: finish_reason %v, want %s", status, fr, want)
		}
	}

	// A refusal keeps its field for Chat clients and is text for Messages clients.
	const refusal = `{"id":"r","status":"completed","output":[{"type":"message","content":[{"type":"refusal","refusal":"no"}]}]}`
	got, _ = translate(OpenAI, refusal, "")
	wantJSON(t, "refusal", got["choices"].([]any)[0].(map[string]any)["message"], `{"role":"assistant","content":null,"refusal":"no"}`)
	got, _ = translate(Anthropic, refusal, "")
	wantJSON(t, "refusal text", got["content"], `[{"type":"text","text":"no"}]`)

	// A failed response, or something that is not one, is never a completion.
	var up *UpstreamError
	if _, err := translate(OpenAI, `{"id":"r","status":"failed","error":{"code":"server_error","message":"boom"}}`, ""); !errors.As(err, &up) || up.Type != "server_error" || up.Message != "boom" {
		t.Errorf("failed response: got %v", err)
	}
	if _, err := translate(OpenAI, `{"id":"r","status":"cancelled"}`, ""); !errors.As(err, &up) || !strings.Contains(up.Message, "cancelled") {
		t.Errorf("cancelled response: got %v", err)
	}
	for _, body := range []string{`{}`, `{"error":{"message":"x"}}`, `{"id":"r","status":"in_progress"}`} {
		if _, err := translate(Anthropic, body, ""); !errors.Is(err, ErrMalformedResponse) {
			t.Errorf("%s: got %v, want ErrMalformedResponse", body, err)
		}
	}
}

// feedAll runs events through a translator and returns its output, whether anything was
// sent before the model started, and the first error.
func feedAll(t *testing.T, tr StreamTranslator, events ...string) (string, error) {
	t.Helper()
	var out strings.Builder
	for _, ev := range events {
		frames, _, err := tr.Feed("", []byte(ev))
		for _, f := range frames {
			out.Write(f)
		}
		if err != nil {
			return out.String(), err
		}
	}
	frames, err := tr.Finish()
	for _, f := range frames {
		out.Write(f)
	}
	return out.String(), err
}

var responsesEvents = []string{
	`{"type":"response.created","response":{"id":"resp_1","created_at":12,"model":"up","status":"in_progress"}}`,
	`{"type":"response.in_progress","response":{"id":"resp_1","status":"in_progress"}}`,
	`{"type":"response.output_item.added","output_index":0,"item":{"type":"reasoning"}}`,
	`{"type":"response.output_item.done","output_index":0,"item":{"type":"reasoning","encrypted_content":"e"}}`,
	`{"type":"response.output_item.added","output_index":1,"item":{"type":"message"}}`,
	`{"type":"response.output_text.delta","output_index":1,"delta":"one"}`,
	`{"type":"response.output_text.delta","output_index":1,"delta":" two"}`,
	`{"type":"response.output_text.done","output_index":1,"text":"one two"}`,
	`{"type":"response.output_item.added","output_index":2,"item":{"type":"message"}}`,
	`{"type":"response.output_text.delta","output_index":2,"delta":"three"}`,
	`{"type":"response.output_item.added","output_index":3,"item":{"type":"function_call","call_id":"call_1","name":"f","arguments":""}}`,
	`{"type":"response.output_item.added","output_index":4,"item":{"type":"function_call","call_id":"call_2","name":"g","arguments":""}}`,
	`{"type":"response.function_call_arguments.delta","output_index":3,"delta":"{\"a\":"}`,
	`{"type":"response.function_call_arguments.delta","output_index":3,"delta":"1}"}`,
	`{"type":"response.function_call_arguments.done","output_index":3,"arguments":"{\"a\":1}"}`,
	`{"type":"response.output_item.done","output_index":3,"item":{"type":"function_call","arguments":"{\"a\":1}"}}`,
	`{"type":"response.output_item.done","output_index":4,"item":{"type":"function_call","arguments":"{\"b\":2}"}}`,
	`{"type":"response.completed","response":{"id":"resp_1","status":"completed","usage":{"input_tokens":10,"output_tokens":5}}}`,
}

func TestResponsesToOpenAIStream(t *testing.T) {
	tr, err := NewStreamTranslator(Responses, OpenAI, "asked", true)
	if err != nil {
		t.Fatal(err)
	}
	// Nothing is sent, so nothing is committed, until the model has started.
	for _, ev := range responsesEvents[:2] {
		if frames, content, err := tr.Feed("", []byte(ev)); len(frames) > 0 || content || err != nil {
			t.Fatalf("%s: frames %q content %v err %v", ev, frames, content, err)
		}
	}
	out, err := feedAll(t, tr, responsesEvents[2:]...)
	if err != nil {
		t.Fatal(err)
	}
	var content, finish string
	args, ids := map[float64]string{}, map[float64]string{}
	frames := strings.Split(strings.TrimSpace(out), "\n\n")
	if frames[len(frames)-1] != "data: [DONE]" {
		t.Fatalf("stream does not end with [DONE]: %q", out)
	}
	for _, f := range frames[:len(frames)-1] {
		m := decodeTranslatable(t, []byte(strings.TrimPrefix(f, "data: ")))
		if m["id"] != "resp_1" || m["model"] != "asked" || m["created"] != float64(12) {
			t.Fatalf("chunk envelope: %s", f)
		}
		choices := m["choices"].([]any)
		if len(choices) == 0 {
			wantJSON(t, "usage", m["usage"], `{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}`)
			continue
		}
		ch := choices[0].(map[string]any)
		d := ch["delta"].(map[string]any)
		if s, ok := d["content"].(string); ok {
			content += s
		}
		if fr, ok := ch["finish_reason"].(string); ok {
			finish = fr
		}
		if tcs, ok := d["tool_calls"].([]any); ok {
			tc := tcs[0].(map[string]any)
			i := tc["index"].(float64)
			args[i] += tc["function"].(map[string]any)["arguments"].(string)
			if id, ok := tc["id"].(string); ok {
				ids[i] = id
			}
		}
	}
	if content != "one two\n\nthree" || finish != "tool_calls" {
		t.Errorf("content %q finish %q", content, finish)
	}
	if !reflect.DeepEqual(ids, map[float64]string{0: "call_1", 1: "call_2"}) || !reflect.DeepEqual(args, map[float64]string{0: `{"a":1}`, 1: `{"b":2}`}) {
		t.Errorf("tool calls %v %v", ids, args)
	}
	if in, outTok, ok := tr.Usage(); !ok || in != 10 || outTok != 5 {
		t.Errorf("Usage = %d %d %v", in, outTok, ok)
	}

	quiet, _ := NewStreamTranslator(Responses, OpenAI, "", false)
	if out, _ := feedAll(t, quiet, responsesEvents...); strings.Contains(out, `"usage"`) || !strings.Contains(out, `"model":"up"`) {
		t.Errorf("without include_usage: %s", out)
	}
}

func TestResponsesToAnthropicStream(t *testing.T) {
	tr, err := NewStreamTranslator(Responses, Anthropic, "asked", false)
	if err != nil {
		t.Fatal(err)
	}
	out, err := feedAll(t, tr, responsesEvents...)
	if err != nil {
		t.Fatal(err)
	}
	var kinds []string
	for _, line := range strings.Split(out, "\n") {
		if ev, ok := strings.CutPrefix(line, "event: "); ok {
			kinds = append(kinds, ev)
		}
	}
	want := []string{"message_start",
		"content_block_start", "content_block_delta", "content_block_delta", "content_block_delta", "content_block_stop",
		"content_block_start", "content_block_delta", "content_block_delta", "content_block_stop",
		"content_block_start", "content_block_delta", "content_block_stop",
		"message_delta", "message_stop"}
	if !reflect.DeepEqual(kinds, want) {
		t.Errorf("events %v\nwant %v\n%s", kinds, want, out)
	}
	for _, s := range []string{`"stop_reason":"tool_use"`, `"input_tokens":10`, `"output_tokens":5`, `"id":"call_2"`, `"model":"asked"`} {
		if !strings.Contains(out, s) {
			t.Errorf("stream lacks %s:\n%s", s, out)
		}
	}
	if in, outTok, ok := tr.Usage(); !ok || in != 10 || outTok != 5 {
		t.Errorf("Usage = %d %d %v", in, outTok, ok)
	}
}

// Tool-call arguments are sent once, whichever events carry them, and only output counts
// as content.
func TestResponsesStreamDetails(t *testing.T) {
	added := func(args string) string {
		return `{"type":"response.output_item.added","output_index":7,"item":{"type":"function_call","call_id":"c","name":"f","arguments":"` + args + `"}}`
	}
	const argsDone = `{"type":"response.function_call_arguments.done","output_index":7,"arguments":"{}"}`
	const itemDone = `{"type":"response.output_item.done","output_index":7,"item":{"type":"function_call","arguments":"{}"}}`
	const completed = `{"type":"response.completed","response":{"status":"in_progress"}}` // the event decides
	for name, events := range map[string][]string{
		"with the item":            {added("{}"), argsDone, itemDone, completed},
		"only when done":           {added(""), argsDone, itemDone, completed},
		"only with the done item":  {added(""), itemDone, completed},
		"nothing after the finish": {added("{}"), completed, `{"type":"response.output_text.delta","delta":"late"}`, `[DONE]`},
		"empty deltas": {added(""), `{"type":"response.function_call_arguments.delta","output_index":7,"delta":""}`,
			`{"type":"response.output_text.delta","delta":""}`, argsDone, completed},
	} {
		tr, _ := NewStreamTranslator(Responses, OpenAI, "", false)
		out, err := feedAll(t, tr, events...)
		if err != nil || strings.Count(out, `"arguments":"{}"`) != 1 || strings.Count(out, "[DONE]") != 1 || strings.Contains(out, `"content"`) {
			t.Errorf("%s: err %v\n%s", name, err, out)
		}
	}

	tr, _ := NewStreamTranslator(Responses, OpenAI, "", false)
	if frames, err := tr.Finish(); frames != nil || err != nil {
		t.Errorf("Finish before any event: %q %v", frames, err)
	}
	if _, _, err := tr.Feed("", []byte(argsDone)); err == nil {
		t.Errorf("arguments for an unknown item were accepted")
	}

	tr, _ = NewStreamTranslator(Responses, OpenAI, "", false)
	for _, step := range []struct {
		event   string
		content bool
	}{
		{`{"type":"response.output_item.added","output_index":0,"item":{"type":"reasoning"}}`, false},
		{`{"type":"response.output_item.added","output_index":1,"item":{"type":"message"}}`, false},
		{`{"type":"response.output_text.delta","output_index":1,"delta":"x"}`, true},
		{added(""), true},
	} {
		if _, content, err := tr.Feed("", []byte(step.event)); content != step.content || err != nil {
			t.Errorf("%s: content %v err %v, want %v", step.event, content, err, step.content)
		}
	}

	for _, ev := range []string{`{"type":"error"}`, `{"type":"response.cancelled","response":{"status":"completed"}}`, `{"type":"response.failed"}`} {
		tr, _ := NewStreamTranslator(Responses, OpenAI, "", false)
		_, err := feedAll(t, tr, ev)
		var up *UpstreamError
		if !errors.As(err, &up) || up.Type == "" || up.Message == "" {
			t.Errorf("%s: got %v, want an upstream error with a type and message", ev, err)
		}
	}
}

// A failure, an error event and a stream that just stops are errors in both client
// dialects, never a clean finish; an incomplete response is cut short, not failed.
func TestResponsesStreamEndings(t *testing.T) {
	start := responsesEvents[:6]
	for _, client := range []string{OpenAI, Anthropic} {
		run := func(events ...string) (string, error) {
			tr, err := NewStreamTranslator(Responses, client, "", false)
			if err != nil {
				t.Fatal(err)
			}
			return feedAll(t, tr, append(append([]string{}, start...), events...)...)
		}
		clean := map[string]string{OpenAI: "finish_reason\":\"", Anthropic: "message_stop"}[client]
		for _, ev := range []string{
			`{"type":"response.failed","response":{"id":"r","error":{"code":"server_error","message":"boom"}}}`,
			`{"type":"error","code":"server_error","message":"boom"}`,
		} {
			out, err := run(ev)
			var up *UpstreamError
			if !errors.As(err, &up) || up.Message != "boom" || !strings.Contains(out, "boom") || strings.Contains(out, clean) {
				t.Errorf("%s %s: err %v out %s", client, ev, err, out)
			}
		}
		if out, err := run(); !errors.Is(err, ErrStreamTruncated) || strings.Contains(out, clean) {
			t.Errorf("%s truncated: err %v out %s", client, err, out)
		}
		out, err := run(`{"type":"response.incomplete","response":{"id":"r","incomplete_details":{"reason":"max_output_tokens"}}}`)
		want := map[string]string{OpenAI: `"finish_reason":"length"`, Anthropic: `"stop_reason":"max_tokens"`}[client]
		if err != nil || !strings.Contains(out, want) {
			t.Errorf("%s incomplete: err %v out %s", client, err, out)
		}
	}
}

func TestResponsesStreamRefusal(t *testing.T) {
	events := []string{
		`{"type":"response.output_item.added","output_index":0,"item":{"type":"message"}}`,
		`{"type":"response.refusal.delta","output_index":0,"delta":"no"}`,
		`{"type":"response.completed","response":{}}`,
	}
	for client, want := range map[string]string{OpenAI: `"delta":{"refusal":"no"}`, Anthropic: `"text":"no"`} {
		tr, _ := NewStreamTranslator(Responses, client, "", false)
		if out, err := feedAll(t, tr, events...); err != nil || !strings.Contains(out, want) {
			t.Errorf("%s: err %v, want %s in %s", client, err, want, out)
		}
	}
}
