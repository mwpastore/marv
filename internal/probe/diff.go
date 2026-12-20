package probe

import (
	"fmt"
	"reflect"
	"slices"

	"github.com/mwpastore/marv/internal/catalog"
	"github.com/mwpastore/marv/internal/config"
)

// diff turns observed values into the fields to declare for e. A discovered value
// is left alone even when the probe disagrees: discovery re-reads it every poll,
// and an override would pin it.
func diff(e *catalog.ModelEntry, observed *config.Capabilities, notes *[]string) ([]Change, *config.Capabilities) {
	var changes []Change
	var fields []string
	for _, f := range observed.SetFields() {
		want, cur := value(observed, f), value(e.Capabilities, f)
		src := e.CapSources.Source(f)
		if cur != nil && reflect.DeepEqual(want, cur) {
			continue
		}
		if src != nil && src.Kind == config.SourceDiscovery {
			*notes = append(*notes, fmt.Sprintf("%s: discovered %v, probe saw %v; left to discovery", f, cur, want))
			continue
		}
		c := Change{Field: f, Current: cur, Value: want, Prunes: prunes(f, cur, want)}
		if src != nil {
			c.Source = string(src.Kind)
		}
		changes = append(changes, c)
		fields = append(fields, f)
	}

	// The table's token limits are dropped as a set once a higher layer sets one,
	// so a declared limit has to restate the others or they become unknown.
	if slices.Contains(fields, "max_output_tokens") {
		for _, f := range []string{"context_window", "max_input_tokens"} {
			if src := e.CapSources.Source(f); src != nil && src.Kind == config.SourceEmbeddedTable {
				changes = append(changes, Change{Field: f, Current: value(e.Capabilities, f), Source: string(src.Kind), Value: value(e.Capabilities, f)})
				fields = append(fields, f)
			}
		}
	}
	if len(changes) == 0 {
		return nil, nil
	}
	return changes, pick(observed, e.Capabilities, fields)
}

// prunes says what a new value rejects that the current one does not, or "".
func prunes(field string, cur, want any) string {
	switch field {
	case "vision":
		if want == false && cur != false {
			return "requests carrying an image"
		}
	case "tools":
		if want == false && cur != false {
			return "requests carrying tools"
		}
	case "structured_outputs":
		if want == false && cur != false {
			return "requests that need a JSON schema enforced (json_schema output or strict tools)"
		}
	case "max_output_tokens":
		if n, ok := cur.(int); !ok || n > want.(int) {
			return fmt.Sprintf("requests asking for more than %d output tokens", want)
		}
	case "responses_api":
		if want == false && cur != false {
			return "/v1/responses requests (they are relayed only, never translated)"
		}
	}
	return ""
}

// value is a field's value with pointers dereferenced, or nil when unset.
func value(c *config.Capabilities, field string) any {
	if c == nil {
		return nil
	}
	b := func(p *bool) any {
		if p == nil {
			return nil
		}
		return *p
	}
	i := func(p *int) any {
		if p == nil {
			return nil
		}
		return *p
	}
	s := func(v string) any {
		if v == "" {
			return nil
		}
		return v
	}
	switch field {
	case "vision":
		return b(c.Vision)
	case "tools":
		return b(c.Tools)
	case "structured_outputs":
		return b(c.StructuredOutputs)
	case "reasoning":
		return b(c.Reasoning)
	case "thinking_levels":
		if c.ThinkingLevels == nil {
			return nil
		}
		v := slices.Clone(*c.ThinkingLevels)
		if v == nil {
			// A pointer to a nil slice is still a stated set value (the
			// typed-nil spelling of stated-empty): normalize to [] so the
			// diff treats it like SetFields/pick do, never as an unset field.
			v = []string{}
		}
		return v
	case "context_window":
		return i(c.ContextWindow)
	case "max_input_tokens":
		return i(c.MaxInputTokens)
	case "max_output_tokens":
		return i(c.MaxOutputTokens)
	case "thinking_form":
		return s(c.ThinkingForm)
	case "sampling_params":
		return b(c.SamplingParams)
	case "output_limit_field":
		return s(c.OutputLimitField)
	case "chat_completions":
		return b(c.ChatCompletions)
	case "responses_api":
		return b(c.ResponsesAPI)
	case "hosted_tools":
		if c.HostedTools == nil {
			return nil
		}
		return slices.Clone(*c.HostedTools)
	case "context_editing":
		if c.ContextEditing == nil {
			return nil
		}
		v := slices.Clone(*c.ContextEditing)
		if v == nil {
			// A pointer to a nil slice is still a stated set value (the
			// typed-nil spelling of stated-empty): normalize to [] so the
			// diff treats it like SetFields/pick do, never as an unset field.
			v = []string{}
		}
		return v
	}
	return nil
}

// pick builds a capabilities block of fields, each from observed where it was
// observed and otherwise from resolved.
func pick(observed, resolved *config.Capabilities, fields []string) *config.Capabilities {
	src := func(f string) *config.Capabilities {
		if value(observed, f) != nil {
			return observed
		}
		return resolved
	}
	out := &config.Capabilities{}
	for _, f := range fields {
		c := src(f)
		switch f {
		case "vision":
			out.Vision = c.Vision
		case "tools":
			out.Tools = c.Tools
		case "structured_outputs":
			out.StructuredOutputs = c.StructuredOutputs
		case "reasoning":
			out.Reasoning = c.Reasoning
		case "thinking_levels":
			if c.ThinkingLevels != nil {
				v := slices.Clone(*c.ThinkingLevels)
				if v == nil {
					v = []string{}
				}
				out.ThinkingLevels = &v
			}
		case "context_window":
			out.ContextWindow = c.ContextWindow
		case "max_input_tokens":
			out.MaxInputTokens = c.MaxInputTokens
		case "max_output_tokens":
			out.MaxOutputTokens = c.MaxOutputTokens
		case "thinking_form":
			out.ThinkingForm = c.ThinkingForm
		case "sampling_params":
			out.SamplingParams = c.SamplingParams
		case "output_limit_field":
			out.OutputLimitField = c.OutputLimitField
		case "chat_completions":
			out.ChatCompletions = c.ChatCompletions
		case "responses_api":
			out.ResponsesAPI = c.ResponsesAPI
		case "hosted_tools":
			if c.HostedTools != nil {
				v := slices.Clone(*c.HostedTools)
				if v == nil {
					v = []string{}
				}
				out.HostedTools = &v
			}
		case "context_editing":
			if c.ContextEditing != nil {
				v := slices.Clone(*c.ContextEditing)
				if v == nil {
					v = []string{}
				}
				out.ContextEditing = &v
			}
		}
	}
	return out
}
