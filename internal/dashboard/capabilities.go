package dashboard

import "github.com/mwpastore/marv/internal/config"

// missingCapabilities lists the nil (unknown) capability attributes for a model
// with each attribute classified by the observed-union model (issue #74):
// auto-discoverable when the provider's last successful model-list sweep
// stated the field for at least one listed entry (discoverable[name]) AND this
// entry itself is named by that list (listed); manual otherwise. A nil caps
// pointer reports all 8 attributes as missing. The request-form fields
// (thinking_form, sampling_params, output_limit_field) and the Responses API
// fields (responses_api, hosted_tools) are never gaps: the former have two
// fallbacks — the model-name rule, run against the known_as identity hint when
// the deployment declares one — and the latter only matter to providers that
// serve /v1/responses, where unknown is found out at request time. Nor is
// chat_completions: only config states it, and unset means true. Nor is
// context_editing: it never prunes a target (issue #152), so an unknown value
// costs nothing at dispatch — it only routes the carry/emulate/refuse decision
// in the context-management path.
func missingCapabilities(discoverable map[string]bool, listed bool, caps *config.Capabilities) []AttrGap {
	// A model known to have no reasoning support cannot declare thinking levels,
	// so a gap there would be un-clearable noise: only flag it when reasoning is
	// unknown or true. A stated-empty thinking_levels set (pointer to empty) is
	// not a gap: the vendor stated the model accepts no levels.
	reasoningOff := caps != nil && caps.Reasoning != nil && !*caps.Reasoning
	checks := []struct {
		name    string
		missing bool
	}{
		{"vision", caps == nil || caps.Vision == nil},
		{"tools", caps == nil || caps.Tools == nil},
		{"structured_outputs", caps == nil || caps.StructuredOutputs == nil},
		{"reasoning", caps == nil || caps.Reasoning == nil},
		{"thinking_levels", !reasoningOff && (caps == nil || caps.ThinkingLevels == nil)},
		{"context_window", caps == nil || caps.ContextWindow == nil},
		{"max_input_tokens", caps == nil || caps.MaxInputTokens == nil},
		{"max_output_tokens", caps == nil || caps.MaxOutputTokens == nil},
	}

	var out []AttrGap
	for _, c := range checks {
		if c.missing {
			out = append(out, AttrGap{
				Name:         c.name,
				Discoverable: listed && discoverable[c.name],
			})
		}
	}
	return out
}

// tableFilledCapabilities lists the attributes whose value came from the
// embedded capability table, in config.CapabilityFields order.
func tableFilledCapabilities(src config.CapabilityProvenance) []TableAttr {
	var out []TableAttr
	for _, name := range config.CapabilityFields {
		if s, ok := src[name]; ok && s.Kind == config.SourceEmbeddedTable {
			out = append(out, TableAttr{Name: name, Rule: s.Rule, URL: s.URL, Via: s.Via})
		}
	}
	return out
}
