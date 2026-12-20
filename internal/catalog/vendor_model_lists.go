package catalog

import (
	"bytes"
	"encoding/json"
	"math"
	"slices"

	"github.com/mwpastore/marv/internal/config"
	"github.com/mwpastore/marv/internal/thinking"
)

// Vendor model-list metadata discovered from /v1/models-family endpoints
// (issue #34). Hosted vendors publish per-model limits and capability flags on
// their own model lists; marv reads them at discovery time instead of relying
// on the embedded table alone. Discovered values rank above the table in
// resolveCaps, so a vendor row can only ever be overridden here, never the
// reverse.
//
// Hardening rules for everything below: this parser runs for every openai- and
// anthropic-dialect upstream, so OPTIONAL vendor metadata may never fail
// discovery. Each optional field is kept raw (or under a never-failing number
// type) and decoded independently — a malformed field is ignored, never a
// whole envelope, and never a sibling field. And map-only semantics hold: a
// value is mapped when positively stated; anything else stays nil (unknown,
// fail-open).

// capabilitySupport is Anthropic's wrapper object around each boolean support
// flag ("keys are always present for all known capabilities" per the Models
// API reference). Supported is a pointer: an object present WITHOUT a verdict
// ({} or {"supported":null}) states nothing and must not become a known false
// that rejects traffic.
type capabilitySupport struct {
	Supported *bool `json:"supported"`
}

// lenientInt decodes an optionally published JSON number without ever failing
// the enclosing decode: integral values in (0, MaxInt32] (including exponent
// notation like 1e6) come through as n, while strings, nulls, objects,
// non-integral floats and anything beyond MaxInt32 leave zero, which callers
// treat as "not stated". The upper bound is not cosmetic: no token limit
// reaches 2^31, and casting an out-of-range float to int is
// implementation-defined, so the bound makes "never produces garbage" true by
// construction on every platform.
type lenientInt int

func (l *lenientInt) UnmarshalJSON(data []byte) error {
	var f float64
	if err := json.Unmarshal(data, &f); err == nil && !math.IsNaN(f) && !math.IsInf(f, 0) &&
		f > 0 && f <= math.MaxInt32 && f == math.Trunc(f) {
		*l = lenientInt(f)
	} else {
		*l = 0
	}
	return nil
}

// tryDecodeLenient decodes raw JSON into v, tolerating absence, an explicit
// JSON null (which unmarshals into structs as a successful no-op, and would
// otherwise read as "stated") and any shape mismatch by leaving v untouched
// and returning false.
func tryDecodeLenient(raw []byte, v any) bool {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		return false
	}
	return json.Unmarshal(trimmed, v) == nil
}

// statedStrictInt decodes raw JSON as a plain integer, tolerating NO float
// form: "4096.0", "1e300", "big" and anything non-positive all fail. This is
// max_model_len's documented strictness (issue #108 review), kept separate
// from lenientInt on purpose — a served window is a hard local-server figure,
// not a marketing number, and silently rounding it would misstate it.
func statedStrictInt(raw json.RawMessage) (int, bool) {
	var n int
	if err := json.Unmarshal(raw, &n); err != nil || n <= 0 {
		return 0, false
	}
	return n, true
}

// firstStatedLimit returns the first positive limit that leniently decodes
// from the given raw fields, in argument order (issue #108): it lets several
// vendor synonyms for one concept share a single precedence slot without
// duplicating the decode-and-range-check dance at each call site.
func firstStatedLimit(raws ...json.RawMessage) (int, bool) {
	for _, raw := range raws {
		var n lenientInt
		if tryDecodeLenient(raw, &n) && n > 0 {
			return int(n), true
		}
	}
	return 0, false
}

// statedBool leniently decodes raw JSON as a plain boolean: a stated true or
// false both come back with ok=true (Mistral's capabilities are exhaustive
// vendor statements, issue #110, like OpenRouter's input_modalities
// enumeration), while absence, null and any foreign value leave ok=false so
// the caller degrades that one flag only.
func statedBool(raw json.RawMessage) (bool, bool) {
	var b bool
	if !tryDecodeLenient(raw, &b) {
		return false, false
	}
	return b, true
}

// mistralCapabilitiesWire mirrors the subset of Mistral's capabilities object
// marv maps (issue #110): PLAIN stated booleans, not Anthropic's
// {"supported":...} wrapper, so it decodes separately from
// anthropicModelCapabilitiesWire and neither shape can misread the other.
// Members stay raw so a wrong-typed value degrades that flag only. Mistral's
// other booleans (completion_chat, embedding, ocr, audio*, classification,
// fine_tuning, moderation, completion_fim, unified_resources) are
// deliberately unread, and Mistral publishes no structured_outputs capability
// marv maps, so that flag stays nil.
type mistralCapabilitiesWire struct {
	Vision          json.RawMessage `json:"vision"`
	FunctionCalling json.RawMessage `json:"function_calling"`
	Reasoning       json.RawMessage `json:"reasoning"`
}

// xaiCapabilitiesWire mirrors the subset of xAI's capabilities object marv
// maps (issue #110): reasoning_effort, the reasoning-effort values the model
// accepts. default_reasoning_effort is a default, not a stated capability
// set, and stays unread; xAI's modalities live on /v1/language-models and are
// out of scope.
type xaiCapabilitiesWire struct {
	ReasoningEffort json.RawMessage `json:"reasoning_effort"`
}

// deepSeekEffortWire mirrors DeepSeek's top-level effort object (issue #110):
// supported_levels, the reasoning-effort levels the model accepts (the vendor
// already excludes "none"). default_level is not a marv concept and stays
// unread.
type deepSeekEffortWire struct {
	SupportedLevels json.RawMessage `json:"supported_levels"`
}

// anthropicModelCapabilitiesWire mirrors the subset of Anthropic's
// ModelCapabilities object marv maps (issue #34, issue #152): image_input,
// structured_outputs, effort, thinking and context_management. Members stay
// raw so one malformed sub-object cannot sink its siblings. The API states
// more (the object carries eleven members: async_tools, batch, citations,
// code_execution, pdf_input, server_tools and others); nothing else lines up
// with current Capabilities fields.
type anthropicModelCapabilitiesWire struct {
	ImageInput        json.RawMessage `json:"image_input"`
	StructuredOutputs json.RawMessage `json:"structured_outputs"`
	Effort            json.RawMessage `json:"effort"`
	Thinking          json.RawMessage `json:"thinking"`
	ContextManagement json.RawMessage `json:"context_management"`
}

// anthropicEffortStates mirrors the effort (reasoning_effort) capability: an
// overall support gate over per-level flags. There is no "minimal" on
// Anthropic's scale.
type anthropicEffortStates struct {
	Supported *bool              `json:"supported"`
	Low       *capabilitySupport `json:"low"`
	Medium    *capabilitySupport `json:"medium"`
	High      *capabilitySupport `json:"high"`
	XHigh     *capabilitySupport `json:"xhigh"`
	Max       *capabilitySupport `json:"max"`
}

// anthropicThinkingStates mirrors the thinking capability: an overall support
// gate plus the thinking type configurations the model accepts. Every member
// stays raw and is decoded on its own, so a foreign value under one of them
// degrades only what that member states.
type anthropicThinkingStates struct {
	Supported json.RawMessage `json:"supported"`
	Types     json.RawMessage `json:"types"`
}

type anthropicThinkingTypes struct {
	Adaptive json.RawMessage `json:"adaptive"`
	Enabled  json.RawMessage `json:"enabled"`
}

// anthropicContextManagementStates mirrors the context_management capability
// (issue #152): an overall support gate plus one states object per strategy,
// keyed by the exact wire strings (shape verified against the live Models API
// on 2026-12-21). Members stay raw and are decoded on their own, so a
// malformed member degrades only what that member states. A stated
// per-strategy false is vendor knowledge — stated unsupported, never unknown.
type anthropicContextManagementStates struct {
	Supported     json.RawMessage `json:"supported"`
	ClearToolUses json.RawMessage `json:"clear_tool_uses_20250919"`
	ClearThinking json.RawMessage `json:"clear_thinking_20251015"`
	Compact       json.RawMessage `json:"compact_20260112"`
}

// strategies maps the stated context_management object onto the context_editing
// strategy set, or nil when the answer is not stated. The overall gate comes
// first, as it does for effort: context_management stated unsupported is a
// stated-empty set whatever the strategies say, and an unstated gate leaves
// the field unknown even when a strategy member is stated. Otherwise each
// strategy member states its own verdict and the result is the set of
// strategies stated true — possibly empty, when every stated strategy is
// false. With the gate stated true but no strategy member stated at all the
// field stays unknown, exactly like effort.supported=true with no per-level
// flags.
func (s anthropicContextManagementStates) strategies() *[]string {
	var supported bool
	if !tryDecodeLenient(s.Supported, &supported) {
		return nil
	}
	if !supported {
		empty := []string{}
		return &empty
	}
	out := []string{}
	statedAny := false
	for _, m := range []struct {
		name string
		raw  json.RawMessage
	}{
		{config.ContextEditingClearToolUses, s.ClearToolUses},
		{config.ContextEditingClearThinking, s.ClearThinking},
		{config.ContextEditingCompact, s.Compact},
	} {
		var sup capabilitySupport
		if !tryDecodeLenient(m.raw, &sup) || sup.Supported == nil {
			continue
		}
		statedAny = true
		if *sup.Supported {
			out = append(out, m.name)
		}
	}
	if !statedAny {
		// Gate stated true but no strategy member stated: unknown, like
		// effort.supported=true with no per-level flags.
		return nil
	}
	return &out
}

// supported returns the overall gate, or nil when it is absent or not a bool.
func (t anthropicThinkingStates) supported() *bool {
	var v bool
	if !tryDecodeLenient(t.Supported, &v) {
		return nil
	}
	return &v
}

// form maps the stated thinking types onto Capabilities.ThinkingForm, or ""
// when the answer is not fully stated. The overall gate comes first, as it
// does for effort: thinking stated unsupported is "none" whatever the types
// say. Otherwise adaptive wins when the model accepts it (a model that
// accepts both has the manual budget deprecated); "manual" and "none" need
// adaptive stated false, and "none" needs enabled stated false too, so a
// missing or malformed member never turns thinking off.
func (t anthropicThinkingStates) form() string {
	if s := t.supported(); s != nil && !*s {
		return config.ThinkingFormNone
	}
	var types anthropicThinkingTypes
	if !tryDecodeLenient(t.Types, &types) {
		return ""
	}
	var adaptive, enabled capabilitySupport
	if !tryDecodeLenient(types.Adaptive, &adaptive) || adaptive.Supported == nil {
		return ""
	}
	if *adaptive.Supported {
		return config.ThinkingFormAdaptive
	}
	if !tryDecodeLenient(types.Enabled, &enabled) || enabled.Supported == nil {
		return ""
	}
	if *enabled.Supported {
		return config.ThinkingFormManual
	}
	return config.ThinkingFormNone
}

// canonicalThinkingLevels filters candidate level names down to the canonical
// scale, emitted in scale order. "none" is dropped even when upstream lists
// it: asking for no thinking stays an explicit request-level decision, so a
// discovered set must never carry it (spec §Thinking Levels).
func canonicalThinkingLevels(candidates []string) []string {
	if len(candidates) == 0 {
		return nil
	}
	allowed := make(map[string]bool, len(candidates))
	for _, c := range candidates {
		allowed[c] = true
	}
	var out []string
	for _, level := range thinking.Scale {
		if level != "none" && allowed[level] {
			out = append(out, level)
		}
	}
	return out
}

// modelListEntry is one entry of a /v1/models-shaped list. Optional vendor
// fields carry the union of the shapes marv understands so the body is decoded
// ONCE and each entry is interpreted by whichever fields it actually carries —
// no per-entry shape routing, no misrouting when two upstreams add overlapping
// key names, and a foreign value under any of these keys degrades that field
// only. (Envelope-level shape sniffing — data envelope vs bare array, issue
// #108 — happens in parseModelsResponse, before entries reach this union.)
// max_model_len keeps its original no-float strictness ("4096.0" and "1e300"
// stay rejected) but is decoded leniently at the field level (issue #108
// review): a wrong-typed value degrades the window, never the entry, so the
// model stays routable and the next window tier wins.
type modelListEntry struct {
	ID          string          `json:"id"`
	MaxModelLen json.RawMessage `json:"max_model_len"` // vLLM field

	// Anthropic Models API (all optional).
	MaxInputTokens json.RawMessage `json:"max_input_tokens"`
	MaxTokens      json.RawMessage `json:"max_tokens"`
	Capabilities   json.RawMessage `json:"capabilities"`

	// OpenRouter model list (all optional).
	ContextLength       lenientInt      `json:"context_length"`
	Architecture        json.RawMessage `json:"architecture"`
	TopProvider         json.RawMessage `json:"top_provider"`
	SupportedParameters json.RawMessage `json:"supported_parameters"`
	Reasoning           json.RawMessage `json:"reasoning"`

	// Mistral (max_context_length) and DeepSeek (context_window,
	// max_output_tokens) model lists (all optional, issue #108). The two window
	// fields are synonyms of OpenRouter's context_length and no vendor serves
	// more than one of them, so they join it in the same lowest window
	// precedence tier.
	MaxContextLength json.RawMessage `json:"max_context_length"`
	ContextWindow    json.RawMessage `json:"context_window"`
	MaxOutputTokens  json.RawMessage `json:"max_output_tokens"`

	// DeepSeek per-entry capability fields (all optional, issue #110):
	// input_modalities ("text"/"image" enumeration) and effort
	// (supported_levels). Both are top-level on a DeepSeek entry; Anthropic's
	// effort lives inside capabilities. An entry carrying both effort shapes
	// is decoded by both, and the top-level block runs after the capabilities
	// block in vendorEntryCaps, so it wins (pinned by
	// TestParseModelsResponseEffortKeyCollisionLastWriterWins).
	InputModalities json.RawMessage `json:"input_modalities"`
	Effort          json.RawMessage `json:"effort"`

	// Fireworks per-entry capability fields (all optional): top-level plain
	// stated booleans on its /inference/v1/models list. Shape-keyed, not
	// URL-keyed: ANY entry carrying these keys is read as stated booleans,
	// whichever host serves it (today no other vendor's shape uses these key
	// names, so the union stays collision-free).
	SupportsImageInput json.RawMessage `json:"supports_image_input"`
	SupportsTools      json.RawMessage `json:"supports_tools"`
}

// openRouterArchitecture carries the input-modality enumeration marv maps.
type openRouterArchitecture struct {
	InputModalities []string `json:"input_modalities"`
}

// openRouterReasoning is the reasoning object OpenRouter attaches to models:
// support flags plus the effort levels it accepts.
type openRouterReasoning struct {
	SupportedEfforts []string `json:"supported_efforts"`
}

// vendorEntryCaps maps one list entry's stated vendor metadata into
// capabilities, leaving every field nil unless positively stated.
//
// The window and input maximum always come from exactly ONE stated source,
// resolved in a fixed precedence that governs all three of them —
// max_model_len > Anthropic max_input_tokens > the context-window synonyms
// (OpenRouter context_length, Mistral max_context_length, DeepSeek
// context_window; first stated wins within that lowest tier, and the pair is
// set together or not at all), and an unusable higher-ranked value falls
// through rather than blocking the next — so one entry never mixes two
// sources into one limit pair. On hosts without max_model_len a bare
// context_length often means the TRAINED context rather than the served
// window, which is why the more specific figures win.
// The bullets below describe each source's mapping once it has won that
// resolution; the output cap (max_tokens) is its own concept and maps
// independently of the window source.
//
//   - vLLM max_model_len -> ContextWindow + MaxInputTokens (a local server's
//     served window IS its input maximum);
//   - Anthropic max_input_tokens -> ContextWindow + MaxInputTokens (the API
//     defines it as the maximum input context window size); Anthropic
//     max_tokens -> MaxOutputTokens. That is the synchronous Messages limit;
//     the Batch API publishes a different output limit and marv does not proxy
//     batches (issue #34 note);
//   - Anthropic capabilities.image_input / structured_outputs / thinking
//     .supported -> Vision / StructuredOutputs / Reasoning; capabilities.effort
//     per-level flags (gated on effort.supported) -> ThinkingLevels, with
//     effort.supported stated false mapping to a stated-empty set (no levels
//     accepted, issue #73);
//     capabilities.thinking.types.adaptive / .enabled -> ThinkingForm (see
//     anthropicThinkingStates.form); capabilities.context_management ->
//     ContextEditing per strategy (issue #152), with a stated per-strategy
//     false resolving to stated-unsupported, not unknown;
//   - Mistral max_context_length / DeepSeek context_window -> ContextWindow
//     ONLY, in the same lowest tier as OpenRouter context_length (they are
//     synonyms of it and no vendor serves more than one, so the tier order
//     among them is context_length, then max_context_length, then
//     context_window). DeepSeek max_output_tokens -> MaxOutputTokens, its own
//     concept, ranked with Anthropic max_tokens in the same slot.
//   - Mistral capabilities.vision / function_calling / reasoning -> Vision /
//     Tools / Reasoning as PLAIN stated booleans (issue #110): a stated false
//     is vendor knowledge and maps, so both directions are pinned. Mistral
//     publishes no structured_outputs capability marv maps, so that flag
//     stays nil. The object decodes through mistralCapabilitiesWire,
//     separately from the Anthropic wire, so neither shape can misread the
//     other.
//   - DeepSeek input_modalities containing "image" -> Vision, and false when
//     a present, non-empty array enumerates without image (the same
//     exhaustive enumeration rule as OpenRouter's
//     architecture.input_modalities); DeepSeek effort.supported_levels ->
//     ThinkingLevels via the canonical scale (issue #110).
//     effort.default_level is not a marv concept.
//   - xAI capabilities.reasoning_effort -> ThinkingLevels via the canonical
//     scale (issue #110); capabilities.default_reasoning_effort is a default,
//     not a stated set, and stays unread. xAI's top-level context_length maps
//     through the OpenRouter-shaped field above.
//   - Fireworks top-level supports_image_input / supports_tools -> Vision /
//     Tools as plain stated booleans, both directions (a stated false is
//     vendor knowledge and maps). Interpretation is shape-keyed, not
//     URL-keyed: any entry carrying these keys is read this way regardless of
//     host or provider. supports_chat is deliberately unmapped — marv has no
//     capability field for chat-gating (a future one could use it); kind is a
//     serving-technology label, not a capability. The list mixes
//     accounts/fireworks/models/... and accounts/fireworks/routers/... entries
//     and both are kept: routers are invocable invocation recipes and client
//     exposure is already gated by passthrough globs, so filtering discovery
//     would remove callable IDs without a safety gain.
//   - OpenRouter top-level context_length -> ContextWindow ONLY.
//     top_provider.max_completion_tokens is deliberately NOT mapped: it
//     describes a single endpoint whose fan-out marv does not see, and 124 of
//     474 live entries carry a value synthesized as exactly 0.9 x the window —
//     turning that into a hard reject would fail traffic that one of the other
//     endpoints could serve (PR #72 review). Mapping the window from
//     top_provider too would mix sources; the top-level figure is the
//     model-wide advertised one.
//   - OpenRouter architecture.input_modalities containing "image" -> Vision,
//     and false when enumerated without image (that enumeration is exhaustive
//     for inputs, unlike supported_parameters).
//   - OpenRouter supported_parameters: tools / structured_outputs /
//     reasoning|reasoning_effort|include_reasoning -> the matching flag true;
//     a reasoning OBJECT present also implies Reasoning (single source: either
//     signal states reasoning support). Presence-only throughout — absence
//     stays unknown because an under-reported parameter must not reject
//     traffic; the table or config may still state a false the list omits.
//   - OpenRouter reasoning.supported_efforts -> ThinkingLevels via the
//     canonical scale.
//
// Tools for Anthropic remain unmapped: the Models API states no tools
// capability, so it stays unknown here and comes from the embedded table or
// config.
func vendorEntryCaps(item modelListEntry) *config.Capabilities {
	caps := &config.Capabilities{}
	stated := false

	// Window + input maximum: exactly one stated source, fixed precedence
	// (PR #72 review): a local server's served window (max_model_len) outranks
	// Anthropic's stated input window, which outranks the context-window
	// synonyms — on hosts without max_model_len a bare context_length often
	// means the TRAINED context rather than the served window.
	var maxLen int
	var maxLenOK bool
	if n, ok := statedStrictInt(item.MaxModelLen); ok {
		maxLen, maxLenOK = n, true
	}
	switch {
	case maxLenOK:
		caps.ContextWindow = &maxLen
		caps.MaxInputTokens = &maxLen
		stated = true
	default:
		var maxIn lenientInt
		var anthropicInOK bool
		if tryDecodeLenient(item.MaxInputTokens, &maxIn) && maxIn > 0 {
			anthropicInOK = true
		}
		if anthropicInOK {
			n := int(maxIn)
			caps.ContextWindow = &n
			caps.MaxInputTokens = &n
			stated = true
		} else if item.ContextLength > 0 {
			n := int(item.ContextLength)
			caps.ContextWindow = &n
			stated = true
		} else if n, ok := firstStatedLimit(item.MaxContextLength, item.ContextWindow); ok {
			caps.ContextWindow = &n
			stated = true
		}
	}
	// Output cap is its own concept and maps independently of the window
	// source: Anthropic max_tokens, then DeepSeek max_output_tokens (issue
	// #108); no vendor serves both, so the order only fixes determinism.
	if n, ok := firstStatedLimit(item.MaxTokens, item.MaxOutputTokens); ok {
		caps.MaxOutputTokens = &n
		stated = true
	}

	if len(item.Capabilities) > 0 {
		var wire anthropicModelCapabilitiesWire
		if tryDecodeLenient(item.Capabilities, &wire) {
			var img capabilitySupport
			if tryDecodeLenient(wire.ImageInput, &img) && img.Supported != nil {
				v := *img.Supported
				caps.Vision = &v
				stated = true
			}
			var so capabilitySupport
			if tryDecodeLenient(wire.StructuredOutputs, &so) && so.Supported != nil {
				v := *so.Supported
				caps.StructuredOutputs = &v
				stated = true
			}
			var th anthropicThinkingStates
			if tryDecodeLenient(wire.Thinking, &th) {
				if v := th.supported(); v != nil {
					caps.Reasoning = v
					stated = true
				}
				if form := th.form(); form != "" {
					caps.ThinkingForm = form
					stated = true
				}
			}
			var effort anthropicEffortStates
			if tryDecodeLenient(wire.Effort, &effort) && effort.Supported != nil {
				if *effort.Supported {
					var candidates []string
					for _, lvl := range []struct {
						name string
						src  *capabilitySupport
					}{
						{"low", effort.Low},
						{"medium", effort.Medium},
						{"high", effort.High},
						{"xhigh", effort.XHigh},
						{"max", effort.Max},
					} {
						if lvl.src != nil && lvl.src.Supported != nil && *lvl.src.Supported {
							candidates = append(candidates, lvl.name)
						}
					}
					if levels := canonicalThinkingLevels(candidates); len(levels) > 0 {
						caps.ThinkingLevels = &levels
						stated = true
					}
				} else {
					// effort.supported stated false: the model states it accepts no
					// thinking levels. That is vendor knowledge, so it maps as a
					// stated-empty set (pointer to empty), never as unknown.
					empty := []string{}
					caps.ThinkingLevels = &empty
					stated = true
				}
			}
			// Anthropic capabilities.context_management (issue #152): a states
			// object keyed by the exact wire strings. A stated per-strategy false
			// is vendor knowledge — stated unsupported, never unknown — so the
			// mapped set may be smaller than the provider default (the
			// discriminating live case: compact_20260112 stated false on
			// claude-opus-4-5-20251101 and claude-haiku-4-5-20251001).
			var ctxMgmt anthropicContextManagementStates
			if tryDecodeLenient(wire.ContextManagement, &ctxMgmt) {
				if strategies := ctxMgmt.strategies(); strategies != nil {
					caps.ContextEditing = strategies
					stated = true
				}
			}
		}

		// Mistral's capabilities object: plain stated booleans (issue #110),
		// decoded through their own wire so a Mistral object and an Anthropic
		// object under the same key can never cross-map. Each flag degrades on
		// its own: a wrong-typed member leaves that one flag unstated. An entry
		// carries at most one Vision source today (write order: Anthropic
		// image_input, Mistral capabilities, DeepSeek input_modalities, Fireworks
		// supports_image_input, OpenRouter architecture); if two ever appear on
		// one entry, the later block wins.
		var mistral mistralCapabilitiesWire
		if tryDecodeLenient(item.Capabilities, &mistral) {
			if v, ok := statedBool(mistral.Vision); ok {
				caps.Vision = &v
				stated = true
			}
			if v, ok := statedBool(mistral.FunctionCalling); ok {
				caps.Tools = &v
				stated = true
			}
			if v, ok := statedBool(mistral.Reasoning); ok {
				caps.Reasoning = &v
				stated = true
			}
		}

		// xAI's capabilities object (issue #110): reasoning_effort lists the
		// accepted levels; anything else in the object
		// (default_reasoning_effort et al.) is unread.
		var xai xaiCapabilitiesWire
		if tryDecodeLenient(item.Capabilities, &xai) {
			var levels []string
			if tryDecodeLenient(xai.ReasoningEffort, &levels) {
				if canonical := canonicalThinkingLevels(levels); len(canonical) > 0 {
					caps.ThinkingLevels = &canonical
					stated = true
				}
			}
		}
	}

	// DeepSeek per-entry capability fields (issue #110): the modalities
	// enumeration and the effort level set, each degraded on its own. An entry
	// carries at most one Vision source today (write order: Anthropic
	// image_input, Mistral capabilities, DeepSeek input_modalities, Fireworks
	// supports_image_input, OpenRouter architecture); if two ever appear on one
	// entry, the later block wins.
	if len(item.InputModalities) > 0 {
		var mods []string
		if tryDecodeLenient(item.InputModalities, &mods) && len(mods) > 0 {
			vision := slices.Contains(mods, "image")
			caps.Vision = &vision
			stated = true
		}
	}
	if len(item.Effort) > 0 {
		var effort deepSeekEffortWire
		if tryDecodeLenient(item.Effort, &effort) {
			var levels []string
			if tryDecodeLenient(effort.SupportedLevels, &levels) {
				if canonical := canonicalThinkingLevels(levels); len(canonical) > 0 {
					caps.ThinkingLevels = &canonical
					stated = true
				}
			}
		}
	}

	// Fireworks per-entry booleans: top-level plain stated booleans, each
	// degraded on its own (statedBool), shape-keyed like every other field in
	// this union. supports_chat and kind stay unread (see the doc comment).
	// OpenRouter's supported_parameters is a later Tools writer; if both ever
	// appear on one entry, that block wins, as for Vision.
	if v, ok := statedBool(item.SupportsImageInput); ok {
		caps.Vision = &v
		stated = true
	}
	if v, ok := statedBool(item.SupportsTools); ok {
		caps.Tools = &v
		stated = true
	}

	// top_provider is deliberately unread: its max_completion_tokens is
	// endpoint-scoped and often synthesized, and reading its context_length
	// would mix sources with the model-wide figure above (see doc comment).
	if len(item.Architecture) > 0 {
		var arch openRouterArchitecture
		if tryDecodeLenient(item.Architecture, &arch) && len(arch.InputModalities) > 0 {
			vision := slices.Contains(arch.InputModalities, "image")
			caps.Vision = &vision
			stated = true
		}
	}
	if len(item.SupportedParameters) > 0 {
		var params []string
		if tryDecodeLenient(item.SupportedParameters, &params) {
			if slices.Contains(params, "tools") {
				v := true
				caps.Tools = &v
				stated = true
			}
			if slices.Contains(params, "structured_outputs") {
				v := true
				caps.StructuredOutputs = &v
				stated = true
			}
			if slices.Contains(params, "reasoning") ||
				slices.Contains(params, "reasoning_effort") ||
				slices.Contains(params, "include_reasoning") {
				v := true
				caps.Reasoning = &v
				stated = true
			}
		}
	}
	// The reasoning object alone does NOT assert support (mere presence is not
	// a positive statement — {"mandatory":false} or {"supported":false} would
	// flip it optimistic against a table/config false). Only the one
	// genuinely positive sub-statement implies it: a non-empty
	// supported_efforts, which is also exactly the case where levels would
	// otherwise be set with reasoning unknown.
	if len(item.Reasoning) > 0 {
		var reasoning openRouterReasoning
		if tryDecodeLenient(item.Reasoning, &reasoning) {
			if levels := canonicalThinkingLevels(reasoning.SupportedEfforts); len(levels) > 0 {
				if caps.Reasoning == nil {
					v := true
					caps.Reasoning = &v
				}
				caps.ThinkingLevels = &levels
				stated = true
			}
		}
	}

	if !stated {
		return nil
	}
	return caps
}
