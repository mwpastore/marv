package config

import (
	"errors"
	"fmt"
	"regexp"
	"strings"
	"time"

	"go.yaml.in/yaml/v4"
)

// Config is the root marv configuration loaded from YAML at startup.
type Config struct {
	Version           int                         `yaml:"version"`
	Server            ServerConfig                `yaml:"server"`
	Telemetry         TelemetryConfig             `yaml:"telemetry"`
	ControlPlane      ControlPlaneConfig          `yaml:"control_plane"`
	Dashboard         DashboardConfig             `yaml:"dashboard"`
	Sessions          SessionsConfig              `yaml:"sessions"`
	ResponsesState    ResponsesStateConfig        `yaml:"responses_state"`
	CircuitBreakers   CircuitBreakersConfig       `yaml:"circuit_breakers"`
	Providers         map[string]*ProviderConfig  `yaml:"providers"`
	VirtualKeys       map[string]*VirtualKey      `yaml:"virtual_keys"`
	Routing           RoutingConfig               `yaml:"routing"`
	VirtualProviders  map[string]*VirtualProvider `yaml:"virtual_providers"`
	HasPlaceholderEnv bool                        `yaml:"-"`
}

type ServerConfig struct {
	Listen            string        `yaml:"listen"`
	AdminListen       string        `yaml:"admin_listen"`
	AdminKey          string        `yaml:"admin_key"`
	AllowAnonymous    bool          `yaml:"allow_anonymous"`
	MaxNestingDepth   int           `yaml:"max_nesting_depth"`
	ResponseModelMode string        `yaml:"response_model_mode"` // "requested" (default) | "upstream"
	Timeouts          TimeoutConfig `yaml:"timeouts"`
}

type TimeoutConfig struct {
	Dial Duration `yaml:"dial"`
	TTFT Duration `yaml:"ttft"`
	// TTFTPer1kTokens extends the streaming first-event deadline by this much per 1k
	// estimated input tokens, so long-context prefills are not cut off by a flat ttft.
	TTFTPer1kTokens Duration `yaml:"ttft_per_1k_tokens"`
	NonStream       Duration `yaml:"non_stream"`
	StreamIdle      Duration `yaml:"stream_idle"`
	Classifier      Duration `yaml:"classifier"`
	HealthCheck     Duration `yaml:"health_check"`
}

type TelemetryConfig struct {
	LogLevel              string           `yaml:"log_level"`
	RingBufferMaxBytes    int64            `yaml:"ring_buffer_max_bytes"`
	DebugBodyMaxBytes     int              `yaml:"debug_body_max_bytes"`
	RedactLocalOnlyBodies *bool            `yaml:"redact_local_only_bodies"`
	Prometheus            PrometheusConfig `yaml:"prometheus"`
	OTLP                  OTLPConfig       `yaml:"otlp"`
}

func (t TelemetryConfig) ShouldRedactLocalOnlyBodies() bool {
	if t.RedactLocalOnlyBodies == nil {
		return true
	}
	return *t.RedactLocalOnlyBodies
}

type PrometheusConfig struct {
	Enabled *bool  `yaml:"enabled"`
	Path    string `yaml:"path"`
}

func (p PrometheusConfig) IsEnabled() bool {
	if p.Enabled == nil {
		return true
	}
	return *p.Enabled
}

type OTLPConfig struct {
	Enabled     bool              `yaml:"enabled"`
	Endpoint    string            `yaml:"endpoint"`
	ServiceName string            `yaml:"service_name"`
	Headers     map[string]string `yaml:"headers"`
	// SampleRatio is the fraction (0 to 1) of requests exported when the caller sent no
	// traceparent; a caller's traceparent always decides by its own sampled flag.
	// Unset means 1: export every such request.
	SampleRatio *float64 `yaml:"sample_ratio"`
}

// EffectiveSampleRatio returns sample_ratio, or 1 when it is unset.
func (o OTLPConfig) EffectiveSampleRatio() float64 {
	if o.SampleRatio == nil {
		return 1
	}
	return *o.SampleRatio
}

type ControlPlaneConfig struct {
	RestEnabled        *bool    `yaml:"rest_enabled"`
	MCPEnabled         *bool    `yaml:"mcp_enabled"`
	DefaultOverrideTTL Duration `yaml:"default_override_ttl"`
}

// DashboardConfig configures the read-only SSO admin dashboard served on the
// isolated admin listener under /dashboard/ (opt-in, default disabled).
type DashboardConfig struct {
	Enabled       bool        `yaml:"enabled"`
	BaseURL       string      `yaml:"base_url"`
	GitHub        GitHubOAuth `yaml:"github"`
	SessionSecret string      `yaml:"session_secret"`
	SessionTTL    Duration    `yaml:"session_ttl"`
	AllowedUsers  []string    `yaml:"allowed_users"`
	AllowedOrgs   []string    `yaml:"allowed_orgs"`
}

type GitHubOAuth struct {
	ClientID     string `yaml:"client_id"`
	ClientSecret string `yaml:"client_secret"`
}

// IsRestEnabled reports whether the REST control-plane endpoints are explicitly enabled.
// Control-plane mutation endpoints are opt-in (default false) so operators do not
// unintentionally expose live routing mutations without configuring server.admin_key.
func (c ControlPlaneConfig) IsRestEnabled() bool {
	return c.RestEnabled != nil && *c.RestEnabled
}

// IsMCPEnabled reports whether the MCP control-plane endpoint is explicitly enabled.
func (c ControlPlaneConfig) IsMCPEnabled() bool {
	return c.MCPEnabled != nil && *c.MCPEnabled
}

// IsAnyEnabled reports whether either REST or MCP control-plane endpoints are enabled.
func (c ControlPlaneConfig) IsAnyEnabled() bool {
	return c.IsRestEnabled() || c.IsMCPEnabled()
}

type SessionsConfig struct {
	Enabled    bool     `yaml:"enabled"`
	TTL        Duration `yaml:"ttl"`
	MaxEntries int      `yaml:"max_entries"`
	// EscalationPolicy decides which classes a complex virtual model may reclassify to when an
	// escalation trigger breaks a session's pin. "high_water_mark" (default) never classifies a
	// session below the class it last reached in that model, even across turns served by the
	// catch_all (classes must be declared smallest to largest);
	// "reclassify_on_trigger" offers every eligible class, so a session can move to a smaller
	// model after a trigger and oscillate across triggers. Between triggers both stay pinned.
	EscalationPolicy string `yaml:"escalation_policy"`
}

// ResponsesStateConfig bounds the in-memory map from Responses API state (stored responses
// and conversations) to the target and provider key holding it. It is read at startup.
type ResponsesStateConfig struct {
	// TTL is how long an entry is kept after it was last written. Default 720h (30 days,
	// as long as OpenAI keeps a stored response).
	TTL Duration `yaml:"ttl"`
	// MaxEntries bounds the map; at the bound the least recently used entry is dropped.
	// Default 50000.
	MaxEntries int `yaml:"max_entries"`
}

type CircuitBreakersConfig struct {
	Default CircuitBreakerPolicy            `yaml:"default"`
	Pools   map[string]CircuitBreakerPolicy `yaml:"pools"`
}

type CircuitBreakerPolicy struct {
	TTFTThreshold        Duration `yaml:"ttft_threshold"`
	TTFTPer1kTokens      Duration `yaml:"ttft_per_1k_tokens"`
	SlotUtilizationOpen  float64  `yaml:"slot_utilization_open"`
	SlotUtilizationClose float64  `yaml:"slot_utilization_close"`
	// QueueDepthOpen / QueueDepthClose bound vLLM `num_requests_waiting` hysteresis. Unset
	// open means DefaultQueueDepthOpen; an explicit 0 disables the queue signal. Unset close
	// means open/2. See EffectiveQueueDepth for how a gpu_pool policy layers over the default.
	QueueDepthOpen    *int     `yaml:"queue_depth_open"`
	QueueDepthClose   *int     `yaml:"queue_depth_close"`
	ConsecutiveErrors int      `yaml:"consecutive_errors"`
	Cooldown          Duration `yaml:"cooldown"`
}

// DefaultQueueDepthOpen is the vLLM waiting-queue depth at which a provider is demoted
// behind other candidates when circuit_breakers does not set queue_depth_open.
const DefaultQueueDepthOpen = 8

// EffectiveQueueDepth resolves the queue-depth thresholds in force for a provider: the
// default policy, overlaid by its gpu_pool policy (nil when the provider has none). A pool
// that sets queue_depth_open without queue_depth_close gets half its own open, not the
// default's close. open == 0 means the queue signal is disabled.
func EffectiveQueueDepth(def CircuitBreakerPolicy, pool *CircuitBreakerPolicy) (open, closeAt int) {
	open = DefaultQueueDepthOpen
	if def.QueueDepthOpen != nil {
		open = *def.QueueDepthOpen
	}
	closeP := def.QueueDepthClose
	if pool != nil {
		if pool.QueueDepthOpen != nil {
			open = *pool.QueueDepthOpen
			closeP = nil
		}
		if pool.QueueDepthClose != nil {
			closeP = pool.QueueDepthClose
		}
	}
	closeAt = open / 2
	if closeP != nil {
		closeAt = *closeP
	}
	return open, closeAt
}

type ProviderEndpoint struct {
	// Engine optionally identifies the inference server engine ("llama.cpp" (legacy "llamacpp") | "vllm" |
	// "ollaya" | "gemini") so marv can run its engine-specific zero-cost metadata and
	// capacity probes (llama.cpp /props & /slots; vLLM and Ollaya Prometheus /metrics queue
	// depth), whether the provider is local or non-local. Omit for other hosted APIs or
	// generic servers.
	// "gemini" is the Gemini API's OpenAI-compatibility layer: model IDs are listed without
	// their "models/" prefix, limits come from the native model list, and tool calls sent
	// upstream always carry a thought signature. It is the default for the provider named
	// "google" and for any base_url on generativelanguage.googleapis.com.
	// Ollaya serves the TypeSafe wire only, so "ollaya" requires dialects [typesafe] and
	// makes that the default when dialects is omitted.
	Engine string `yaml:"engine"`
	// BaseURL is the provider's primary upstream URL. When omitted, defaults from the
	// provider name (see providerDefaults: anthropic, openai, openrouter, google,
	// typesafe, xai, groq, mistral, deepseek, cerebras, together, fireworks).
	BaseURL string `yaml:"base_url"`
	// Dialects lists every wire dialect ("openai" | "anthropic" | "typesafe") the provider
	// serves natively, primary first. The primary dialect (Dialects[0]) is used for
	// discovery, health checks, classifier calls, and as the cross-dialect translation
	// target. A request arriving in any listed dialect is passed through losslessly with
	// no translation. When omitted, defaults from the provider name (anthropic -> [anthropic],
	// typesafe -> [typesafe]) or from engine "ollaya" (-> [typesafe]), otherwise [openai].
	Dialects []string `yaml:"dialects"`
	// DialectBaseURLs optionally overrides base_url for a natively served non-primary
	// dialect, for providers that expose their second dialect under a different URL prefix.
	// Provider-name defaults may inject an entry (see providerDefault.dialectBaseURLs),
	// but only while the dialects list still serves that dialect and the effective
	// base_url equals the cloud default: an operator who points base_url at some
	// other URL, or drops the dialect from dialects, owns the topology and gets
	// no injection. An explicit base_url equal to the cloud default still gets one.
	DialectBaseURLs map[string]string `yaml:"dialect_base_urls"`
	// DialectBaseURLsAllowRemote lets a local provider's dialect_base_urls point at a
	// different host than base_url. Off by default so `local: true` keeps meaning one host.
	DialectBaseURLsAllowRemote bool `yaml:"dialect_base_urls_allow_remote"`
	// DialectAuth overrides the upstream auth header style per dialect
	// ("bearer", "x-api-key" or "both"); unset dialects use the inferred default.
	DialectAuth map[string]string `yaml:"dialect_auth"`
}

type ProviderConfig struct {
	Endpoint            ProviderEndpoint             `yaml:"endpoint"`
	Local               bool                         `yaml:"local"`
	Keys                []string                     `yaml:"keys"`
	Discover            bool                         `yaml:"discover"`
	DiscoverInterval    Duration                     `yaml:"discover_interval"`
	GPUPool             string                       `yaml:"gpu_pool"`
	Passthrough         []string                     `yaml:"passthrough"`
	Aliases             []AliasRule                  `yaml:"aliases"`
	DefaultCapabilities *Capabilities                `yaml:"default_capabilities"`
	Models              map[string]*ModelOverrideCfg `yaml:"models"`
	// ContextManagement is the provider-level opt-in for tool-result clearing
	// emulation (WI-16); model overrides and virtual-model classes may narrow
	// or widen it per route. Default off.
	ContextManagement *ContextManagementCfg `yaml:"context_management,omitempty"`
	// EmbeddedCapabilities controls whether marv's offline capability table for
	// well-known models (internal/catalog/capabilities_table.yaml) seeds this
	// provider's models. Defaults to true; false leaves only declared and
	// discovered capabilities.
	EmbeddedCapabilities *bool `yaml:"embedded_capabilities"`
}

// UseEmbeddedCapabilities reports whether the offline capability table applies to
// this provider (default true).
func (p *ProviderConfig) UseEmbeddedCapabilities() bool {
	return p.EmbeddedCapabilities == nil || *p.EmbeddedCapabilities
}

type AliasRule struct {
	Match string `yaml:"match"`
	As    string `yaml:"as"`
}

type ModelOverrideCfg struct {
	Capabilities *Capabilities `yaml:"capabilities"`
	// KnownAs names the model a deployment really is, for deployments whose
	// upstream ID carries no model name (an Azure deployment, a gateway alias,
	// a privately named fine-tune). It drives the embedded capability table
	// lookup and the dialect name-based request-form rules; explicit
	// declarations (capabilities, or default_capabilities) still win, and it
	// never replaces the outgoing model name or is serialized to clients.
	// Empty (the default) means unset: the upstream ID is used as-is.
	KnownAs string `yaml:"known_as,omitempty" json:"known_as,omitempty"`
	// ContextManagement overrides the provider's tool-result clearing
	// emulation opt-in for this model (WI-16).
	ContextManagement *ContextManagementCfg `yaml:"context_management,omitempty"`
}

// Capabilities uses pointer fields so unknown (nil) is distinct from false/0,
// enabling fail-open capability checks per spec v0.3.
type Capabilities struct {
	Vision            *bool `yaml:"vision,omitempty" json:"vision,omitempty"`
	Tools             *bool `yaml:"tools,omitempty" json:"tools,omitempty"`
	StructuredOutputs *bool `yaml:"structured_outputs,omitempty" json:"structured_outputs,omitempty"`
	// Reasoning is the "supports thinking at all" gate: false states the
	// upstream accepts no reasoning, and cross-dialect translation then drops
	// it from the request it sends (reasoning_effort, or thinking and
	// output_config.effort). nil (unknown) and true keep translation's
	// default thinking/effort mapping.
	Reasoning *bool `yaml:"reasoning,omitempty" json:"reasoning,omitempty"`
	// ThinkingLevels is the set of thinking levels the model accepts, named as
	// the upstream accepts them on the wire it speaks (canonical scale names:
	// none, minimal, low, medium, high, xhigh, max). Reasoning stays the
	// "supports thinking at all" gate. Nil means unknown and cross-dialect
	// translation uses its per-direction defaults; an explicit empty list
	// states the model accepts no thinking levels, which is why this is a
	// pointer (the same pattern as HostedTools). Stated-empty is reporting-only:
	// translation treats it exactly like unknown.
	ThinkingLevels  *[]string `yaml:"thinking_levels,omitempty" json:"thinking_levels,omitempty"`
	ContextWindow   *int      `yaml:"context_window,omitempty" json:"context_window,omitempty"`
	MaxInputTokens  *int      `yaml:"max_input_tokens,omitempty" json:"max_input_tokens,omitempty"`
	MaxOutputTokens *int      `yaml:"max_output_tokens,omitempty" json:"max_output_tokens,omitempty"`

	// The three request-form fields below say how the upstream model wants a
	// translated request spelled. Each overrides the rule cross-dialect
	// translation otherwise derives from the upstream model name, which cannot
	// recognise a deployment name, a gateway alias or a privately named
	// fine-tune. Unset keeps the name rule. They never reject a request and
	// have no effect on same-dialect passthrough.

	// ThinkingForm is the thinking configuration an Anthropic-dialect upstream
	// takes: "adaptive" (thinking {type: adaptive} steered by
	// output_config.effort), "manual" (thinking {type: enabled} with
	// budget_tokens) or "none" (no thinking configuration is ever sent).
	ThinkingForm string `yaml:"thinking_form,omitempty" json:"thinking_form,omitempty"`
	// SamplingParams says whether the upstream accepts non-default temperature
	// and top_p. False drops both from every translated request, to either
	// dialect. Only Anthropic upstreams have a model-name rule to override:
	// unset, an OpenAI-dialect upstream is sent both unchanged.
	SamplingParams *bool `yaml:"sampling_params,omitempty" json:"sampling_params,omitempty"`
	// OutputLimitField is the output-limit field an OpenAI-dialect upstream
	// takes on /v1/chat/completions: "max_tokens" or "max_completion_tokens".
	OutputLimitField string `yaml:"output_limit_field,omitempty" json:"output_limit_field,omitempty"`

	// ChatCompletions says whether an OpenAI-dialect provider serves the model
	// on /v1/chat/completions. False sends every Chat Completions, Messages and
	// /v1/systemone request marv would send there to /v1/responses instead,
	// translated and stateless (store: false); it is for models that need the
	// Responses API, at all or to call tools while reasoning. It never prunes
	// a target (though a request the Responses API cannot express moves on from
	// it) and is never found out at request time: unset means true.
	ChatCompletions *bool `yaml:"chat_completions,omitempty" json:"chat_completions,omitempty"`
	// ResponsesAPI says whether the model can be reached through the OpenAI
	// Responses API (POST /v1/responses) on its provider. /v1/responses is
	// relayed only, never translated, so false prunes the model before
	// dispatch for every /v1/responses request. Unknown is found out at
	// request time: a 404/405 moves the request on to the next candidate.
	ResponsesAPI *bool `yaml:"responses_api,omitempty" json:"responses_api,omitempty"`
	// HostedTools is the set of Responses API built-in tool types (every tool
	// type other than "function" and "custom") the model supports on its
	// provider. An entry also covers the versioned and preview spellings that
	// extend it with an underscore: "web_search" covers "web_search_preview"
	// and "web_search_2025_08_26". Nil means unknown; an explicit empty list
	// means none are supported, which is why this is a pointer.
	HostedTools *[]string `yaml:"hosted_tools,omitempty" json:"hosted_tools,omitempty"`
	// ContextEditing is the set of context-management strategies the model
	// serves natively on its provider, over the closed set clear_tool_uses,
	// clear_thinking and compact (see ContextEditingStrategies). Like
	// HostedTools one entry says nothing about the others, nil means unknown
	// and an explicit empty list means the model serves none, which is why
	// this is a pointer. It is a capability, not a dialect declaration: it
	// says what a request body may carry, never how traffic is dispatched.
	ContextEditing *[]string `yaml:"context_editing,omitempty" json:"context_editing,omitempty"`
}

// Thinking forms (Capabilities.ThinkingForm) and output-limit fields
// (Capabilities.OutputLimitField).
const (
	ThinkingFormAdaptive = "adaptive"
	ThinkingFormManual   = "manual"
	ThinkingFormNone     = "none"

	OutputLimitMaxTokens           = "max_tokens"
	OutputLimitMaxCompletionTokens = "max_completion_tokens"
)

// Context-editing strategies (Capabilities.ContextEditing): the closed set of
// Anthropic context_management edit types under their short capability names.
// The wire strings are clear_tool_uses_20250919, clear_thinking_20251015 and
// compact_20260112; discovery maps them onto these names.
const (
	ContextEditingClearToolUses = "clear_tool_uses"
	ContextEditingClearThinking = "clear_thinking"
	ContextEditingCompact       = "compact"
)

// ContextEditingStrategies lists the closed set in canonical order; config
// validation and discovery both normalise onto it so one spelling of one set
// exists.
var ContextEditingStrategies = []string{
	ContextEditingClearToolUses,
	ContextEditingClearThinking,
	ContextEditingCompact,
}

// SupportsHostedTool reports whether tools, a declared hosted_tools set,
// covers the requested Responses API tool type: an entry matches the type
// itself and any spelling that extends it with an underscore.
func SupportsHostedTool(tools []string, toolType string) bool {
	for _, t := range tools {
		if t == "" {
			continue
		}
		if toolType == t || (len(toolType) > len(t) && strings.HasPrefix(toolType, t) && toolType[len(t)] == '_') {
			return true
		}
	}
	return false
}

func cloneStringsPtr(p *[]string) *[]string {
	if p == nil {
		return nil
	}
	// Always a non-nil slice: a set-but-empty hosted_tools or thinking_levels
	// must marshal as [] (none supported / no levels accepted), never as null.
	v := make([]string, len(*p))
	copy(v, *p)
	return &v
}

// Merge returns a new Capabilities where non-nil fields in override take precedence over base.
// Pointer-to-slice fields are always deep-copied so callers cannot alias the
// base's backing array. ThinkingLevels, HostedTools and ContextEditing are
// pointers: a non-nil pointer to an empty list is a set value ("no levels
// accepted" / "no tools supported" / "no strategies served") that overrides
// like any other, and nil stays unknown.
func (c *Capabilities) Merge(override *Capabilities) *Capabilities {
	out := &Capabilities{}
	if c != nil {
		*out = *c
		out.ThinkingLevels = cloneStringsPtr(c.ThinkingLevels)
		out.SamplingParams = cloneBoolPtr(c.SamplingParams)
		out.ChatCompletions = cloneBoolPtr(c.ChatCompletions)
		out.ResponsesAPI = cloneBoolPtr(c.ResponsesAPI)
		out.HostedTools = cloneStringsPtr(c.HostedTools)
		out.ContextEditing = cloneStringsPtr(c.ContextEditing)
	}
	if override == nil {
		return out
	}
	if override.Vision != nil {
		v := *override.Vision
		out.Vision = &v
	}
	if override.Tools != nil {
		v := *override.Tools
		out.Tools = &v
	}
	if override.StructuredOutputs != nil {
		v := *override.StructuredOutputs
		out.StructuredOutputs = &v
	}
	if override.Reasoning != nil {
		v := *override.Reasoning
		out.Reasoning = &v
	}
	if override.ThinkingLevels != nil {
		out.ThinkingLevels = cloneStringsPtr(override.ThinkingLevels)
	}
	if override.ContextWindow != nil {
		v := *override.ContextWindow
		out.ContextWindow = &v
	}
	if override.MaxInputTokens != nil {
		v := *override.MaxInputTokens
		out.MaxInputTokens = &v
	}
	if override.MaxOutputTokens != nil {
		v := *override.MaxOutputTokens
		out.MaxOutputTokens = &v
	}
	if override.ThinkingForm != "" {
		out.ThinkingForm = override.ThinkingForm
	}
	if override.SamplingParams != nil {
		out.SamplingParams = cloneBoolPtr(override.SamplingParams)
	}
	if override.OutputLimitField != "" {
		out.OutputLimitField = override.OutputLimitField
	}
	if override.ChatCompletions != nil {
		out.ChatCompletions = cloneBoolPtr(override.ChatCompletions)
	}
	if override.ResponsesAPI != nil {
		out.ResponsesAPI = cloneBoolPtr(override.ResponsesAPI)
	}
	if override.HostedTools != nil {
		out.HostedTools = cloneStringsPtr(override.HostedTools)
	}
	if override.ContextEditing != nil {
		out.ContextEditing = cloneStringsPtr(override.ContextEditing)
	}
	return out
}

type VirtualKey struct {
	Name           string   `yaml:"name"`
	Key            string   `yaml:"key"`
	AllowedModels  []string `yaml:"allowed_models"`
	ForceLocalOnly bool     `yaml:"force_local_only"`
	DebugLogging   bool     `yaml:"debug_logging"`
}

type RoutingConfig struct {
	Rules    []RoutingRule `yaml:"rules"`
	CatchAll string        `yaml:"catch_all"`
}

type RoutingRule struct {
	Name   string `yaml:"name"`
	Scope  Scope  `yaml:"scope"`
	When   string `yaml:"when"`
	Target string `yaml:"target"`
}

// Scope represents either "all" or a specific list of virtual key IDs.
// An omitted scope defaults to All=true; an explicit empty sequence `scope: []`
// matches no keys.
type Scope struct {
	All      bool
	Keys     []string
	explicit bool
}

func (s *Scope) UnmarshalYAML(value *yaml.Node) error {
	s.explicit = true
	switch value.Kind {
	case yaml.ScalarNode:
		if value.Value == "" || strings.EqualFold(value.Value, "all") {
			s.All = true
			s.Keys = nil
			return nil
		}
		s.All = false
		s.Keys = []string{value.Value}
		return nil
	case yaml.SequenceNode:
		var keys []string
		if err := value.Decode(&keys); err != nil {
			return err
		}
		s.All = false
		s.Keys = keys
		return nil
	default:
		return fmt.Errorf("scope must be 'all' or a list of virtual key names")
	}
}

func (s Scope) Matches(virtualKeyID string) bool {
	if s.All {
		return true
	}
	for _, k := range s.Keys {
		if k == virtualKeyID {
			return true
		}
	}
	return false
}

type VirtualProvider struct {
	// Dialects is the default `dialects` for this provider's models (see
	// VirtualModel.Dialects).
	Dialects []string                 `yaml:"dialects"`
	Models   map[string]*VirtualModel `yaml:"models"`
}

type VirtualModel struct {
	Type string `yaml:"type"` // "simple" | "complex"
	// Dialects narrows the client dialects this virtual model serves to the ones it is
	// meant for: any of `openai`, `anthropic` and `typesafe` (POST /v1/systemone). A
	// request in another dialect is refused with a dialect mismatch. Left out, the
	// virtual provider's `dialects` applies, and failing that the model serves every
	// dialect all its targets can serve (a chat target serves all three, a TypeSafe
	// target typesafe only). Declaring a dialect a target cannot serve is an error. Use
	// Config.VirtualModelDialects for the effective list.
	Dialects          []string `yaml:"dialects"`
	ResponseModelMode string   `yaml:"response_model_mode"`
	// CapabilitiesFrom designates the target whose capabilities this virtual
	// model inherits for /v1/models and dashboard reporting (advisory metadata
	// only — routing always capability-checks each concrete target fail-open,
	// never the virtual model).
	//
	// For simple models, unset defaults to route.target, and an explicit value
	// accepts a canonical "<provider>/<model>" reference (real or virtual).
	// For complex models, inheritance is opt-in (unset inherits nothing, so YAML
	// class order never silently changes advertised limits); an explicit value
	// accepts a class name, "catch_all", or a canonical "<provider>/<model>"
	// reference (real or virtual).
	CapabilitiesFrom string `yaml:"capabilities_from"`
	// Capabilities optionally defines or overrides individual capability fields
	// on top of the inherited target's capabilities (non-nil fields win,
	// attributed to model_config provenance).
	Capabilities *Capabilities `yaml:"capabilities"`
	// ContextManagement overrides the inherited tool-result clearing emulation
	// opt-in for this virtual model (WI-16).
	ContextManagement *ContextManagementCfg `yaml:"context_management,omitempty"`
	Route             *RouteSpec            `yaml:"route"`
	Classifier        *RouteSpec            `yaml:"classifier"`
	CatchAll          *RouteSpec            `yaml:"catch_all"`
	Classes           []ClassConfig         `yaml:"classes"`
}

// ResolveCapabilitiesTarget returns the immediate canonical `<provider>/<model>`
// target from which vm inherits capabilities, or "" when vm does not inherit
// from a target.
//
// Resolution rules:
//   - Simple model with CapabilitiesFrom empty: route.target.
//   - Complex model with CapabilitiesFrom empty: "" (explicit opt-in required;
//     classes[0] is never implicitly selected).
//   - Complex model with CapabilitiesFrom set: "catch_all" resolves to
//     catch_all.target, and a matching class name resolves to that class's
//     route.target.
//   - Otherwise CapabilitiesFrom is a canonical `<provider>/<model>` reference
//     (real or virtual). Because class names cannot contain '/' and "catch_all"
//     is reserved, selectors and canonical refs are unambiguous.
func (vm *VirtualModel) ResolveCapabilitiesTarget() string {
	if vm == nil {
		return ""
	}
	if vm.CapabilitiesFrom == "" {
		if vm.Type == "simple" && vm.Route != nil {
			return vm.Route.Target
		}
		return ""
	}
	if vm.Type == "complex" {
		if vm.CapabilitiesFrom == "catch_all" {
			if vm.CatchAll != nil {
				return vm.CatchAll.Target
			}
			return ""
		}
		for _, cls := range vm.Classes {
			if cls.Name == vm.CapabilitiesFrom {
				if cls.Route != nil {
					return cls.Route.Target
				}
				return ""
			}
		}
	}
	return vm.CapabilitiesFrom
}

type RouteSpec struct {
	Target        string           `yaml:"target"`
	Fallbacks     []FallbackTarget `yaml:"fallbacks"`
	LocalFallback string           `yaml:"local_fallback"`
}

type FallbackTarget struct {
	Target string `yaml:"target"`
	Weight int    `yaml:"weight"`
}

type ClassConfig struct {
	Name     string     `yaml:"name"`
	Signals  []string   `yaml:"signals"`
	Examples []string   `yaml:"examples"`
	Route    *RouteSpec `yaml:"route"`
	// ContextManagement overrides the inherited tool-result clearing emulation
	// opt-in for the routes this class resolves to (WI-16).
	ContextManagement *ContextManagementCfg `yaml:"context_management,omitempty"`
}

// Duration wraps time.Duration for clean YAML decoding (e.g. "30s", "5m").
type Duration struct {
	time.Duration
}

func (d *Duration) UnmarshalYAML(value *yaml.Node) error {
	if value.Kind != yaml.ScalarNode {
		return fmt.Errorf("duration must be a string (e.g. '30s')")
	}
	if value.Value == "" {
		d.Duration = 0
		return nil
	}
	parsed, err := time.ParseDuration(value.Value)
	if err != nil {
		return fmt.Errorf("invalid duration %q: %w", value.Value, err)
	}
	d.Duration = parsed
	return nil
}

// ModelRef represents a canonical <provider>/<model> reference.
type ModelRef struct {
	Provider string
	Model    string
}

func (r ModelRef) String() string {
	return r.Provider + "/" + r.Model
}

var providerIDPattern = regexp.MustCompile(`^[a-zA-Z0-9._\[\]-]+$`)

// ParseModelRef splits a canonical `<provider>/<upstream_id>` string on the FIRST '/'.
// Multi-slash upstream IDs (e.g. "openrouter/qwen/qwen3.8-27b") are preserved intact.
func ParseModelRef(raw string) (ModelRef, error) {
	idx := strings.IndexByte(raw, '/')
	if idx <= 0 || idx == len(raw)-1 {
		return ModelRef{}, fmt.Errorf("invalid model reference %q: expected <provider>/<model>", raw)
	}
	provider := raw[:idx]
	model := raw[idx+1:]
	if !providerIDPattern.MatchString(provider) {
		return ModelRef{}, fmt.Errorf("invalid provider ID %q in %q", provider, raw)
	}
	return ModelRef{Provider: provider, Model: model}, nil
}

var ErrUnknownModifier = errors.New("unknown privacy/routing modifier")

// ParseRequestedModel extracts right-hand routing modifiers from the explicit
// modifier allowlist (currently `:local-only`) while preserving real model tags
// like `ollama/llama3:8b` or `prov/model:local`.
//
// Callers MUST pair this with HasTrailingColonSuffix against the known model
// catalog/virtual registry so that any unrecognized `:suffix` on an unknown model
// (e.g. `virtual/coder:local-onyl` or `virtual/coder:local-only:`) fails closed
// with ErrUnknownModifier rather than falling through to routing.catch_all.
func ParseRequestedModel(raw string) (base string, localOnly bool, err error) {
	b, l, _, e := ParseRequestedModelModifiers(raw)
	return b, l, e
}

// ParseRequestedModelModifiers parses the requested model plus its trailing
// `:` modifiers. Recognized modifiers: `:local-only` and `:clear-stale` (the
// client-side context-management modifier, which moves a route's
// context_management mode allow → on and can never move off → on; see
// ResolveContextManagement). Modifiers may combine in either order
// (`vm:local-only:clear-stale`).
func ParseRequestedModelModifiers(raw string) (base string, localOnly, clearStale bool, err error) {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" {
		return "", false, false, fmt.Errorf("model name must not be empty")
	}
	for {
		switch {
		case strings.HasSuffix(trimmed, ":local-only"):
			trimmed = strings.TrimSuffix(trimmed, ":local-only")
			localOnly = true
		case strings.HasSuffix(trimmed, ":clear-stale"):
			trimmed = strings.TrimSuffix(trimmed, ":clear-stale")
			clearStale = true
		default:
			base = trimmed
			if base == "" {
				return "", false, false, fmt.Errorf("model name missing before modifier")
			}
			return base, localOnly, clearStale, nil
		}
	}
}

// HasTrailingColonSuffix reports whether modelName contains a ':' in its model
// segment (after the first '/', or anywhere if there is no '/'). Used to fail
// closed on typo'd modifiers when the full string is not a known model.
func HasTrailingColonSuffix(modelName string) (suffix string, ok bool) {
	segment := modelName
	if idx := strings.IndexByte(modelName, '/'); idx >= 0 {
		segment = modelName[idx+1:]
	}
	colonIdx := strings.LastIndexByte(segment, ':')
	if colonIdx < 0 {
		return "", false
	}
	return segment[colonIdx:], true
}

// ReferencedRealModels returns all real `<provider>/<model>` targets referenced
// anywhere in routing rules or virtual models so they can be auto-enrolled in health checks.
func (c *Config) ReferencedRealModels() []ModelRef {
	seen := make(map[string]struct{})
	var out []ModelRef

	add := func(raw string) {
		if raw == "" {
			return
		}
		ref, err := ParseModelRef(raw)
		if err != nil {
			return
		}
		if _, isReal := c.Providers[ref.Provider]; !isReal {
			return
		}
		key := ref.String()
		if _, ok := seen[key]; !ok {
			seen[key] = struct{}{}
			out = append(out, ref)
		}
	}

	addRoute := func(r *RouteSpec) {
		if r == nil {
			return
		}
		add(r.Target)
		add(r.LocalFallback)
		for _, fb := range r.Fallbacks {
			add(fb.Target)
		}
	}

	for _, rule := range c.Routing.Rules {
		add(rule.Target)
	}
	add(c.Routing.CatchAll)

	for _, vp := range c.VirtualProviders {
		if vp == nil {
			continue
		}
		for _, vm := range vp.Models {
			if vm == nil {
				continue
			}
			addRoute(vm.Route)
			addRoute(vm.Classifier)
			addRoute(vm.CatchAll)
			for _, cls := range vm.Classes {
				addRoute(cls.Route)
			}
		}
	}

	return out
}

// PrimaryDialect returns the provider's primary wire dialect (the first entry of Endpoint.Dialects),
// or "" when Dialects is empty. The primary dialect is used for discovery, health checks,
// classifier calls, and as the target of cross-dialect translation.
func (p *ProviderConfig) PrimaryDialect() string {
	if p == nil || len(p.Endpoint.Dialects) == 0 {
		return ""
	}
	return p.Endpoint.Dialects[0]
}

// Speaks reports whether the provider natively serves the given wire dialect. The
// declared dialects list is the only source of truth (Validate guarantees it is
// non-empty), so an unlisted dialect is refused.
func (p *ProviderConfig) Speaks(dialect string) bool {
	if p == nil {
		return false
	}
	for _, d := range p.Endpoint.Dialects {
		if d == dialect {
			return true
		}
	}
	return false
}

// DialectTypeSafe is TypeSafe's wire format: GET /v1/models listing {models:[{name}]} and
// POST /v1/systemone, which answers named questions about a piece of content. It is not a
// chat API, so the router never sends an OpenAI or Anthropic request to a provider of this
// dialect. marv uses it for classification, serves POST /v1/systemone as passthrough to
// providers of this dialect, and translates such a request for a chat model (one way:
// see internal/dialect).
const DialectTypeSafe = "typesafe"

// Supported inference server engines for engine-specific metadata/capacity probes.
const (
	// EngineLlamaCpp is the canonical engine string for llama.cpp. The legacy
	// spelling "llamacpp" is still accepted: load normalizes it to this value.
	EngineLlamaCpp = "llama.cpp"
	// EngineLlamaCppLegacy is the pre-canonical engine spelling, accepted for
	// backwards compatibility and normalized to EngineLlamaCpp at load.
	EngineLlamaCppLegacy = "llamacpp"
	EngineVLLM           = "vllm"
	// EngineOllaya is Ollaya, a self-hosted server for decision models that speaks the
	// TypeSafe wire (/v1/systemone, /v1/models) and reports queue depth on /metrics.
	EngineOllaya = "ollaya"
	// EngineGemini is the Gemini API's OpenAI-compatibility layer
	// (generativelanguage.googleapis.com/v1beta/openai). See ProviderEndpoint.Engine.
	EngineGemini = "gemini"
)

// GeminiAPIHost is the Gemini API's host; a base_url on it implies EngineGemini.
// GeminiDefaultBaseURL is where its OpenAI-compatibility layer is served.
const (
	GeminiAPIHost        = "generativelanguage.googleapis.com"
	GeminiDefaultBaseURL = "https://" + GeminiAPIHost + "/v1beta/openai"
)

// CerebrasAPIHost is the Cerebras inference API's host. A provider whose
// normalized base_url is on it also gets Cerebras's public model-metadata
// endpoint (/public/v1/models) merged into discovery (see
// internal/catalog/cerebras.go); a Cerebras reached through a gateway does
// not, because the gateway does not serve that path.
const CerebrasAPIHost = "api.cerebras.ai"

// providerDefaults are the base URLs that follow from a provider's name. Every
// entry is a first-party hosted API marv can reach with just a key and a wire
// dialect; anything else requires an explicit endpoint.base_url. Names are
// matched exactly (before the usual lower-casing/trimming of declarations, the
// map key is used as written).
type providerDefault struct {
	baseURL  string
	dialects []string // nil means the generic [openai] default
	// dialectBaseURLs gives the base URL for a non-primary dialect the provider
	// serves natively under a different URL prefix (nil = none). applyDefaults
	// injects an entry only when the operator left dialect_base_urls for that
	// dialect unset, the dialect is in the effective dialects list, and the
	// effective normalized base_url equals baseURL — a base_url other than the
	// cloud default (a gateway, say) keeps every dialect on that gateway.
	// Compared against NormalizeBaseURL(baseURL), so table entries may be
	// written non-canonically without silently disabling the injection.
	dialectBaseURLs map[string]string
	// defaultContextEditing is the context_editing strategy set the provider
	// serves natively (issue #152). applyDefaults injects it into
	// default_capabilities only while the operator left context_editing
	// unstated (a stated value, including a stated-empty list, wins), and
	// runtime discovery and per-model config still outrank it. Only the
	// provider named anthropic has it today; every other provider stays
	// unset (unknown).
	defaultContextEditing []string
}

var providerDefaults = map[string]providerDefault{
	"anthropic": {
		baseURL:               "https://api.anthropic.com",
		dialects:              []string{"anthropic"},
		defaultContextEditing: []string{ContextEditingClearToolUses, ContextEditingClearThinking, ContextEditingCompact},
	},
	"openai":     {baseURL: "https://api.openai.com"},
	"openrouter": {baseURL: "https://openrouter.ai/api"},
	"google":     {baseURL: GeminiDefaultBaseURL},
	"typesafe":   {baseURL: "https://api.typesafe.ai", dialects: []string{DialectTypeSafe}},
	// OpenAI-compatible hosts, bearer auth; /v1/models discovery where the vendor
	// serves one in a shape marv parses (data envelope or bare array; Mistral
	// serves the bare array, #108; Fireworks serves an undocumented-but-real
	// list that parses).
	"xai":     {baseURL: "https://api.x.ai"},
	"groq":    {baseURL: "https://api.groq.com/openai"},
	"mistral": {baseURL: "https://api.mistral.ai"},
	// DeepSeek serves the Anthropic Messages API under an /anthropic prefix
	// (probe-verified 2026-12-13), so its anthropic dialect gets its own base.
	"deepseek": {
		baseURL:         "https://api.deepseek.com",
		dialects:        []string{"openai", "anthropic"},
		dialectBaseURLs: map[string]string{"anthropic": "https://api.deepseek.com/anthropic"},
	},
	"cerebras": {baseURL: "https://" + CerebrasAPIHost},
	"together": {baseURL: "https://api.together.xyz"},
	// Fireworks serves Anthropic Messages at the same base as its OpenAI
	// endpoint (probe-verified 2026-12-13), so it has no dialect_base_urls entry:
	// BaseURLFor("anthropic") stays equal to BaseURLFor("openai").
	"fireworks": {
		baseURL:  "https://api.fireworks.ai/inference",
		dialects: []string{"openai", "anthropic"},
	},
}

// Upstream auth header styles accepted in dialect_auth.
const (
	AuthStyleBearer  = "bearer"
	AuthStyleXAPIKey = "x-api-key"
	AuthStyleBoth    = "both"
)

// AuthStyleFor returns how the provider key is presented when speaking the given
// dialect: an explicit dialect_auth entry, otherwise the inferred default (OpenAI
// wire: bearer; Anthropic wire: x-api-key, plus a bearer token when the provider's
// primary dialect is not Anthropic).
func (p *ProviderConfig) AuthStyleFor(dialect string) string {
	if p != nil {
		if style, ok := p.Endpoint.DialectAuth[dialect]; ok && style != "" {
			return style
		}
	}
	if dialect != "anthropic" {
		return AuthStyleBearer
	}
	if p != nil && p.PrimaryDialect() != "anthropic" {
		return AuthStyleBoth
	}
	return AuthStyleXAPIKey
}

// BaseURLFor returns the base URL to use when speaking the given dialect to the provider.
func (p *ProviderConfig) BaseURLFor(dialect string) string {
	if p == nil {
		return ""
	}
	if u, ok := p.Endpoint.DialectBaseURLs[dialect]; ok && u != "" {
		return u
	}
	return p.Endpoint.BaseURL
}
