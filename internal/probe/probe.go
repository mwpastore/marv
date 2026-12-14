// Package probe finds out what a served chat model can do by asking its server:
// a few small real requests per capability, sent straight to the upstream on the
// provider's primary wire — OpenAI chat completions, or the Anthropic Messages
// API for an Anthropic-dialect provider — never through routing. It covers the attributes that
// zero-cost discovery cannot read (tools, structured outputs, reasoning as served,
// accepted thinking levels, request forms, the Responses API and output caps) and
// turns what it saw into per-model capability overrides.
//
// Only evidence that cannot mislead becomes a value: a capability shown working,
// or a request refused because of the capability under test. Anything else stays
// unknown, because a known false prunes a target and unknown fails open.
package probe

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"regexp"
	"slices"
	"strings"
	"time"

	"github.com/mwpastore/marv/internal/catalog"
	"github.com/mwpastore/marv/internal/config"
	"github.com/mwpastore/marv/internal/dialect"
	"github.com/mwpastore/marv/internal/thinking"
)

// DefaultTimeout bounds one probe request: a reasoning model on a busy local
// server can take minutes for even a short answer.
const DefaultTimeout = 3 * time.Minute

const (
	maxBody = 1 << 20
	// hugeMaxTokens is far above any real output limit, so a server that takes
	// it has no cap of its own.
	hugeMaxTokens = 100_000_000
	// contextSlack absorbs the gap between a server's context arithmetic and the
	// prompt_tokens it reports, when telling a context bound from an output cap.
	contextSlack = 16
)

var redWord = regexp.MustCompile(`(?i)\bred\b`)

// 8x8 solid red PNG.
const redPNG = "iVBORw0KGgoAAAANSUhEUgAAAAgAAAAICAIAAABLbSncAAAAEklEQVR4nGP4z8CAFWEXHbQSACj/P8Fu7N9hAAAAAElFTkSuQmCC"

// anthropicVersion is the protocol version marv sends on the Anthropic wire;
// the proxy and the catalog's model listing send the same one.
const anthropicVersion = "2023-06-01"

var (
	weatherTool = []any{map[string]any{"type": "function", "function": map[string]any{
		"name": "get_weather", "description": "Get weather for a city",
		"parameters": map[string]any{"type": "object", "properties": map[string]any{"city": map[string]any{"type": "string"}}, "required": []string{"city"}},
	}}}
	colorSchema = map[string]any{"type": "json_schema", "json_schema": map[string]any{"name": "answer", "strict": true, "schema": map[string]any{
		"type": "object", "properties": map[string]any{"color": map[string]any{"type": "string", "enum": []string{"red", "green", "blue"}}},
		"required": []string{"color"}, "additionalProperties": false,
	}}}
	okMessages = []any{map[string]any{"role": "user", "content": "Say ok."}}
)

// ErrNotInCatalog is returned by Targets for a model the catalog does not list.
var ErrNotInCatalog = errors.New("not in the catalog")

// Check is one probed attribute: what the server did, and the value it supports.
type Check struct {
	Field string `json:"field"`
	// Value is the capability value the evidence supports; nil leaves it unknown.
	Value any `json:"value,omitempty"`
	// Observed says what the server did, briefly.
	Observed string `json:"observed"`
	// Unknown marks evidence that settles nothing: no value, and none ruled out.
	// A nil Value without it means nothing needs declaring.
	Unknown bool `json:"unknown,omitempty"`
}

// Change is one field the probe would set in the model's capabilities block.
type Change struct {
	Field string `json:"field"`
	// Current is the resolved value now (nil when unknown) and Source the layer
	// that set it: embedded_table, provider_default, discovery, model_config or
	// learned (request-time proof).
	Current any    `json:"current,omitempty"`
	Source  string `json:"source,omitempty"`
	Value   any    `json:"value"`
	// Prunes says what the new value newly rejects, when it can reject anything.
	Prunes string `json:"prunes,omitempty"`
}

// Report is the outcome of probing one model.
type Report struct {
	Model      string  `json:"model"` // canonical <provider>/<name>
	Provider   string  `json:"provider"`
	Name       string  `json:"name"` // the key under providers.<p>.models
	UpstreamID string  `json:"upstream_id"`
	Error      string  `json:"error,omitempty"`
	Checks     []Check `json:"checks,omitempty"`
	// Changes are the fields to declare: observed values that differ from the
	// resolved ones, never over a discovered value.
	Changes []Change `json:"changes,omitempty"`
	// Suggested is Changes as a capabilities block, ready for the config.
	Suggested *config.Capabilities `json:"suggested,omitempty"`
	// Notes are observations that set nothing but are worth a look.
	Notes []string `json:"notes,omitempty"`
}

// Prober sends capability probes to the models in a catalog.
type Prober struct {
	cat     *catalog.Catalog
	cfg     *config.Config
	client  *http.Client
	timeout time.Duration
}

// New returns a Prober over cat. timeout bounds each request (DefaultTimeout when <= 0).
func New(cfg *config.Config, cat *catalog.Catalog, timeout time.Duration) *Prober {
	if timeout <= 0 {
		timeout = DefaultTimeout
	}
	dial := cfg.Server.Timeouts.Dial.Duration
	if dial <= 0 {
		dial = 10 * time.Second
	}
	return &Prober{
		cat: cat,
		cfg: cfg,
		client: &http.Client{
			// Finite, so a Prober that outlives its probes in a long-running server
			// does not hold keep-alive sockets open; Close releases them at once.
			Transport: &http.Transport{DialContext: (&net.Dialer{Timeout: dial}).DialContext, IdleConnTimeout: 90 * time.Second},
			// A redirect could carry a local model's prompt off the LAN.
			CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse },
		},
		timeout: timeout,
	}
}

// Close releases the Prober's idle upstream connections.
func (p *Prober) Close() {
	p.client.CloseIdleConnections()
}

// Probeable reports why a provider cannot be probed, or "" when it can. Probes
// speak the provider's primary wire — the OpenAI wire, or the Anthropic Messages
// wire for an Anthropic-dialect provider — and the request forms they find
// describe translation into the primary dialect, so that dialect must be one of
// the two marv can send.
func Probeable(p *config.ProviderConfig) string {
	if p == nil {
		return "unknown provider"
	}
	switch p.PrimaryDialect() {
	case "openai", "anthropic":
		return ""
	}
	return fmt.Sprintf("primary dialect is %q; probes speak the openai or anthropic wire", p.PrimaryDialect())
}

// DefaultTarget reports whether a provider is probed when no model is named: the
// llama.cpp and vLLM servers, whose capabilities discovery mostly cannot read.
// A hosted provider publishes its own model list, and probing it costs money.
func DefaultTarget(p *config.ProviderConfig) bool {
	return Probeable(p) == "" && (p.Endpoint.Engine == config.EngineLlamaCpp || p.Endpoint.Engine == config.EngineVLLM)
}

// Targets resolves canonical model IDs to catalog entries, or with no IDs
// returns every real model on a DefaultTarget provider.
func (p *Prober) Targets(ids []string) ([]*catalog.ModelEntry, error) {
	if len(ids) == 0 {
		var out []*catalog.ModelEntry
		for _, e := range p.cat.ListAll() {
			if !e.Virtual && DefaultTarget(p.cfg.Providers[e.Provider]) {
				out = append(out, e)
			}
		}
		return out, nil
	}
	out := make([]*catalog.ModelEntry, 0, len(ids))
	seen := map[string]bool{}
	for _, id := range ids {
		// A model named twice would be a duplicate key in the fragment.
		if seen[id] {
			continue
		}
		seen[id] = true
		e, ok := p.cat.Get(id)
		if !ok {
			return nil, fmt.Errorf("%s: %w (name it as <provider>/<model>, as /v1/models lists it)", id, ErrNotInCatalog)
		}
		if e.Virtual {
			return nil, fmt.Errorf("%s: a virtual model has no server to probe; probe its target", id)
		}
		if why := Probeable(p.cfg.Providers[e.Provider]); why != "" {
			return nil, fmt.Errorf("%s: cannot probe provider %s: %s", id, e.Provider, why)
		}
		out = append(out, e)
	}
	return out, nil
}

// Probe probes one model. It never returns nil; a probe that could not run says
// so in Report.Error.
func (p *Prober) Probe(ctx context.Context, e *catalog.ModelEntry) *Report {
	r := &Report{Model: e.ID, Provider: e.Provider, Name: strings.TrimPrefix(e.ID, e.Provider+"/"), UpstreamID: e.UpstreamID}
	pc := p.cfg.Providers[e.Provider]
	if why := Probeable(pc); why != "" {
		r.Error = why
		return r
	}
	if e.Status != catalog.StatusHealthy {
		r.Error = fmt.Sprintf("model is %s: %s", e.Status, e.StatusReason)
		return r
	}
	wire := pc.PrimaryDialect()
	s := &session{p: p, pc: pc, key: p.cat.SelectKey(e.Provider), base: strings.TrimRight(pc.BaseURLFor(wire), "/"), model: e.UpstreamID, budget: 2048, wire: wire}
	var obs *observations
	if wire == "anthropic" {
		obs = s.runAnthropic(ctx, e)
	} else {
		obs = s.run(ctx, e)
	}
	r.Checks = obs.checks
	r.Notes = obs.notes
	if obs.err != "" {
		r.Error = obs.err
		return r
	}
	// Checks cut short read as unknown, so a partial report would look complete.
	if err := ctx.Err(); err != nil {
		r.Error = "interrupted: " + err.Error()
		return r
	}
	r.Changes, r.Suggested = diff(e, obs.caps, &r.Notes)
	return r
}

type session struct {
	p    *Prober
	pc   *config.ProviderConfig
	key  string
	base string
	// wire is the primary dialect the session speaks: openai or anthropic.
	wire  string
	model string
	// field is the output-limit field the server takes, and budget the largest
	// output any request asks for.
	field  string
	budget int
}

type observations struct {
	caps   *config.Capabilities
	checks []Check
	notes  []string
	err    string
}

func (o *observations) check(field string, value any, observed string, args ...any) {
	o.checks = append(o.checks, Check{Field: field, Value: value, Observed: fmt.Sprintf(observed, args...)})
}

func (o *observations) unknown(field string, observed string, args ...any) {
	o.checks = append(o.checks, Check{Field: field, Observed: fmt.Sprintf(observed, args...), Unknown: true})
}

func (s *session) run(ctx context.Context, e *catalog.ModelEntry) *observations {
	o := &observations{caps: &config.Capabilities{}}
	known := func(f string) *config.CapabilitySource { return e.CapSources.Source(f) }

	// The baseline must answer, so that a refusal below is the capability under
	// test rather than a wrong model name or a down server. It also settles which
	// output-limit field every later request carries: reasoning-model APIs refuse
	// max_tokens outright.
	s.field = config.OutputLimitMaxTokens
	st, base, err := s.chat(ctx, s.with(64, map[string]any{"messages": okMessages}))
	if isRefusal(st) {
		s.field = config.OutputLimitMaxCompletionTokens
		if st2, base2, err2 := s.chat(ctx, s.with(64, map[string]any{"messages": okMessages})); st2 == http.StatusOK {
			st, base, err = st2, base2, err2
			o.notes = append(o.notes, "max_tokens refused; probed with max_completion_tokens")
		}
	}
	if st != http.StatusOK {
		o.err = "baseline chat request failed: " + describe(st, base, err)
		return o
	}
	promptTokens := usage(base, "prompt_tokens")

	// First, so that no later check asks for more output than the server takes: a
	// refused oversized budget would read as a refused capability.
	if largest := s.probeOutputCap(ctx, e, promptTokens, o); largest > 0 && largest < s.budget {
		s.budget = largest
	}

	// tools
	st, body, err := s.chat(ctx, s.with(1024, map[string]any{"tools": weatherTool,
		"messages": []any{map[string]any{"role": "user", "content": "What is the weather in Paris? Use the tool."}}}))
	switch {
	case st == http.StatusOK && len(toolCalls(body)) > 0:
		o.caps.Tools = ptr(true)
		o.check("tools", true, "called %s", strings.Join(toolCalls(body), ", "))
	case isRefusal(st):
		o.caps.Tools = ptr(false)
		o.check("tools", false, "refused: %s", describe(st, body, err))
	case st == http.StatusOK:
		o.unknown("tools", "answered without calling the tool")
	default:
		o.unknown("tools", "%s", describe(st, body, err))
	}

	// structured_outputs: a server that enforces a schema always conforms, so a
	// complete non-conforming answer shows it does not.
	st, body, err = s.chat(ctx, s.with(1024, map[string]any{"response_format": colorSchema,
		"messages": []any{map[string]any{"role": "user", "content": "Pick the color of grass."}}}))
	switch content, finish := message(body, "content"), finishReason(body); {
	case st == http.StatusOK && conformsToColor(content):
		o.caps.StructuredOutputs = ptr(true)
		o.check("structured_outputs", true, "conformed: %s", clip(content, 60))
	case st == http.StatusOK && finish == "length":
		o.unknown("structured_outputs", "ran out of tokens before answering")
	case st == http.StatusOK:
		o.caps.StructuredOutputs = ptr(false)
		o.check("structured_outputs", false, "did not conform: %q", clip(content, 60))
	case isRefusal(st):
		o.caps.StructuredOutputs = ptr(false)
		o.check("structured_outputs", false, "refused: %s", describe(st, body, err))
	default:
		o.unknown("structured_outputs", "%s", describe(st, body, err))
	}

	// vision, unless discovery already reads it
	if src := known("vision"); src != nil && src.Kind == config.SourceDiscovery {
		o.check("vision", nil, "discovered; not probed")
	} else {
		st, body, err = s.chat(ctx, s.with(1024, map[string]any{"messages": []any{map[string]any{"role": "user", "content": []any{
			map[string]any{"type": "text", "text": "What single color fills this image? One word."},
			map[string]any{"type": "image_url", "image_url": map[string]any{"url": "data:image/png;base64," + redPNG}},
		}}}}))
		switch content := message(body, "content"); {
		// A whole word: a server that drops the image gets answers like "no image was shared".
		case st == http.StatusOK && redWord.MatchString(content):
			o.caps.Vision = ptr(true)
			o.check("vision", true, "saw red")
		case isRefusal(st):
			o.caps.Vision = ptr(false)
			o.check("vision", false, "refused: %s", describe(st, body, err))
		case st == http.StatusOK:
			o.unknown("vision", "answered %q", clip(content, 40))
		default:
			o.unknown("vision", "%s", describe(st, body, err))
		}
	}

	s.probeReasoning(ctx, o)
	if o.caps.Reasoning == nil || *o.caps.Reasoning {
		s.probeLevels(ctx, o)
	}

	// output_limit_field: which field caps a one-token answer.
	honoured := map[string]bool{}
	for _, f := range []string{config.OutputLimitMaxTokens, config.OutputLimitMaxCompletionTokens} {
		st, body, _ = s.chat(ctx, map[string]any{f: 1, "messages": []any{map[string]any{"role": "user", "content": "Count to ten."}}})
		honoured[f] = st == http.StatusOK && usage(body, "completion_tokens") == 1
	}
	// The baseline is the rule marv will actually send, which follows the known_as
	// hint when the entry carries one (mirroring dialect.identityFor).
	rule := config.OutputLimitMaxTokens
	if dialect.UsesMaxCompletionTokens(ruleName(e)) {
		rule = config.OutputLimitMaxCompletionTokens
	}
	cur := ""
	if e.Capabilities != nil {
		cur = e.Capabilities.OutputLimitField
	}
	switch {
	case honoured[config.OutputLimitMaxTokens] && honoured[config.OutputLimitMaxCompletionTokens]:
		o.check("output_limit_field", nil, "both fields honoured")
	case honoured[config.OutputLimitMaxTokens] || honoured[config.OutputLimitMaxCompletionTokens]:
		f := config.OutputLimitMaxTokens
		if honoured[config.OutputLimitMaxCompletionTokens] {
			f = config.OutputLimitMaxCompletionTokens
		}
		switch {
		case f != rule:
			o.caps.OutputLimitField = f
			o.check("output_limit_field", f, "only %s honoured; the name rule would send %s", f, rule)
		case cur != "" && cur != f:
			// The name rule is right, but a declared value overrides it.
			o.caps.OutputLimitField = f
			o.check("output_limit_field", f, "only %s honoured; %s is declared", f, cur)
		default:
			o.check("output_limit_field", nil, "only %s honoured, as the name rule assumes", f)
		}
	default:
		o.unknown("output_limit_field", "neither field capped a one-token answer")
	}

	// sampling_params: unset passes them to an OpenAI upstream, so only a refusal,
	// or a declared false the server contradicts, is worth a value.
	st, body, err = s.chat(ctx, s.with(16, map[string]any{"messages": okMessages, "temperature": 0.2, "top_p": 0.9}))
	switch {
	case st == http.StatusOK && e.Capabilities != nil && e.Capabilities.SamplingParams != nil && !*e.Capabilities.SamplingParams:
		o.caps.SamplingParams = ptr(true)
		o.check("sampling_params", true, "accepted temperature and top_p, though declared false")
	case st == http.StatusOK:
		o.check("sampling_params", nil, "accepted temperature and top_p")
	case isRefusal(st):
		o.caps.SamplingParams = ptr(false)
		o.check("sampling_params", false, "refused: %s", describe(st, body, err))
	default:
		o.unknown("sampling_params", "%s", describe(st, body, err))
	}

	s.probeResponses(ctx, o)
	return o
}

// probeReasoning finds whether the model reasons as served: a template that can
// reason on a server started without it does not.
func (s *session) probeReasoning(ctx context.Context, o *observations) {
	saw, inline, answered := false, false, 0
	for _, extra := range []map[string]any{{}, {"reasoning_effort": "high"}} {
		req := s.with(2048, map[string]any{"messages": []any{map[string]any{"role": "user",
			"content": "A bat and ball cost 1.10 total; the bat costs 1.00 more than the ball. Ball price?"}}})
		for k, v := range extra {
			req[k] = v
		}
		st, body, _ := s.chat(ctx, req)
		if st != http.StatusOK {
			continue
		}
		answered++
		// OpenAI's reasoning models return no reasoning text, only its token count.
		if message(body, "reasoning_content") != "" || message(body, "reasoning") != "" || reasoningTokens(body) > 0 {
			saw = true
		}
		// A template that opens <think> itself leaves only the closing tag in the content.
		content := message(body, "content")
		inline = inline || strings.Contains(content, "<think>") || strings.Contains(content, "</think>")
	}
	switch {
	case saw:
		o.caps.Reasoning = ptr(true)
		o.check("reasoning", true, "returned reasoning")
	case inline:
		// The server reasons but does not separate it (no reasoning parser).
		o.unknown("reasoning", "reasoning returned inline in content, not as a field")
	case answered == 2:
		o.caps.Reasoning = ptr(false)
		o.check("reasoning", false, "no reasoning returned, by default or at effort high")
	default:
		o.unknown("reasoning", "a reasoning request failed")
	}
}

// probeLevels finds the thinking levels the server validates. Only a server that
// refuses a made-up level checks any, so that goes first; accepting is decided
// before generation, so these stream and hang up.
func (s *session) probeLevels(ctx context.Context, o *observations) {
	chat := s.base + "/v1/chat/completions"
	req := func(level string) map[string]any {
		return s.with(16, map[string]any{"messages": okMessages, "reasoning_effort": level})
	}
	st, body, err := s.accepts(ctx, chat, req("bogus"))
	switch {
	case st == http.StatusOK:
		o.unknown("thinking_levels", "accepts a made-up level, so it validates none")
		return
	case !isRefusal(st):
		o.unknown("thinking_levels", "made-up level: %s", describe(st, body, err))
		return
	}
	var accepted []string
	for _, lv := range thinking.Scale[1:] {
		st, body, err := s.accepts(ctx, chat, req(lv))
		switch {
		case st == http.StatusOK:
			accepted = append(accepted, lv)
		case !isRefusal(st):
			// A level lost to a transient error would shrink the set.
			o.unknown("thinking_levels", "%s: %s", lv, describe(st, body, err))
			return
		}
	}
	if len(accepted) == 0 {
		o.unknown("thinking_levels", "refused every level")
		return
	}
	o.caps.ThinkingLevels = &accepted
	o.check("thinking_levels", accepted, "accepted %s; refused a made-up level", strings.Join(accepted, ","))
}

// probeResponses finds whether the model is served on /v1/responses. hosted_tools
// is never set: it is a closed list, so one tool working or refused says nothing
// about the others it would admit or prune.
func (s *session) probeResponses(ctx context.Context, o *observations) {
	url := s.base + "/v1/responses"
	st, body, err := s.respond(ctx, url, map[string]any{"input": "Say ok.", "max_output_tokens": min(64, s.budget)})
	switch {
	case st == http.StatusOK:
		o.caps.ResponsesAPI = ptr(true)
		o.check("responses_api", true, "answered")
	case st == http.StatusNotFound || st == http.StatusMethodNotAllowed:
		o.caps.ResponsesAPI = ptr(false)
		o.check("responses_api", false, "HTTP %d", st)
		return
	default:
		o.unknown("responses_api", "%s", describe(st, body, err))
		return
	}

	st, body, err = s.respond(ctx, url, map[string]any{"input": "Search the web for today's date.", "max_output_tokens": s.budget,
		"tools": []any{map[string]any{"type": "web_search"}}})
	switch {
	case st == http.StatusOK && slices.Contains(outputTypes(body), "web_search_call"):
		o.unknown("hosted_tools", "ran web_search; the others are untested")
	case isRefusal(st):
		o.unknown("hosted_tools", "refused web_search (%s); the others are untested", describe(st, body, err))
	case st == http.StatusOK:
		o.unknown("hosted_tools", "accepted web_search and never called it")
	default:
		o.unknown("hosted_tools", "%s", describe(st, body, err))
	}
}

// ruleName is the model the name-based request-form rules see: the known_as
// hint when the entry carries one, else the upstream ID (mirroring
// dialect.identityFor).
func ruleName(e *catalog.ModelEntry) string {
	if e.KnownAs != "" {
		return e.KnownAs
	}
	return e.UpstreamID
}

// runAnthropic probes the two Anthropic-dialect name rules against the live
// endpoint on the Anthropic wire: the thinking form (usesAdaptiveThinking)
// and sampling-parameter handling (rejectsSamplingParams). The OpenAI-dialect
// attributes are not probed here: they belong to the OpenAI wire, which this
// provider does not serve as its primary.
func (s *session) runAnthropic(ctx context.Context, e *catalog.ModelEntry) *observations {
	o := &observations{caps: &config.Capabilities{}}

	// The baseline must answer, so that a refusal below is the capability under
	// test rather than a wrong model name or a down server.
	st, body, err := s.messages(ctx, map[string]any{"max_tokens": 64, "messages": okMessages})
	if st != http.StatusOK {
		o.err = "baseline messages request failed: " + describe(st, body, err)
		return o
	}

	s.probeThinkingForm(ctx, e, o)
	s.probeSamplingParams(ctx, e, o)
	return o
}

// probeThinkingForm observes which thinking form the endpoint takes: the
// adaptive one the name rule sends for the models it names, or a manual budget
// for the rest. The two forms discriminate: a server taking only one settles
// which the rule should send; one taking both, or neither, settles nothing.
// Each request streams and hangs up, as in probeLevels: validation happens
// before generation.
func (s *session) probeThinkingForm(ctx context.Context, e *catalog.ModelEntry, o *observations) {
	url := s.base + "/v1/messages"
	adaptive := map[string]any{"max_tokens": 2048, "messages": okMessages,
		"thinking": map[string]any{"type": "adaptive"}, "output_config": map[string]any{"effort": "low"}}
	manual := map[string]any{"max_tokens": 2048, "messages": okMessages, "thinking": map[string]any{"type": "enabled", "budget_tokens": 1024}}
	stA, bodyA, errA := s.accepts(ctx, url, adaptive)
	stM, bodyM, errM := s.accepts(ctx, url, manual)

	var observed string
	switch {
	case stA == http.StatusOK && isRefusal(stM):
		observed = config.ThinkingFormAdaptive
	case stM == http.StatusOK && isRefusal(stA):
		observed = config.ThinkingFormManual
	case stA == http.StatusOK && stM == http.StatusOK:
		o.unknown("thinking_form", "takes an adaptive thinking block and a manual budget, so neither form is ruled out")
		return
	default:
		o.unknown("thinking_form", "adaptive: %s; manual: %s", describe(stA, bodyA, errA), describe(stM, bodyM, errM))
		return
	}

	rule := nameRuleThinkingForm(ruleName(e))
	cur := ""
	if e.Capabilities != nil {
		cur = e.Capabilities.ThinkingForm
	}
	switch {
	case rule != "" && observed != rule:
		o.caps.ThinkingForm = observed
		o.check("thinking_form", observed, "takes %s thinking and refuses the other; the name rule would send %s", observed, rule)
	case cur != "" && cur != observed:
		o.caps.ThinkingForm = observed
		o.check("thinking_form", observed, "takes %s thinking; %s is declared", observed, cur)
	case rule == "":
		// Without a readable name rule the observation settles nothing.
		o.unknown("thinking_form", "takes %s thinking; the name rule could not be read", observed)
	default:
		o.check("thinking_form", observed, "takes %s thinking, as the name rule assumes", observed)
	}
}

// probeSamplingParams observes whether the endpoint takes non-default
// temperature and top_p: the rejectsSamplingParams name rule drops both for
// the models it names. The requests are full ones, not streamed: a 200 without
// a completion is not an answer, as on the OpenAI wire. A refusal is the
// parameter under test; the baseline answered, so the server read the request.
func (s *session) probeSamplingParams(ctx context.Context, e *catalog.ModelEntry, o *observations) {
	stT, bodyT, errT := s.messages(ctx, map[string]any{"max_tokens": 16, "messages": okMessages, "temperature": 0.5})
	var observed bool
	var refused string
	switch {
	case stT == http.StatusOK:
		stP, bodyP, errP := s.messages(ctx, map[string]any{"max_tokens": 16, "messages": okMessages, "top_p": 0.9})
		switch {
		case stP == http.StatusOK:
			observed = true
		case isRefusal(stP):
			refused = "top_p: " + describe(stP, bodyP, errP)
		default:
			o.unknown("sampling_params", "top_p: %s", describe(stP, bodyP, errP))
			return
		}
	case isRefusal(stT):
		refused = "temperature: " + describe(stT, bodyT, errT)
	default:
		o.unknown("sampling_params", "temperature: %s", describe(stT, bodyT, errT))
		return
	}

	ruleKeeps := nameRuleKeepsSamplingParams(ruleName(e))
	var declared *bool
	if e.Capabilities != nil {
		declared = e.Capabilities.SamplingParams
	}
	switch {
	case observed && declared != nil && !*declared:
		o.caps.SamplingParams = ptr(true)
		o.check("sampling_params", true, "accepted temperature and top_p, though declared false")
	case observed && !ruleKeeps:
		o.caps.SamplingParams = ptr(true)
		o.check("sampling_params", true, "accepted temperature and top_p; the name rule would drop them")
	case observed:
		o.check("sampling_params", nil, "accepted temperature and top_p")
	case !observed && ruleKeeps && declared != nil && !*declared:
		o.caps.SamplingParams = ptr(false)
		o.check("sampling_params", false, "refused %s; false is declared", refused)
	case !observed && ruleKeeps:
		o.caps.SamplingParams = ptr(false)
		o.check("sampling_params", false, "refused %s; the name rule would send temperature and top_p", refused)
	case !observed && declared != nil && *declared:
		o.caps.SamplingParams = ptr(false)
		o.check("sampling_params", false, "refused %s; true is declared", refused)
	default:
		o.check("sampling_params", nil, "refused %s, as the name rule assumes", refused)
	}
}

// The two Anthropic-dialect name rules are read through the translator that
// applies them, so a disagreement is reported against exactly what marv would
// send, without the probe restating the name patterns.
const (
	// A low effort keeps the manual budget (1024) below max_tokens, so a
	// translated request always carries the form the rule picks.
	nameRuleThinkingRequest = `{"messages":[{"role":"user","content":"Say ok."}],"max_tokens":2048,"reasoning_effort":"low"}`
	nameRuleSamplingRequest = `{"messages":[{"role":"user","content":"Say ok."}],"max_tokens":64,"temperature":0.5,"top_p":0.9}`
)

// nameRuleThinkingForm returns the thinking form the name rule sends for
// model: config.ThinkingFormAdaptive or config.ThinkingFormManual, or "" when
// the translated request carries no thinking block.
func nameRuleThinkingForm(model string) string {
	body, err := dialect.TranslateRequest(dialect.OpenAI, dialect.Anthropic, []byte(nameRuleThinkingRequest), model, nil)
	if err != nil {
		return ""
	}
	var out struct {
		Thinking *struct {
			Type string `json:"type"`
		} `json:"thinking"`
	}
	if json.Unmarshal(body, &out) != nil || out.Thinking == nil {
		return ""
	}
	switch out.Thinking.Type {
	case "adaptive":
		return config.ThinkingFormAdaptive
	case "enabled":
		return config.ThinkingFormManual
	}
	return ""
}

// nameRuleKeepsSamplingParams reports whether the name rule keeps temperature
// and top_p for model: whether they survive translation. A translation that
// fails keeps them, the pass-through default.
func nameRuleKeepsSamplingParams(model string) bool {
	body, err := dialect.TranslateRequest(dialect.OpenAI, dialect.Anthropic, []byte(nameRuleSamplingRequest), model, nil)
	if err != nil {
		return true
	}
	var out struct {
		Temperature *float64 `json:"temperature"`
		TopP        *float64 `json:"top_p"`
	}
	if json.Unmarshal(body, &out) != nil {
		return true
	}
	return out.Temperature != nil && out.TopP != nil
}

// probeOutputCap finds the largest output budget the server accepts. A server
// that takes any value, or clamps, has no cap; one whose limit is the context
// window less the prompt is bounded by context, which marv already checks. It
// returns the largest budget known to be accepted, or 0 when there is no limit.
func (s *session) probeOutputCap(ctx context.Context, e *catalog.ModelEntry, promptTokens int, o *observations) int {
	chat := s.base + "/v1/chat/completions"
	try := func(n int) (int, []byte, error) {
		return s.accepts(ctx, chat, map[string]any{"messages": okMessages, s.field: n})
	}
	st, body, err := try(hugeMaxTokens)
	if st == http.StatusOK {
		o.check("max_output_tokens", nil, "accepted %s %d: no cap", s.field, hugeMaxTokens)
		return 0
	}
	if !isRefusal(st) {
		o.unknown("max_output_tokens", "%s %d: %s", s.field, hugeMaxTokens, describe(st, body, err))
		return 64 // what the baseline got
	}
	var ctxWin int
	if e.Capabilities != nil && e.Capabilities.ContextWindow != nil {
		ctxWin = *e.Capabilities.ContextWindow
	}
	lo, hi := 64, hugeMaxTokens // lo accepted (the baseline), hi refused
	// Most servers bound the budget by the context: one request settles that.
	if bound := ctxWin - promptTokens - contextSlack; ctxWin > 0 && promptTokens > 0 && bound > lo {
		st, _, _ := try(bound)
		switch {
		case st == http.StatusOK:
			o.check("max_output_tokens", nil, "accepts %d, the context window less the prompt: no separate cap", bound)
			return bound
		case isRefusal(st):
			hi = bound
		default:
			o.unknown("max_output_tokens", "%s %d: interrupted", s.field, bound)
			return lo
		}
	}
	for hi-lo > 1 {
		mid := lo + (hi-lo)/2
		st, _, _ := try(mid)
		switch {
		case st == http.StatusOK:
			lo = mid
		case isRefusal(st):
			hi = mid
		default:
			o.unknown("max_output_tokens", "refuses above some limit; search interrupted at %d", mid)
			return lo
		}
	}
	if ctxWin == 0 || promptTokens == 0 {
		o.unknown("max_output_tokens", "refuses above %d; without a known context window and prompt size, this cannot be told from the context bound", lo)
		return lo
	}
	// Reached without the shortcut when the bound is within the baseline's budget.
	if lo+promptTokens >= ctxWin-contextSlack {
		o.check("max_output_tokens", nil, "refuses above %d, the context window less the prompt: no separate cap", lo)
		return lo
	}
	o.caps.MaxOutputTokens = ptr(lo)
	o.check("max_output_tokens", lo, "refuses above %d", lo)
	return lo
}

// with sets the output limit on a request: the field the server takes, and no
// more than the largest budget it accepts.
func (s *session) with(n int, body map[string]any) map[string]any {
	body[s.field] = min(n, s.budget)
	return body
}

// chat sends a non-streaming Chat Completions request. A 200 without a
// completion is an error envelope some gateways send with success status, and is
// not an answer.
func (s *session) chat(ctx context.Context, body map[string]any) (int, []byte, error) {
	st, b, err := s.post(ctx, s.base+"/v1/chat/completions", body)
	if st == http.StatusOK && len(parseChat(b).Choices) == 0 {
		return 0, b, fmt.Errorf("HTTP 200 without a completion: %s", clip(errorMessage(b), 160))
	}
	return st, b, err
}

// messages sends a non-streaming Anthropic Messages request. A 200 without a
// content array is an error envelope some gateways send with success status, and
// is not an answer.
func (s *session) messages(ctx context.Context, body map[string]any) (int, []byte, error) {
	st, b, err := s.post(ctx, s.base+"/v1/messages", body)
	if st == http.StatusOK && !hasAnthropicContent(b) {
		return 0, b, fmt.Errorf("HTTP 200 without a completion: %s", clip(errorMessage(b), 160))
	}
	return st, b, err
}

// respond sends a Responses API request, with the same rule for a 200 with no output.
func (s *session) respond(ctx context.Context, url string, body map[string]any) (int, []byte, error) {
	st, b, err := s.post(ctx, url, body)
	var r struct {
		Output []json.RawMessage `json:"output"`
	}
	if st == http.StatusOK && (json.Unmarshal(b, &r) != nil || len(r.Output) == 0) {
		return 0, b, fmt.Errorf("HTTP 200 without output: %s", clip(errorMessage(b), 160))
	}
	return st, b, err
}

// post sends a non-streaming request and reads the answer.
func (s *session) post(ctx context.Context, url string, body map[string]any) (int, []byte, error) {
	resp, cancel, err := s.send(ctx, url, body)
	if err != nil {
		return 0, nil, err
	}
	defer cancel()
	defer resp.Body.Close()
	b, err := io.ReadAll(io.LimitReader(resp.Body, maxBody))
	return resp.StatusCode, b, err
}

// accepts asks whether the server takes a request without paying for the answer:
// it streams, and on 200 hangs up before generation gets anywhere. Request
// validation happens before a stream starts.
func (s *session) accepts(ctx context.Context, url string, body map[string]any) (int, []byte, error) {
	body["stream"] = true
	resp, cancel, err := s.send(ctx, url, body)
	if err != nil {
		return 0, nil, err
	}
	defer cancel()
	defer resp.Body.Close()
	if resp.StatusCode == http.StatusOK {
		return http.StatusOK, nil, nil
	}
	b, err := io.ReadAll(io.LimitReader(resp.Body, maxBody))
	return resp.StatusCode, b, err
}

func (s *session) send(ctx context.Context, url string, body map[string]any) (*http.Response, context.CancelFunc, error) {
	body["model"] = s.model
	raw, err := json.Marshal(body)
	if err != nil {
		return nil, nil, err
	}
	rctx, cancel := context.WithTimeout(ctx, s.p.timeout)
	req, err := http.NewRequestWithContext(rctx, http.MethodPost, url, bytes.NewReader(raw))
	if err != nil {
		cancel()
		return nil, nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	if s.key != "" {
		style := s.pc.AuthStyleFor(s.wire)
		if style == config.AuthStyleXAPIKey || style == config.AuthStyleBoth {
			req.Header.Set("x-api-key", s.key)
		}
		if style == config.AuthStyleBearer || style == config.AuthStyleBoth {
			req.Header.Set("Authorization", "Bearer "+s.key)
		}
	}
	if s.wire == "anthropic" {
		req.Header.Set("anthropic-version", anthropicVersion)
	}
	resp, err := s.p.client.Do(req)
	if err != nil {
		cancel()
		return nil, nil, err
	}
	return resp, cancel, nil
}

// isRefusal is a client error: the server read the request and declined it.
// The baseline answered, so the declined part is the one under test.
func isRefusal(status int) bool {
	return status >= 400 && status < 500 && status != http.StatusTooManyRequests &&
		status != http.StatusUnauthorized && status != http.StatusForbidden &&
		status != http.StatusNotFound && status != http.StatusRequestTimeout
}

func describe(status int, body []byte, err error) string {
	switch {
	case err != nil && status == 0:
		var ue interface{ Timeout() bool }
		if errors.As(err, &ue) && ue.Timeout() {
			return "timed out"
		}
		return clip(err.Error(), 160)
	case len(body) == 0:
		return fmt.Sprintf("HTTP %d", status)
	}
	return fmt.Sprintf("HTTP %d %s", status, clip(errorMessage(body), 160))
}

// errorMessage prefers the OpenAI error envelope's message over the raw body.
func errorMessage(body []byte) string {
	var env struct {
		Error json.RawMessage `json:"error"`
	}
	if json.Unmarshal(body, &env) == nil && len(env.Error) > 0 {
		var e struct {
			Message string `json:"message"`
		}
		if json.Unmarshal(env.Error, &e) == nil && e.Message != "" {
			return e.Message
		}
		var str string
		if json.Unmarshal(env.Error, &str) == nil && str != "" {
			return str
		}
	}
	return strings.TrimSpace(string(body))
}

type chatResponse struct {
	Choices []struct {
		FinishReason string                     `json:"finish_reason"`
		Message      map[string]json.RawMessage `json:"message"`
	} `json:"choices"`
	Usage map[string]json.RawMessage `json:"usage"`
}

func parseChat(body []byte) chatResponse {
	var r chatResponse
	_ = json.Unmarshal(body, &r)
	return r
}

func message(body []byte, field string) string {
	r := parseChat(body)
	if len(r.Choices) == 0 {
		return ""
	}
	var s string
	_ = json.Unmarshal(r.Choices[0].Message[field], &s)
	return s
}

func finishReason(body []byte) string {
	r := parseChat(body)
	if len(r.Choices) == 0 {
		return ""
	}
	return r.Choices[0].FinishReason
}

func reasoningTokens(body []byte) int {
	var d struct {
		ReasoningTokens int `json:"reasoning_tokens"`
	}
	_ = json.Unmarshal(parseChat(body).Usage["completion_tokens_details"], &d)
	return d.ReasoningTokens
}

func toolCalls(body []byte) []string {
	r := parseChat(body)
	if len(r.Choices) == 0 {
		return nil
	}
	var calls []struct {
		Function struct {
			Name string `json:"name"`
		} `json:"function"`
	}
	_ = json.Unmarshal(r.Choices[0].Message["tool_calls"], &calls)
	var names []string
	for _, c := range calls {
		names = append(names, c.Function.Name)
	}
	return names
}

func usage(body []byte, field string) int {
	var n int
	_ = json.Unmarshal(parseChat(body).Usage[field], &n)
	return n
}

func hasAnthropicContent(body []byte) bool {
	var r struct {
		Content []json.RawMessage `json:"content"`
	}
	return json.Unmarshal(body, &r) == nil && len(r.Content) > 0
}

func conformsToColor(content string) bool {
	var v map[string]any
	if json.Unmarshal([]byte(strings.TrimSpace(content)), &v) != nil || len(v) != 1 {
		return false
	}
	c, _ := v["color"].(string)
	return c == "red" || c == "green" || c == "blue"
}

func outputTypes(body []byte) []string {
	var r struct {
		Output []struct {
			Type string `json:"type"`
		} `json:"output"`
	}
	_ = json.Unmarshal(body, &r)
	var out []string
	for _, o := range r.Output {
		out = append(out, o.Type)
	}
	return out
}

func clip(s string, n int) string {
	s = strings.Join(strings.Fields(s), " ")
	if len(s) > n {
		return s[:n] + "..."
	}
	return s
}

func ptr[T any](v T) *T { return &v }
