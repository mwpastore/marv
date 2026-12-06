// Package probe finds out what a served chat model can do by asking its server:
// a few small real requests per capability, sent straight to the upstream on the
// provider's OpenAI wire, never through routing. It covers the attributes that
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

// 8x8 solid red PNG.
const redPNG = "iVBORw0KGgoAAAANSUhEUgAAAAgAAAAICAIAAABLbSncAAAAEklEQVR4nGP4z8CAFWEXHbQSACj/P8Fu7N9hAAAAAElFTkSuQmCC"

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
	// that set it: embedded_table, provider_default, discovery or model_config.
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
			Transport: &http.Transport{DialContext: (&net.Dialer{Timeout: dial}).DialContext},
			// A redirect could carry a local model's prompt off the LAN.
			CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse },
		},
		timeout: timeout,
	}
}

// Probeable reports why a provider cannot be probed, or "" when it can. Probes
// speak the OpenAI wire, and the request forms they find describe translation
// into the primary dialect, so that dialect must be OpenAI.
func Probeable(p *config.ProviderConfig) string {
	if p == nil {
		return "unknown provider"
	}
	if p.PrimaryDialect() != "openai" {
		return fmt.Sprintf("primary dialect is %q, not openai", p.PrimaryDialect())
	}
	return ""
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
	for _, id := range ids {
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
	s := &session{p: p, pc: pc, key: p.cat.SelectKey(e.Provider), base: strings.TrimRight(pc.BaseURLFor("openai"), "/"), model: e.UpstreamID}
	obs := s.run(ctx, e)
	r.Checks = obs.checks
	r.Notes = obs.notes
	if obs.err != "" {
		r.Error = obs.err
		return r
	}
	r.Changes, r.Suggested = diff(e, obs.caps, &r.Notes)
	return r
}

type session struct {
	p     *Prober
	pc    *config.ProviderConfig
	key   string
	base  string
	model string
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
	chat := s.base + "/v1/chat/completions"

	// The baseline must answer, so that a refusal below is the capability under
	// test rather than a wrong model name or a down server.
	st, base, err := s.post(ctx, chat, map[string]any{"messages": okMessages, "max_tokens": 64})
	if st != http.StatusOK {
		o.err = "baseline chat request failed: " + describe(st, base, err)
		return o
	}
	promptTokens := usage(base, "prompt_tokens")

	// tools
	st, body, err := s.post(ctx, chat, map[string]any{"tools": weatherTool, "max_tokens": 1024,
		"messages": []any{map[string]any{"role": "user", "content": "What is the weather in Paris? Use the tool."}}})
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
	st, body, err = s.post(ctx, chat, map[string]any{"response_format": colorSchema, "max_tokens": 1024,
		"messages": []any{map[string]any{"role": "user", "content": "Pick the color of grass."}}})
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
		st, body, err = s.post(ctx, chat, map[string]any{"max_tokens": 1024, "messages": []any{map[string]any{"role": "user", "content": []any{
			map[string]any{"type": "text", "text": "What single color fills this image? One word."},
			map[string]any{"type": "image_url", "image_url": map[string]any{"url": "data:image/png;base64," + redPNG}},
		}}}})
		switch content := message(body, "content"); {
		case st == http.StatusOK && strings.Contains(strings.ToLower(content), "red"):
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

	// reasoning, as served: a template that can reason on a server started
	// without it does not.
	sawReasoning, inline, answered := false, false, 0
	for _, extra := range []map[string]any{{}, {"reasoning_effort": "high"}} {
		req := map[string]any{"max_tokens": 2048, "messages": []any{map[string]any{"role": "user",
			"content": "A bat and ball cost 1.10 total; the bat costs 1.00 more than the ball. Ball price?"}}}
		for k, v := range extra {
			req[k] = v
		}
		st, body, _ = s.post(ctx, chat, req)
		if st == http.StatusOK {
			answered++
			if message(body, "reasoning_content") != "" || message(body, "reasoning") != "" {
				sawReasoning = true
			}
			inline = inline || strings.Contains(message(body, "content"), "<think>")
		}
	}
	switch {
	case sawReasoning:
		o.caps.Reasoning = ptr(true)
		o.check("reasoning", true, "returned reasoning")
	case inline:
		// The server reasons but does not separate it (llama.cpp --reasoning-format none).
		o.unknown("reasoning", "reasoning returned inline in content, not as a field")
	case answered == 2:
		o.caps.Reasoning = ptr(false)
		o.check("reasoning", false, "no reasoning returned, by default or at effort high")
	default:
		o.unknown("reasoning", "a reasoning request failed")
	}

	// thinking_levels: only meaningful where a made-up level is refused. Accepting
	// is decided before generation, so these stream and hang up.
	if o.caps.Reasoning == nil || *o.caps.Reasoning {
		var accepted []string
		for _, lv := range thinking.Scale[1:] {
			if st, _, _ := s.accepts(ctx, chat, map[string]any{"messages": okMessages, "max_tokens": 16, "reasoning_effort": lv}); st == http.StatusOK {
				accepted = append(accepted, lv)
			}
		}
		st, body, err = s.accepts(ctx, chat, map[string]any{"messages": okMessages, "max_tokens": 16, "reasoning_effort": "bogus"})
		switch {
		case st == http.StatusOK:
			o.unknown("thinking_levels", "accepts a made-up level, so it validates none")
		case isRefusal(st) && len(accepted) > 0:
			o.caps.ThinkingLevels = accepted
			o.check("thinking_levels", accepted, "accepted %s; refused a made-up level", strings.Join(accepted, ","))
		default:
			o.unknown("thinking_levels", "accepted %v; made-up level: %s", accepted, describe(st, body, err))
		}
	}

	// output_limit_field: which field caps a one-token answer.
	honoured := map[string]bool{}
	for _, f := range []string{config.OutputLimitMaxTokens, config.OutputLimitMaxCompletionTokens} {
		st, body, _ = s.post(ctx, chat, map[string]any{f: 1, "messages": []any{map[string]any{"role": "user", "content": "Count to ten."}}})
		honoured[f] = st == http.StatusOK && usage(body, "completion_tokens") == 1
	}
	rule := config.OutputLimitMaxTokens
	if dialect.UsesMaxCompletionTokens(s.model) {
		rule = config.OutputLimitMaxCompletionTokens
	}
	switch {
	case honoured[config.OutputLimitMaxTokens] && honoured[config.OutputLimitMaxCompletionTokens]:
		o.check("output_limit_field", nil, "both fields honoured")
	case honoured[config.OutputLimitMaxTokens] || honoured[config.OutputLimitMaxCompletionTokens]:
		f := config.OutputLimitMaxTokens
		if honoured[config.OutputLimitMaxCompletionTokens] {
			f = config.OutputLimitMaxCompletionTokens
		}
		if f == rule {
			o.check("output_limit_field", nil, "only %s honoured, as the name rule assumes", f)
		} else {
			o.caps.OutputLimitField = f
			o.check("output_limit_field", f, "only %s honoured; the name rule would send %s", f, rule)
		}
	default:
		o.unknown("output_limit_field", "neither field capped a one-token answer")
	}

	// sampling_params: unset passes them to an OpenAI upstream, so only a refusal matters.
	st, body, err = s.post(ctx, chat, map[string]any{"messages": okMessages, "max_tokens": 16, "temperature": 0.2, "top_p": 0.9})
	switch {
	case st == http.StatusOK:
		o.check("sampling_params", nil, "accepted temperature and top_p")
	case isRefusal(st):
		o.caps.SamplingParams = ptr(false)
		o.check("sampling_params", false, "refused: %s", describe(st, body, err))
	default:
		o.unknown("sampling_params", "%s", describe(st, body, err))
	}

	s.probeResponses(ctx, o)
	s.probeOutputCap(ctx, chat, e, promptTokens, o)
	return o
}

func (s *session) probeResponses(ctx context.Context, o *observations) {
	url := s.base + "/v1/responses"
	st, body, err := s.post(ctx, url, map[string]any{"input": "Say ok.", "max_output_tokens": 64})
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

	// Accepted is not supported: a server can take the tool and never run it,
	// and [] there would prune every request that carries one.
	st, body, err = s.post(ctx, url, map[string]any{"input": "Search the web for today's date.", "max_output_tokens": 2048,
		"tools": []any{map[string]any{"type": "web_search"}}})
	switch {
	case st == http.StatusOK && slices.Contains(outputTypes(body), "web_search_call"):
		o.caps.HostedTools = &[]string{"web_search"}
		o.check("hosted_tools", []string{"web_search"}, "ran web_search")
	case isRefusal(st):
		o.caps.HostedTools = &[]string{}
		o.check("hosted_tools", []string{}, "refused web_search: %s", describe(st, body, err))
	case st == http.StatusOK:
		o.unknown("hosted_tools", "accepted web_search and never called it")
	default:
		o.unknown("hosted_tools", "%s", describe(st, body, err))
	}
}

// probeOutputCap finds the largest max_tokens the server accepts. A server that
// takes any value, or clamps, has no cap; one whose limit is the context window
// less the prompt is bounded by context, which marv already checks.
func (s *session) probeOutputCap(ctx context.Context, chat string, e *catalog.ModelEntry, promptTokens int, o *observations) {
	try := func(n int) (int, []byte, error) {
		return s.accepts(ctx, chat, map[string]any{"messages": okMessages, "max_tokens": n})
	}
	st, body, err := try(hugeMaxTokens)
	if st == http.StatusOK {
		o.check("max_output_tokens", nil, "accepted max_tokens %d: no cap", hugeMaxTokens)
		return
	}
	if !isRefusal(st) {
		o.unknown("max_output_tokens", "max_tokens %d: %s", hugeMaxTokens, describe(st, body, err))
		return
	}
	if st, body, err := try(1); st != http.StatusOK {
		o.unknown("max_output_tokens", "refused max_tokens 1 as well: %s", describe(st, body, err))
		return
	}
	lo, hi := 1, hugeMaxTokens // lo accepted, hi refused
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
			return
		}
	}
	var ctxWin int
	if e.Capabilities != nil && e.Capabilities.ContextWindow != nil {
		ctxWin = *e.Capabilities.ContextWindow
	}
	switch {
	case ctxWin > 0 && promptTokens > 0 && lo+promptTokens >= ctxWin-contextSlack:
		o.check("max_output_tokens", nil, "refuses above %d, the context window less the prompt: no separate cap", lo)
	case ctxWin == 0 || promptTokens == 0:
		o.unknown("max_output_tokens", "refuses above %d; without a known context window and prompt size, this cannot be told from the context bound", lo)
	default:
		o.caps.MaxOutputTokens = ptr(lo)
		o.check("max_output_tokens", lo, "refuses above %d", lo)
	}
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
		style := s.pc.AuthStyleFor("openai")
		if style == config.AuthStyleXAPIKey || style == config.AuthStyleBoth {
			req.Header.Set("x-api-key", s.key)
		}
		if style == config.AuthStyleBearer || style == config.AuthStyleBoth {
			req.Header.Set("Authorization", "Bearer "+s.key)
		}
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
