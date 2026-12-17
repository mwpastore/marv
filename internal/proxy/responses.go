package proxy

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"net/http"
	"net/url"
	"strings"

	"github.com/mwpastore/marv/internal/config"
	"github.com/mwpastore/marv/internal/router"
	"github.com/mwpastore/marv/internal/store"
	"github.com/mwpastore/marv/internal/telemetry"
	"github.com/mwpastore/marv/internal/tokenest"
)

// responsesPath is the OpenAI Responses API endpoint. It is a different API from Chat
// Completions, not another spelling of it: it is stateful and many OpenAI-compatible
// servers do not implement it. marv only relays it: a request goes unchanged (apart from
// the model rewrite) to a provider that speaks OpenAI and serves the route, and is never
// translated into Chat Completions or Anthropic Messages. In the other direction, a model
// declared chat_completions: false is asked here on behalf of those clients.
const responsesPath = "/v1/responses"

// responsesRelayOnly is the client-facing reason a model cannot serve a /v1/responses
// request, appended to the routing error that rejected it.
const responsesRelayOnly = "/v1/responses requests are relayed only to upstreams that serve the OpenAI Responses API and are not translated; use /v1/chat/completions or /v1/messages for this model"

// errUpstreamResponseFailed marks a Responses API generation that the upstream reported as
// failed (`response.failed` or an `error` event, or a body with `status: "failed"`) even
// though the HTTP status was 2xx.
var errUpstreamResponseFailed = errors.New("upstream reported the response as failed")

// checkResponsesEgress is the last guard before a request leaves marv for, or from, the
// Responses API. It fails closed:
//   - a /v1/responses request goes unchanged, so it may only go to a provider that
//     natively speaks OpenAI, at its own /v1/responses route (anywhere else it would lose
//     its `input` and arrive as an empty conversation);
//   - any other request may go to that route only as marv's own translation, which must
//     say store: false: the client cannot refer to state it does not know was kept.
func checkResponsesEgress(endpointPath string, translated bool, body []byte, p *config.ProviderConfig, upstreamURL string) error {
	u, err := url.Parse(upstreamURL)
	toResponses := err == nil && strings.HasSuffix(u.Path, responsesPath)
	if endpointPath != responsesPath && !toResponses {
		return nil
	}
	if p == nil || !p.Speaks("openai") {
		return fmt.Errorf("%w: %s requires a provider that natively serves the OpenAI Responses API", router.ErrDialectMismatch, responsesPath)
	}
	if !toResponses {
		return fmt.Errorf("%w: %s request may only be sent to an upstream %s route", router.ErrDialectMismatch, responsesPath, responsesPath)
	}
	if endpointPath != responsesPath {
		var req struct {
			Store *bool `json:"store"`
		}
		if !translated || json.Unmarshal(body, &req) != nil || req.Store == nil || *req.Store {
			return fmt.Errorf("%w: only a request translated with store: false may be sent to an upstream %s route", router.ErrDialectMismatch, responsesPath)
		}
	}
	return nil
}

// chatViaResponses reports whether requests marv would send to the model's Chat
// Completions route go to /v1/responses instead (capabilities.chat_completions: false).
func (s *Server) chatViaResponses(canonicalID string) bool {
	if s.catalog == nil {
		return false
	}
	e, ok := s.catalog.Get(canonicalID)
	return ok && e != nil && e.Capabilities != nil && e.Capabilities.ChatCompletions != nil && !*e.Capabilities.ChatCompletions
}

// responsesCandidateError returns why a routed candidate cannot serve a /v1/responses
// request, or nil when it may be tried. Routing prunes these (a provider that does not
// speak OpenAI, a model declared responses_api: false); a catch-all target, which is
// never capability-checked, can still get here.
func (s *Server) responsesCandidateError(cand router.ResolvedTarget) error {
	if cand.ProviderCfg.Speaks("openai") {
		if declared := s.responsesAPIDeclared(cand.CanonicalID); declared == nil || *declared {
			return nil
		}
	}
	return fmt.Errorf("%w: %s does not serve the OpenAI Responses API: %s", router.ErrDialectMismatch, cand.CanonicalID, responsesRelayOnly)
}

// responsesAPIDeclared returns the model's capabilities.responses_api as the catalog
// resolves it, or nil when no layer states it.
func (s *Server) responsesAPIDeclared(canonicalID string) *bool {
	if s.catalog == nil {
		return nil
	}
	if e, ok := s.catalog.Get(canonicalID); ok && e != nil && e.Capabilities != nil {
		return e.Capabilities.ResponsesAPI
	}
	return nil
}

// responsesRoutingError adds responsesRelayOnly to a routing error that rejected a
// /v1/responses request because the model does not speak OpenAI natively, or is a
// virtual model none of whose targets serves the API. (A concrete model
// declared responses_api: false is rejected by the capability check, whose message
// already says so.) The error keeps its kind, and so its HTTP status.
func responsesRoutingError(err error) error {
	if !errors.Is(err, router.ErrDialectMismatch) {
		return err
	}
	return fmt.Errorf("%w: %s", err, responsesRelayOnly)
}

// responsesRequestError returns a client-facing reason to reject a /v1/responses request
// before routing, or "" when it may proceed.
func responsesRequestError(ins tokenest.Inspection) string {
	if ins.Responses.Background {
		return "background: true is not supported: marv does not serve GET /v1/responses/{id} or cancel, so a background response could never be retrieved through it"
	}
	return ""
}

// responsesStateRefusal returns why a routed /v1/responses request that continues
// upstream-held state must be refused, as a telemetry.StateRefusal* value and a
// client-facing message, or "" when it may proceed. The state is held by the one upstream
// that created it, and a request routed through a virtual model may go elsewhere. pin is
// what marv knows about the state, nil if nothing.
func responsesStateRefusal(ins tokenest.Inspection, dec *router.Decision, pin *store.ResponseState) (reason, msg string) {
	if !ins.Responses.Stateful || dec == nil || len(dec.VirtualPath) == 0 {
		return "", ""
	}
	if pin == nil && ins.Responses.ItemReference && ins.Responses.PreviousResponseID == "" && ins.Responses.ConversationID == "" {
		return telemetry.StateRefusalItemReference, "input refers to stored items by item_reference, and marv does not know which upstream holds them: it knows only the last items of responses it relayed for this virtual key since it started. Set store: false and send the items themselves, or name a concrete model"
	}
	reason = telemetry.StateRefusalUnknown
	if pin != nil {
		reason = telemetry.StateRefusalNotRouted
	}
	return reason, "requests that use previous_response_id, conversation or item_reference must name a concrete model unless marv knows which upstream holds that state and the requested virtual model routes to it: the state is held by the one upstream that created it, and a virtual model may send the request elsewhere. marv knows only what it relayed for this virtual key since it started"
}

// responsesRouteError returns a client-facing reason to reject a routed /v1/responses
// request, with the HTTP status to use, or "" when it may proceed.
func responsesRouteError(ins tokenest.Inspection, dec *router.Decision) (int, string) {
	if dec != nil && dec.LocalOnly && len(ins.Responses.NetworkTools) > 0 {
		return http.StatusForbidden, fmt.Sprintf("local-only requests may not use hosted tools that make the upstream contact the network (%s)", strings.Join(ins.Responses.NetworkTools, ", "))
	}
	return 0, ""
}

// statePinLabel names how upstream-held state steered a request, for the decision record.
func statePinLabel(target, key bool) string {
	switch {
	case target && key:
		return telemetry.StatePinTargetKey
	case target:
		return telemetry.StatePinTarget
	case key:
		return telemetry.StatePinKey
	}
	return ""
}

// responsesEndpointMissing reports whether an upstream answer to /v1/responses means the
// server does not implement the route (many OpenAI-compatible servers serve only Chat
// Completions), so another candidate may still serve the request.
func responsesEndpointMissing(endpointPath string, status int) bool {
	return endpointPath == responsesPath && (status == http.StatusNotFound || status == http.StatusMethodNotAllowed)
}

// noteResponsesUnsupported warns once per provider that it answered 404/405 for
// /v1/responses. This is about the endpoint, not the dialect: the provider may serve
// OpenAI Chat Completions perfectly well.
func (s *Server) noteResponsesUnsupported(providerID, upstreamURL string, status int) {
	if _, seen := s.dialectWarned.LoadOrStore(providerID+"\x00"+responsesPath, struct{}{}); seen {
		return
	}
	slog.Warn("responses_endpoint_unsupported",
		"provider", providerID,
		"url", upstreamURL,
		"status", status,
		"hint", "the provider does not serve the OpenAI Responses API at this URL (many OpenAI-compatible servers implement only /v1/chat/completions); marv tries the next candidate. Declare responses_api: false in the provider's default_capabilities so routing skips it, and do not set chat_completions: false there (an unknown model can also cause this)",
	)
}

// responsesSSEEventType returns the `type` of a Responses API SSE data payload, or "" when
// the line is not a JSON object with a string `type`.
func responsesSSEEventType(trimmedLine []byte) string {
	payload := bytes.TrimSpace(bytes.TrimPrefix(trimmedLine, []byte("data:")))
	if len(payload) == 0 || payload[0] != '{' || !bytes.Contains(payload, []byte(`"type"`)) {
		return ""
	}
	start, end, err := findObjectKeyStringValueSpan(payload, "type")
	if err != nil {
		return ""
	}
	var typ string
	if json.Unmarshal(payload[start:end], &typ) != nil {
		return ""
	}
	return typ
}

// isResponsesFramingEvent reports whether a Responses API event is lifecycle framing that
// OpenAI emits before any generation has started. A stream that has sent only these has not
// shown that the model is producing anything, so it must not be committed downstream.
func isResponsesFramingEvent(typ string) bool {
	switch typ {
	case "response.created", "response.in_progress", "response.queued":
		return true
	}
	return false
}

// isResponsesFailureEvent reports whether a Responses API event says generation failed.
// A bare `error` event counts only once the stream is known to be a Responses stream.
func isResponsesFailureEvent(typ string, responsesStream bool) bool {
	return typ == "response.failed" || (responsesStream && typ == "error")
}

// isFailedResponseBody reports whether a non-streaming Responses API body reports
// `status: "failed"`.
func isFailedResponseBody(body []byte) bool {
	trimmed := bytes.TrimSpace(body)
	start, end, err := findObjectKeyStringValueSpan(trimmed, "status")
	if err != nil {
		return false
	}
	var status string
	return json.Unmarshal(trimmed[start:end], &status) == nil && status == "failed"
}

// statefulTTFTAssumedTokensCap bounds the history size assumed for a stateful request when
// scaling its first-token deadline. The history is held upstream and never seen here, so the
// visible estimate understates it; but assuming the target's whole input window (1M tokens on
// some models, i.e. base + ~500s at the default 500ms per 1k) would switch slow-first-token
// fallback off for every such request. 128k tokens is a large agentic history and adds 64s
// at the default rate: enough headroom for a long prefill, while a stalled model still falls
// back within about a minute of the base budget.
const statefulTTFTAssumedTokensCap = 128_000

// statefulTTFTTokens returns the token count to scale the first-token deadline by. For a
// stateful request the history lives upstream. When marv relayed the response or
// conversation it continues and the upstream reported its size (pin.Tokens), the history
// is that size, added to what is visible. Otherwise its size is unknown and the estimate is
// a lower bound only: assume up to the target's input window when the catalog knows it,
// capped at statefulTTFTAssumedTokensCap. The visible estimate always wins when larger, so a
// stateful request never gets less than a stateless one of the same size. Stateless requests
// and the breaker's TTFT threshold use the estimate unchanged.
func (s *Server) statefulTTFTTokens(ins tokenest.Inspection, canonicalID string, pin *store.ResponseState) int {
	est := ins.Capabilities.EstimatedInputTokens
	if !ins.Responses.Stateful || s.catalog == nil {
		return est
	}
	if pin != nil && pin.Tokens > 0 {
		return est + pin.Tokens
	}
	entry, ok := s.catalog.Get(canonicalID)
	if !ok || entry.Capabilities == nil {
		return est
	}
	window := 0
	if c := entry.Capabilities; c.MaxInputTokens != nil {
		window = *c.MaxInputTokens
	} else if c.ContextWindow != nil {
		window = *c.ContextWindow
	}
	if window > statefulTTFTAssumedTokensCap {
		window = statefulTTFTAssumedTokensCap
	}
	if window > est {
		return window
	}
	return est
}
