package proxy

// Retrieval endpoints: POST /v1/embeddings (OpenAI-shaped) and POST /v1/rerank
// (Cohere-shaped, as served by llama.cpp). Both are JSON request/response endpoints
// with a top-level `model` field, so they share one handler.
//
// The scope is deliberately narrow (roadmap item 7): passthrough plus model routing.
// A request is authenticated, its `model` is resolved through the normal routing
// (rules, virtual keys, aliases, simple virtual models, :local-only), and the body is
// forwarded with only the `model` field rewritten to the target's upstream model ID.
// There is no body inspection, no classifier call, no dialect translation and no
// streaming: these endpoints carry no prompt for a classifier to read, and every
// server that serves them serves the same wire shape. A complex virtual model — which
// can only be served by classifying a prompt — is refused with a clear error
// (router.Request.RejectClassifierVMs).
//
// What is reused from the inference pipeline: virtual-key auth, model resolution and
// the :local-only guarantee (routing prune plus the hard pre-egress guard), weighted
// fallbacks with pre-first-byte retryable-status handling and key rotation, circuit
// breakers, decision logging (including usage from the upstream response) and the
// X-Marv-* headers. What is skipped: body inspection (the estimator's chat-shaped
// scan), sticky sessions (these calls are stateless), response-state pins and any
// translation.
//
// Item 26 (audio endpoints) is expected to reuse this handler.

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strconv"
	"strings"
	"time"

	"github.com/mwpastore/marv/internal/catalog"
	"github.com/mwpastore/marv/internal/config"
	"github.com/mwpastore/marv/internal/router"
	"github.com/mwpastore/marv/internal/telemetry"
)

const (
	embeddingsPath = "/v1/embeddings"
	rerankPath     = "/v1/rerank"
	// retrievalDialect is the wire family these endpoints belong to: an OpenAI-style
	// JSON API with bearer auth. Routing requires a provider that speaks OpenAI
	// natively, because no translation exists: a provider that does not serve the
	// OpenAI wire cannot serve /v1/embeddings or /v1/rerank either.
	retrievalDialect = "openai"
)

// handleRetrieval serves POST /v1/embeddings and POST /v1/rerank.
func (s *Server) handleRetrieval(w http.ResponseWriter, r *http.Request, endpointPath string) {
	start := time.Now()
	reqID := newRequestID()

	// Authenticate once against one immutable snapshot and reuse it through routing.
	secret := extractAPIKey(r)
	auth, authErr := s.router.AuthenticateWithSnapshot(secret)
	if authErr != nil {
		writeJSONError(w, http.StatusUnauthorized, authErr.Error())
		return
	}

	body, model, ok := s.readRetrievalBody(w, r)
	if !ok {
		return
	}

	routeReq := router.Request{
		Auth:           auth,
		RequestedModel: model,
		Dialect:        retrievalDialect,
		// No translation exists for these endpoints, so only native OpenAI wire
		// providers are candidates.
		RequireNativeDialect: true,
		Headers:              lowerHeaderMap(r.Header),
		// A complex virtual model would need a classifier to read a prompt this
		// endpoint does not carry: refuse it instead of silently taking catch_all.
		SkipClassifier:      true,
		RejectClassifierVMs: true,
		// An unknown model is a 404, never the top-level catch_all: the dialect
		// check cannot tell "speaks OpenAI" from "serves /v1/embeddings", so a
		// catch_all chat target would silently answer these requests (and a server
		// started with --embeddings answers 200 with vectors from a chat model).
		NoTopCatchAll: true,
		// SessionID deliberately empty: retrieval calls are stateless and never
		// read or write a sticky pin.
	}
	dec, routeErr := s.router.Route(r.Context(), routeReq)

	// Redact debug body when local-only is active or the request failed modifier
	// parsing (same rule as the inference pipeline).
	redactDebug := auth.VirtualKey.ForceLocalOnly ||
		(dec != nil && dec.LocalOnly) ||
		errors.Is(routeErr, config.ErrUnknownModifier) ||
		strings.Contains(strings.ToLower(model), ":local")

	tc := s.telemetry.StartTrace(r.Header.Get("traceparent"))
	rec := telemetry.DecisionRecord{
		Timestamp:        start.UTC(),
		RequestID:        reqID,
		TraceID:          tc.TraceID,
		SpanID:           tc.SpanID,
		ParentSpanID:     tc.ParentSpanID,
		TraceNotSampled:  !tc.Sampled,
		VirtualKeyID:     auth.VirtualKeyID,
		RequestedModel:   model,
		Endpoint:         endpointPath,
		ClientDialect:    retrievalDialect,
		RequestBodyDebug: s.telemetry.SanitizeDebugBody(body, redactDebug, auth.VirtualKey.DebugLogging),
	}
	syncDecisionToRecord(&rec, dec)

	if routeErr != nil {
		status := mapRoutingErrorStatus(routeErr)
		rec.StatusCode = status
		rec.Error = routeErr.Error()
		rec.DurationMs = time.Since(start).Milliseconds()
		s.telemetry.RecordDecision(rec)
		setMarvRouteHeaders(w.Header(), reqID, dec)
		writeJSONError(w, status, routeErr.Error())
		return
	}

	// Execute the dispatch plan. Deferred steps (a virtual-model fallback of a simple
	// virtual model) are resolved lazily like in the inference pipeline; a complex
	// model reached there is refused by the router and simply skipped, like any other
	// resolution failure.
	// baseModel is the caller-named model with any routing modifier removed; a
	// candidate whose canonical ID equals it is one the caller named directly, and
	// only then may a client-facing message name it (the router's named/anonymous
	// rule for dialect and classifier refusals).
	baseModel, _, _ := config.ParseRequestedModel(model)
	queue := append([]router.PlanStep(nil), dec.Plan...)

	var lastErr error
	var lastRespStatus int
	var lastRespBody []byte
	var lastRespHeaders http.Header
	var lastBreakerBlocked bool
	var lastBreakerRetryAfter time.Duration
	// candStatus labels the last failed candidate's upstream status for the next
	// marv_fallbacks_total (parity with the inference pipeline).
	var candStatus int
	prevCandidateID := ""
	attempts := 0

	for len(queue) > 0 {
		step := queue[0]
		queue = queue[1:]

		if step.Deferred != nil {
			expanded, expErr := s.router.ResolveDeferred(r.Context(), routeReq, dec, step.Deferred)
			syncDecisionToRecord(&rec, dec)
			if expErr != nil {
				// Record and continue trying any remaining candidates; the
				// pre-egress local-only check below guards every dial.
				lastErr = expErr
				candStatus = 0
				continue
			}
			queue = append(expanded, queue...)
			continue
		}

		if step.Target == nil {
			continue
		}
		cand := *step.Target

		fbReason := "" // why the previous attempt was abandoned, for this attempt's trace span
		if prevCandidateID != "" {
			fbReason = fallbackReason(candStatus, lastErr)
			s.telemetry.RecordFallback(prevCandidateID, cand.CanonicalID, fbReason)
		}
		candStatus = 0
		prevCandidateID = cand.CanonicalID

		// HARD PRE-EGRESS PRIVACY INVARIANT (defense-in-depth, spec §2.7).
		if dec.LocalOnly && (!cand.Local || cand.ProviderCfg == nil || !cand.ProviderCfg.Local) {
			rec.StatusCode = http.StatusForbidden
			rec.Error = "pre-egress local-only invariant violation"
			rec.DurationMs = time.Since(start).Milliseconds()
			s.telemetry.RecordDecision(rec)
			writeJSONError(w, http.StatusForbidden, rec.Error)
			return
		}

		// No translation exists: a candidate that does not natively speak the OpenAI
		// wire cannot serve this endpoint. Routing dialect-checks every concrete
		// target, so this is defense in depth — but when it fires, do not name a
		// target the caller did not name (a rule-mapped or VM-resolved candidate):
		// the same named/anonymous rule the router applies to its own mismatches.
		if !cand.ProviderCfg.Speaks(retrievalDialect) {
			if cand.CanonicalID == baseModel {
				lastErr = fmt.Errorf("%w: model %q does not serve the %s wire, which %s requires natively", router.ErrDialectMismatch, cand.CanonicalID, retrievalDialect, endpointPath)
			} else {
				lastErr = fmt.Errorf("%w: the model this request is routed to does not serve the %s wire that %s requires natively", router.ErrDialectMismatch, retrievalDialect, endpointPath)
			}
			continue
		}
		rec.UpstreamDialect = retrievalDialect
		rec.Translated = false

		rewritten, rewriteErr := rewriteJSONModel(body, cand.UpstreamModel)
		if rewriteErr != nil {
			rec.StatusCode = http.StatusBadRequest
			rec.Error = rewriteErr.Error()
			rec.DurationMs = time.Since(start).Milliseconds()
			s.telemetry.RecordDecision(rec)
			setMarvRouteHeaders(w.Header(), reqID, dec)
			writeJSONError(w, http.StatusBadRequest, "failed to rewrite model field")
			return
		}

		// Acquire a circuit-breaker slot ONCE per candidate (outside the multi-key
		// retry loop so rotating across rate-limited keys is not counted several
		// times), exactly as in the inference pipeline.
		breaker := s.router.Breaker()
		var brkTok router.AcquireToken
		if breaker != nil {
			var ok bool
			var reason string
			var retryAfter time.Duration
			brkTok, ok, reason, retryAfter = breaker.AcquireTokenWithRetryAfter(cand.CanonicalID, cand.ProviderID, cand.ProviderCfg)
			if !ok {
				lastErr = fmt.Errorf("circuit breaker blocked %s: %s", cand.CanonicalID, reason)
				lastBreakerBlocked = true
				if retryAfter > lastBreakerRetryAfter {
					lastBreakerRetryAfter = retryAfter
				}
				continue
			}
		}
		released := false
		releaseBreaker := func(ttft time.Duration, outcome router.ReleaseOutcome, failReason string) {
			if breaker != nil && !released {
				released = true
				breaker.ReleaseWithToken(brkTok, cand.CanonicalID, cand.ProviderID, cand.ProviderCfg, ttft, 0, outcome, failReason)
			}
		}

		// For multi-key providers, allow rotating past a freshly-quarantined 401/402
		// or rate-limited 429 key on the same candidate (parity with inference).
		maxKeyTries := 1
		if n := len(cand.ProviderCfg.Keys); n > 1 {
			maxKeyTries = n
			if maxKeyTries > 3 {
				maxKeyTries = 3
			}
		}

		candOutcome := router.OutcomeNeutral
		candFailReason := ""

		for keyTry := 0; keyTry < maxKeyTries; keyTry++ {
			candStatus = 0
			attempts++
			rec.Attempts = attempts

			attemptCtx, attemptCancel := s.attemptContext(r.Context(), false)
			upstreamURL := cand.ProviderCfg.BaseURLFor(retrievalDialect) + endpointPath
			rec.UpstreamHost = upstreamHost(upstreamURL)
			rec.BeginUpstreamAttempt(telemetry.UpstreamAttempt{Provider: cand.ProviderID, Model: cand.UpstreamModel, Host: rec.UpstreamHost, KeyIndex: -1, FallbackReason: fbReason})
			upReq, err := http.NewRequestWithContext(attemptCtx, http.MethodPost, upstreamURL, bytes.NewReader(rewritten))
			if err != nil {
				attemptCancel()
				candOutcome = router.OutcomeTransportError
				candFailReason = "request_build_error"
				lastErr = err
				break
			}
			upReq.Header.Set("Content-Type", "application/json")
			if accept := r.Header.Get("Accept"); accept != "" {
				upReq.Header.Set("Accept", accept)
			}
			upKey, keyIdx := s.catalog.SelectKeyWithIndex(cand.ProviderID)
			rec.NoteUpstreamAttemptKey(keyIdx)
			setUpstreamKey(upReq.Header, cand.ProviderCfg, retrievalDialect, upKey)

			attemptStart := time.Now()
			upResp, err := s.nonStreamClient.Do(upReq)
			if err != nil {
				attemptCancel()
				// If the downstream client disconnected, abort without falling back.
				if r.Context().Err() != nil {
					releaseBreaker(0, router.OutcomeAborted, "")
					rec.StatusCode = 499
					rec.Error = "client disconnected"
					rec.DurationMs = time.Since(start).Milliseconds()
					s.telemetry.RecordDecision(rec)
					return
				}
				s.catalog.RecordTransportError(cand.ProviderID, cand.UpstreamModel, keyIdx, err)
				candOutcome = router.OutcomeTransportError
				candFailReason = "transport_error"
				lastErr = err
				break
			}

			rec.NoteUpstreamAttemptResponse(upResp.StatusCode)

			// A server without the endpoint's route (llama.cpp without --embeddings
			// answers 501; a server without the path 404/405; a 3xx redirect is not a
			// valid answer and marv relays it unfollowable — Location is stripped) is
			// diagnostically unable to serve this endpoint, not failing: it is skipped
			// like any pre-commit failure, and its answer is relayed only if no candidate
			// serves the path. The breaker is released neutral — the server is healthy,
			// it just does not serve this endpoint — and no passive failure or catalog
			// record is fed.
			if retrievalEndpointMissing(upResp.StatusCode) {
				errBody, _ := io.ReadAll(io.LimitReader(upResp.Body, 256*1024))
				lastRespStatus = upResp.StatusCode
				lastRespBody = errBody
				lastRespHeaders = upResp.Header.Clone()
				candStatus = upResp.StatusCode
				upResp.Body.Close()
				attemptCancel()
				lastErr = fmt.Errorf("upstream HTTP %d: %s not served", upResp.StatusCode, endpointPath)
				candOutcome = router.OutcomeNeutral
				candFailReason = "path_not_served"
				break
			}

			// Pre-first-byte retryable status (401/402/408/429/5xx/529): fall back to
			// the next candidate, rotating keys on the same candidate first.
			if isRetryableStatus(upResp.StatusCode) {
				errBody, _ := io.ReadAll(io.LimitReader(upResp.Body, 256*1024))
				retryAfter := catalog.ParseRetryAfterHeader(upResp.Header)
				respHeaders := upResp.Header.Clone()
				upResp.Body.Close()
				attemptCancel()

				s.catalog.RecordPassiveFailure(cand.ProviderID, cand.UpstreamModel, keyIdx, upResp.StatusCode, retryAfter)
				lastRespStatus = upResp.StatusCode
				lastRespBody = errBody
				lastRespHeaders = respHeaders
				lastErr = fmt.Errorf("upstream HTTP %d", upResp.StatusCode)
				candStatus = upResp.StatusCode

				// 429/401/402 are owned by the catalog (Retry-After + key quarantine)
				// and do NOT feed the circuit breaker; 5xx/529/408 feed the model scope.
				if isKeyAuthStatus(upResp.StatusCode) || upResp.StatusCode == http.StatusTooManyRequests {
					candOutcome = router.OutcomeNeutral
					candFailReason = ""
					if keyTry+1 < maxKeyTries {
						rec.EndUpstreamAttempt(candStatus, lastErr)
						continue
					}
				} else {
					candOutcome = router.OutcomeModelError
					candFailReason = strconv.Itoa(upResp.StatusCode)
				}
				break
			}

			// Everything else — 2xx, and non-retryable 4xx such as a 400 for an
			// invalid request (a missing route, 404/405/501, and any 3xx, never reach
			// here) — is relayed verbatim: nothing has been written downstream yet,
			// so read the whole response with the size cap before committing.
			respBody, readErr := io.ReadAll(io.LimitReader(upResp.Body, maxResponseBodyBytes+1))
			upResp.Body.Close()
			attemptCancel()

			if readErr != nil {
				if r.Context().Err() != nil {
					releaseBreaker(0, router.OutcomeAborted, "")
					rec.StatusCode = 499
					rec.Error = "client disconnected"
					rec.DurationMs = time.Since(start).Milliseconds()
					s.telemetry.RecordDecision(rec)
					return
				}
				releaseBreaker(0, router.OutcomeTransportError, "truncated_response")
				rec.Error = fmt.Sprintf("upstream response read error: %v", readErr)
				s.catalog.RecordTransportError(cand.ProviderID, cand.UpstreamModel, keyIdx, readErr)
				rec.StatusCode = http.StatusBadGateway
				rec.DurationMs = time.Since(start).Milliseconds()
				s.telemetry.RecordDecision(rec)
				writeJSONError(w, http.StatusBadGateway, "upstream response truncated")
				return
			}
			if len(respBody) > maxResponseBodyBytes {
				// marv's own buffering limit, not an upstream failure: the answer
				// arrived complete and the compute was spent (a 1024-vector batch of
				// 3072-dim embeddings is routinely 40-60 MB). Release the breaker
				// neutral and record no catalog failure, and name the limit so the
				// caller can split the batch. Streaming the copy instead — so the cap
				// only bounds buffering, not operability — would drop the
				// response-model rewrite and usage accounting this handler keeps, so
				// it stays a documented limit for now.
				releaseBreaker(0, router.OutcomeNeutral, "response_too_large")
				rec.Error = fmt.Sprintf("upstream response exceeded marv's %d byte response limit", maxResponseBodyBytes)
				rec.StatusCode = http.StatusBadGateway
				rec.DurationMs = time.Since(start).Milliseconds()
				s.telemetry.RecordDecision(rec)
				writeJSONError(w, http.StatusBadGateway, rec.Error)
				return
			}

			if upResp.StatusCode >= 200 && upResp.StatusCode < 300 {
				s.catalog.RecordSuccess(cand.ProviderID, cand.UpstreamModel, keyIdx)
				// response_model_mode "requested" hides the backing target behind the
				// model the caller asked for (parity with passthrough inference).
				if dec.ResponseModelMode == "requested" {
					if patched, err := rewriteJSONModel(respBody, dec.RequestedModel); err == nil {
						respBody = patched
					}
				}
			}
			rec.UpstreamProvider = cand.ProviderID
			rec.UpstreamModel = cand.UpstreamModel
			rec.StatusCode = upResp.StatusCode
			// Per-attempt latency, as for inference: the time this candidate took,
			// not the whole cascade up to it.
			rec.TTFTMs = time.Since(attemptStart).Milliseconds()
			releaseBreaker(0, router.OutcomeSuccess, "")
			rec.ResponseBodyDebug = s.telemetry.SanitizeDebugBody(respBody, redactDebug, auth.VirtualKey.DebugLogging)
			rec.Usage = bodyTokenUsage(upResp.StatusCode, respBody)

			copySafeResponseHeaders(w.Header(), upResp.Header)
			setMarvHeaders(w.Header(), reqID, cand.CanonicalID, dec)
			w.WriteHeader(upResp.StatusCode)
			_, _ = w.Write(respBody)

			rec.DurationMs = time.Since(start).Milliseconds()
			s.telemetry.RecordDecision(rec)
			return
		}

		// Candidate exhausted all key tries without committing; release its breaker slot once.
		rec.EndUpstreamAttempt(candStatus, lastErr)
		releaseBreaker(0, candOutcome, candFailReason)
	}

	// All candidates exhausted or skipped.
	setMarvRouteHeaders(w.Header(), reqID, dec)
	if lastRespStatus > 0 {
		// Upstream 401/402 credential/billing failures are marv's upstream problem, not
		// the caller's virtual key — map to 502 with a generic message (parity with
		// the inference pipeline).
		if isKeyAuthStatus(lastRespStatus) {
			rec.StatusCode = http.StatusBadGateway
			rec.Error = fmt.Sprintf("upstream HTTP %d: %s", lastRespStatus, strings.TrimSpace(string(lastRespBody)))
			rec.DurationMs = time.Since(start).Milliseconds()
			s.telemetry.RecordDecision(rec)
			writeJSONError(w, http.StatusBadGateway, "upstream authentication or billing error")
			return
		}
		rec.StatusCode = lastRespStatus
		if lastErr != nil {
			rec.Error = lastErr.Error()
		}
		rec.DurationMs = time.Since(start).Milliseconds()
		s.telemetry.RecordDecision(rec)
		copySafeResponseHeaders(w.Header(), lastRespHeaders)
		w.WriteHeader(lastRespStatus)
		_, _ = w.Write(lastRespBody)
		return
	}

	if errors.Is(lastErr, router.ErrDialectMismatch) {
		rec.StatusCode = http.StatusBadRequest
		rec.Error = lastErr.Error()
		rec.DurationMs = time.Since(start).Milliseconds()
		s.telemetry.RecordDecision(rec)
		writeJSONError(w, http.StatusBadRequest, lastErr.Error())
		return
	}

	if errors.Is(lastErr, router.ErrLocalOnlyViolation) {
		rec.StatusCode = http.StatusForbidden
		rec.Error = lastErr.Error()
		rec.DurationMs = time.Since(start).Milliseconds()
		s.telemetry.RecordDecision(rec)
		writeJSONError(w, http.StatusForbidden, lastErr.Error())
		return
	}

	if lastBreakerBlocked {
		rec.StatusCode = http.StatusServiceUnavailable
		if lastErr != nil {
			rec.Error = lastErr.Error()
		}
		rec.DurationMs = time.Since(start).Milliseconds()
		s.telemetry.RecordDecision(rec)
		if lastBreakerRetryAfter > 0 {
			secs := int((lastBreakerRetryAfter + time.Second - 1) / time.Second)
			if secs < 1 {
				secs = 1
			}
			w.Header().Set("Retry-After", strconv.Itoa(secs))
		}
		writeJSONError(w, http.StatusServiceUnavailable, "upstream circuit breaker open or saturated")
		return
	}

	rec.StatusCode = http.StatusBadGateway
	if lastErr != nil {
		rec.Error = lastErr.Error()
	} else {
		rec.Error = "all upstream candidates failed"
	}
	rec.DurationMs = time.Since(start).Milliseconds()
	s.telemetry.RecordDecision(rec)
	// Never leak internal upstream URLs or Go transport errors to clients.
	writeJSONError(w, http.StatusBadGateway, "upstream request failed")
}

// retrievalEndpointMissing reports whether a status means the server does not
// serve this endpoint's path at all (llama.cpp without --embeddings answers 501;
// a server without the route 404/405), as opposed to rejecting the request.
// Any 3xx folds in too: a redirect is not a valid answer for these endpoints,
// and marv relays 3xx with Location stripped by the response-header allow-list
// (the upstream clients use CheckRedirect: http.ErrUseLastResponse, so marv
// holds the 3xx itself), so the redirect is unfollowable — treat it as
// route-not-served rather than relay it.
func retrievalEndpointMissing(status int) bool {
	return status >= 300 && status < 400 ||
		status == http.StatusNotFound ||
		status == http.StatusMethodNotAllowed ||
		status == http.StatusNotImplemented
}

// readRetrievalBody reads the size-capped request body and extracts the top-level
// `model` for routing, rejecting a missing, non-string or duplicate `model` key so a
// client cannot smuggle a second one past model selection (same rules as the
// inference pipeline). Unlike readAndInspectBody it runs no token estimation or
// classifier-excerpt extraction: these endpoints carry no prompt, and an embeddings
// input can be large. The body itself is only rewritten at its `model` span and
// forwarded, so upstream validates everything else. On failure it has already written
// the error response and returns ok=false.
func (s *Server) readRetrievalBody(w http.ResponseWriter, r *http.Request) (body []byte, model string, ok bool) {
	r.Body = http.MaxBytesReader(w, r.Body, maxRequestBodyBytes)
	body, err := io.ReadAll(r.Body)
	if err != nil {
		var maxErr *http.MaxBytesError
		if errors.As(err, &maxErr) {
			writeJSONError(w, http.StatusRequestEntityTooLarge, fmt.Sprintf("request body exceeds %d byte limit", maxRequestBodyBytes))
			return nil, "", false
		}
		writeJSONError(w, http.StatusBadRequest, "failed to read request body")
		return nil, "", false
	}
	if !json.Valid(body) {
		writeJSONError(w, http.StatusBadRequest, "request body is not valid JSON")
		return nil, "", false
	}
	start, end, err := findObjectKeyStringValueSpan(body, "model")
	if err != nil {
		if errors.Is(err, errDuplicateJSONKey) {
			writeJSONError(w, http.StatusBadRequest, "duplicate top-level 'model' field is not permitted")
			return nil, "", false
		}
		writeJSONError(w, http.StatusBadRequest, fmt.Sprintf("invalid 'model' field: %v", err))
		return nil, "", false
	}
	if err := json.Unmarshal(body[start:end], &model); err != nil {
		writeJSONError(w, http.StatusBadRequest, fmt.Sprintf("invalid 'model' field: %v", err))
		return nil, "", false
	}
	return body, model, true
}
