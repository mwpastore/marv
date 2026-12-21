package proxy

import (
	"encoding/json"
	"fmt"
	"slices"

	"github.com/mwpastore/marv/internal/config"
	"github.com/mwpastore/marv/internal/dialect"
	"github.com/mwpastore/marv/internal/router"
	"github.com/mwpastore/marv/internal/telemetry"
)

// contextEmulationPlan is the WI-16 capability arbitration outcome for one
// candidate, decided before the body is rewritten: when Run is true the
// forwarded body starts from Body (the client's clear_tool_uses entry
// stripped, so the upstream cannot act on it a second time) and the caller
// runs the emulation pass on the rewritten upstream-wire body with Options
// (Wire filled in by the caller, which knows the upstream dialect).
type contextEmulationPlan struct {
	Run     bool
	Body    []byte
	Options dialect.ContextEmulateOptions
}

// planContextEmulation applies the capability-arbitration rule (design section
// 4.1): the resolved context_editing capability, not the provider name, is the
// sole arbiter. A candidate whose capability names clear_tool_uses carries the
// client's edit (WI-14) and is never emulated. Otherwise, when the route's
// resolved mode permits emulation — on always, allow only when the client
// asked — marv takes ownership of the edit: the plan strips the client's
// clear_tool_uses entry from the forwarded body and the caller emulates. Mode
// on emulates even when the client sent no context_management at all, as
// though a default clear_tool_uses ask had been made. Mode off never runs and
// never gates carry.
// candidateNamesClearToolUses reports whether the candidate's resolved
// capability names clear_tool_uses: the upstream performs tool-result clearing
// natively, so a client ask is carried and the decision record's context
// source is native, never emulated.
func (s *Server) candidateNamesClearToolUses(cand router.ResolvedTarget) bool {
	entry, ok := s.catalog.Get(cand.CanonicalID)
	return ok && entry.Capabilities != nil && entry.Capabilities.ContextEditing != nil &&
		slices.Contains(*entry.Capabilities.ContextEditing, config.ContextEditingClearToolUses)
}

func (s *Server) planContextEmulation(cand router.ResolvedTarget, body []byte) contextEmulationPlan {
	p := contextEmulationPlan{Body: body}
	cm := cand.ContextManagement
	if cm.Mode == config.ContextManagementModeOff {
		return p
	}
	var caps *config.Capabilities
	if entry, ok := s.catalog.Get(cand.CanonicalID); ok {
		caps = entry.Capabilities
	}
	if caps != nil && caps.ContextEditing != nil &&
		slices.Contains(*caps.ContextEditing, config.ContextEditingClearToolUses) {
		return p // native support: carry, never emulate
	}
	ask := dialect.ParseContextEmulateAsk(body)
	if !cm.EmulationPermitted(ask.Requested) {
		return p
	}
	p.Run = true
	// The client's clear_tool_uses entry is marv's to apply now: strip it from
	// the forwarded body so the upstream cannot act on it as well.
	p.Body = dialect.StripClearToolUsesEdit(body)
	p.Options = dialect.ContextEmulateOptions{
		ClearInputs:  ask.ClearInputs,
		ClearAtLeast: ask.ClearAtLeast,
		KeepRecent:   cm.KeepRecent,
		TargetPct:    cm.TargetPct,
		GatePct:      cm.GatePct,
		FloorTokens:  cm.FloorTokens,
		FloorPct:     cm.FloorPct,
	}
	if ask.HasKeep {
		p.Options.KeepRecent = ask.Keep
	}
	if caps != nil {
		if caps.ContextWindow != nil {
			p.Options.Window = *caps.ContextWindow
		} else if caps.MaxInputTokens != nil {
			p.Options.Window = *caps.MaxInputTokens
		}
	}
	return p
}

// runContextEmulation executes the pass on the rewritten upstream-wire body.
// It never fails the request: any error returns the body unchanged, logged,
// with Failed set so the caller records it on the decision record.
func (s *Server) runContextEmulation(plan contextEmulationPlan, rewritten []byte, reqID, model string) (dialect.ContextEmulateResult, bool) {
	res, err := dialect.EmulateToolResultClear(rewritten, plan.Options)
	if err != nil {
		s.logger.Warn("context emulation failed; forwarding the body unchanged",
			"request_id", reqID, "model", model, "error", err)
		return dialect.ContextEmulateResult{Body: rewritten}, true
	}
	return res, false
}

// noteContextEmulation folds the emulation outcome into the decision record's
// ContextManagement note. The WI-14 "carried" value describes the whole
// context_management field staying in the body; once marv has taken ownership
// of the clear_tool_uses edit it is replaced by the emulation note, which
// names what the pass actually did (or why it skipped or failed).
func noteContextEmulation(current string, res dialect.ContextEmulateResult, failed bool) string {
	base := current
	if base == telemetry.ContextManagementCarried {
		base = ""
	}
	note := telemetry.ContextManagementEmulated
	switch {
	case failed:
		note += "=failed"
	case res.Changed:
		note += fmt.Sprintf(";cleared=%d;tokens=%d", res.Cleared, res.FreedTokens)
	case res.Skipped != "":
		note += ";skipped=" + res.Skipped
	}
	return noteContextEdit(base, note)
}

// cacheReadTokensFromResponse reads what the upstream engine reported reading
// from its own prompt cache, when the response body carries one of the three
// counters: llama.cpp timings.cache_n, Ollama prompt_eval_cached_count, vLLM
// usage.prompt_tokens_details.cached_tokens. Every engine caches, so this
// measurement is what retunes the sweep economics per route from evidence
// instead of assumption (design section 6).
func cacheReadTokensFromResponse(body []byte) (int, bool) {
	var resp struct {
		Timings struct {
			CacheN *int `json:"cache_n"`
		} `json:"timings"`
		PromptEvalCachedCount *int `json:"prompt_eval_cached_count"`
		Usage                 struct {
			PromptTokensDetails struct {
				CachedTokens *int `json:"cached_tokens"`
			} `json:"prompt_tokens_details"`
		} `json:"usage"`
	}
	if json.Unmarshal(body, &resp) != nil {
		return 0, false
	}
	switch {
	case resp.Timings.CacheN != nil:
		return *resp.Timings.CacheN, true
	case resp.PromptEvalCachedCount != nil:
		return *resp.PromptEvalCachedCount, true
	case resp.Usage.PromptTokensDetails.CachedTokens != nil:
		return *resp.Usage.PromptTokensDetails.CachedTokens, true
	}
	return 0, false
}

// injectAppliedEditsReport synthesises the applied_edits report marv owes a
// client that asked for the feature when marv emulated the clearing itself:
// the upstream never saw the edit, so it reports nothing (design section 7).
// The shape is Anthropic's own: top-level context_management.applied_edits.
// An existing report MERGES: when the answer already carries
// context_management.applied_edits (the client asked for another strategy on
// a route that natively carries it, e.g. clear_thinking), marv's entry is
// appended to that array rather than replacing it — the upstream's report for
// the edit it applied must survive alongside marv's synthesized one.
func injectAppliedEditsReport(body []byte, cleared int) []byte {
	var top map[string]json.RawMessage
	if json.Unmarshal(body, &top) != nil || top == nil {
		// A "null" (or otherwise non-object) body unmarshals into a nil map;
		// assigning into it would panic. Return it unchanged.
		return body
	}
	marvEntry, err := json.Marshal(map[string]any{
		"type":              dialect.ClearToolUsesEditType,
		"cleared_tool_uses": cleared,
	})
	if err != nil {
		return body
	}
	// Merge into an existing applied_edits array when the answer carries one;
	// otherwise start a fresh array. A context_management that is not an
	// object, or an applied_edits that is not an array, is replaced by the
	// fresh report rather than merged (unreachable with a conforming Anthropic
	// upstream response; only a non-object BODY is left untouched).
	if rawCM, ok := top["context_management"]; ok {
		var cm map[string]json.RawMessage
		if json.Unmarshal(rawCM, &cm) == nil && cm != nil {
			if rawEdits, ok := cm["applied_edits"]; ok {
				var existing []json.RawMessage
				if json.Unmarshal(rawEdits, &existing) == nil {
					merged, err := json.Marshal(append(existing, marvEntry))
					if err != nil {
						return body
					}
					cm["applied_edits"] = merged
					outCM, err := json.Marshal(cm)
					if err != nil {
						return body
					}
					top["context_management"] = outCM
					out, err := json.Marshal(top)
					if err != nil {
						return body
					}
					return out
				}
			}
		}
	}
	report, err := json.Marshal(map[string]any{
		"context_management": map[string]any{
			"applied_edits": []json.RawMessage{marvEntry},
		},
	})
	if err != nil {
		return body
	}
	var patch map[string]json.RawMessage
	if json.Unmarshal(report, &patch) != nil {
		return body
	}
	for k, v := range patch {
		top[k] = v
	}
	out, err := json.Marshal(top)
	if err != nil {
		return body
	}
	return out
}
