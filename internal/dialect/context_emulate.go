package dialect

import (
	"bytes"
	"encoding/json"
	"fmt"

	"github.com/mwpastore/marv/internal/tokenest"
)

// ToolResultClearedMarker is the one fixed marker a cleared tool result's
// content becomes (WI-16, design section 6). It is defined once and is part of
// marv's documented output vocabulary: a block already carrying it is never
// cleared again, and clients may rely on the exact string.
const ToolResultClearedMarker = "[tool result cleared by marv context management]"

// minClearableResultBytes is the "~48 bytes" floor: clearing a result whose
// original content is smaller saves less than the marker explains.
const minClearableResultBytes = 48

// ClearToolUsesEditType is the Anthropic wire string of the only strategy
// marv emulates (design section 4: clear_thinking is excluded, compaction is
// a different feature). Exported so consumers that synthesise applied_edits
// reports name the same wire string instead of hardcoding it.
const ClearToolUsesEditType = "clear_tool_uses_20250919"

// ContextEmulateOptions is the route configuration the emulation pass reads.
// Every field is a pure input: the pass is a deterministic function of the
// incoming body plus these values, so a replay (including after a restart) is
// byte-identical. It keeps no state and claims no monotonicity across a
// conversation: the keep window slides, so a result kept on turn t becomes
// eligible on turn t+1 (design section 6).
type ContextEmulateOptions struct {
	// Wire is the shape of the body being forwarded: Anthropic
	// (/v1/messages, tool_result blocks) or OpenAI (/v1/chat/completions,
	// role:"tool" messages). Any other value is an error.
	Wire string
	// ClearInputs empties the input side (tool_use.input on the Anthropic wire,
	// tool_calls[].function.arguments on the OpenAI wire) of every cleared
	// result. It is set ONLY when the client's edit asked clear_tool_inputs:
	// the mode-on default ask (no client context_management at all) clears
	// content but does NOT clear inputs.
	ClearInputs bool
	// ClearAtLeast is the client edit's clear_at_least value in tokens (0 when
	// the client sent none). The sweep floor is max(ClearAtLeast, FloorTokens,
	// FloorPct of the window).
	ClearAtLeast int
	// KeepRecent is how many of the newest completed tool results survive a
	// sweep (route default 3). A client edit's keep overrides it when stated.
	KeepRecent int
	// TargetPct is the fraction of the context window a sweep clears down to.
	TargetPct int
	// GatePct is the managed column's firing gate: the sweep runs only when the
	// estimated context is at least this fraction of the window. 0 means no
	// gate (the local column).
	GatePct int
	// FloorTokens is the local column's minimum gain per sweep, in tokens.
	FloorTokens int
	// FloorPct is the managed column's minimum gain per sweep, as a fraction of
	// the window.
	FloorPct int
	// Window is the resolved context window (context_window / max_input_tokens)
	// in tokens. 0 means unknown: no gate and no target — every eligible result
	// outside the keep window clears and the token floor is the only bound.
	Window int
	// EstimatedInput is the existing tokenest estimate of the incoming body's
	// input tokens (0 when not computed).
	EstimatedInput int
}

// ContextEmulateResult reports what the pass did. Body is the rewritten body,
// or the input body unchanged when nothing was cleared or the sweep was
// skipped.
type ContextEmulateResult struct {
	Body        []byte
	Changed     bool
	Cleared     int    // tool results whose content was replaced with the marker
	FreedTokens int    // estimated tokens the cleared results' original content carried
	Skipped     string // "" when a sweep ran; else the skip reason (below_gate, below_floor, below_target)
}

// ContextEmulateAsk is what marv emulates from a client's context_management
// edit, or from the route's mode-on default ask when the client sent none.
type ContextEmulateAsk struct {
	Requested    bool // the client (or the route default) asked clear_tool_uses
	ClearInputs  bool // clear_tool_inputs was asked
	ClearAtLeast int  // clear_at_least value in tokens (0 when unstated)
	Keep         int  // client keep value (0 when unstated; the route default applies)
	HasKeep      bool
}

// ParseContextEmulateAsk reads the client's clear_tool_uses_20250919 edit from
// a request body (the edit rides in the Anthropic-shaped context_management
// object on either wire). A malformed body or edit yields a zero ask —
// emulation then runs on route defaults only; it never fails the request.
func ParseContextEmulateAsk(body []byte) ContextEmulateAsk {
	var top struct {
		ContextManagement struct {
			Edits []json.RawMessage `json:"edits"`
		} `json:"context_management"`
	}
	if json.Unmarshal(body, &top) != nil {
		return ContextEmulateAsk{}
	}
	ask := ContextEmulateAsk{}
	for _, e := range top.ContextManagement.Edits {
		var edit struct {
			Type           string          `json:"type"`
			ClearToolInput *bool           `json:"clear_tool_inputs"`
			ClearAtLeast   json.RawMessage `json:"clear_at_least"`
			Keep           json.RawMessage `json:"keep"`
		}
		if json.Unmarshal(e, &edit) != nil || edit.Type != ClearToolUsesEditType {
			continue
		}
		ask.Requested = true
		if edit.ClearToolInput != nil {
			ask.ClearInputs = *edit.ClearToolInput
		}
		if n, ok := contextEditNumericValue(edit.ClearAtLeast); ok {
			ask.ClearAtLeast = n
		}
		if n, ok := contextEditNumericValue(edit.Keep); ok {
			ask.Keep = n
			ask.HasKeep = true
		}
	}
	return ask
}

// contextEditNumericValue reads the value of a {type, value} edit field object.
func contextEditNumericValue(raw json.RawMessage) (int, bool) {
	if len(bytes.TrimSpace(raw)) == 0 {
		return 0, false
	}
	var v struct {
		Value json.RawMessage `json:"value"`
	}
	if json.Unmarshal(raw, &v) != nil || len(bytes.TrimSpace(v.Value)) == 0 {
		return 0, false
	}
	var n float64
	if json.Unmarshal(v.Value, &n) != nil || n <= 0 {
		return 0, false
	}
	return int(n), true
}

// toolResultRef is one tool result found in the body, in conversation order.
type toolResultRef struct {
	msgIdx   int             // message carrying the result
	blockIdx int             // Anthropic: index in the message content array (OpenAI: unused)
	content  json.RawMessage // original content, verbatim
	tokens   int             // tokenest estimate of the original content
	running  bool            // status "running" (Anthropic wire only)
	inputRef *toolInputRef   // the paired tool_use / tool_call carrying the input side
}

// toolInputRef locates the input side of a tool result: the tool_use block in
// an Anthropic message content array, or the tool_calls[] entry of an OpenAI
// assistant message.
type toolInputRef struct {
	msgIdx   int
	blockIdx int // Anthropic: content block index
	callIdx  int // OpenAI: tool_calls index
}

// EmulateToolResultClear is the WI-16 emulation pass: a pure, deterministic
// function of the request body plus the route configuration. It replaces the
// content of old completed tool results with ToolResultClearedMarker, keeping
// message count, role order and ids untouched. It never touches the newest
// completed result, a status:"running" call, a result whose original content
// is under ~48 bytes, or a block already carrying the marker.
//
// The sweep is gated on the emulatable mass outside the keep window clearing
// max(ClearAtLeast, FloorTokens, FloorPct of the window); the managed column's
// GatePct additionally requires the estimated context to be at least that
// fraction of the window. The floor bounds the gain PER SWEEP and does not
// pace the gate: a stateless pass over a transcript parked above the gate
// sweeps every turn until the deferred cleared-id cache (WI-09) lands.
//
// Any parse error is returned so the caller can send the body unchanged, log,
// and record the failure: emulation never fails the request.
func EmulateToolResultClear(body []byte, opts ContextEmulateOptions) (ContextEmulateResult, error) {
	unchanged := ContextEmulateResult{Body: body}
	if opts.Wire != Anthropic && opts.Wire != OpenAI {
		return unchanged, fmt.Errorf("context emulation: unsupported wire %q", opts.Wire)
	}
	var top map[string]json.RawMessage
	if err := json.Unmarshal(body, &top); err != nil {
		return unchanged, fmt.Errorf("context emulation: parse request: %w", err)
	}
	msgsRaw, ok := top["messages"]
	if !ok {
		return unchanged, fmt.Errorf("context emulation: request has no messages")
	}
	var msgs []json.RawMessage
	if err := json.Unmarshal(msgsRaw, &msgs); err != nil {
		return unchanged, fmt.Errorf("context emulation: parse messages: %w", err)
	}

	est := tokenest.New()
	results := scanToolResults(msgs, opts.Wire, est)

	// Completed results, in conversation order. A status:"running" call is
	// never touched (Anthropic wire only; the OpenAI path has no equivalent).
	var completed []int
	for i, r := range results {
		if !r.running {
			completed = append(completed, i)
		}
	}
	if len(completed) == 0 {
		return unchanged, nil
	}

	// Keep window: the newest max(KeepRecent, 1) completed results survive. The
	// newest completed result is never touched, whatever KeepRecent says.
	keep := max(opts.KeepRecent, 1)
	protected := make(map[int]bool, keep+1)
	for _, i := range completed[max(0, len(completed)-keep):] {
		protected[i] = true
	}
	protected[completed[len(completed)-1]] = true

	// Eligible: outside the keep window, content at least ~48 bytes, and not
	// already carrying the marker. Oldest first.
	var eligible []int
	for _, i := range completed {
		if protected[i] {
			continue
		}
		r := results[i]
		if len(bytes.TrimSpace(r.content)) < minClearableResultBytes {
			continue
		}
		if bytes.Contains(r.content, []byte(ToolResultClearedMarker)) {
			continue
		}
		eligible = append(eligible, i)
	}
	if len(eligible) == 0 {
		return unchanged, nil
	}

	// Sweep gates. The floor is the maximum of the client's clear_at_least and
	// the route's column floor; the emulatable mass outside the keep window
	// must clear it. The managed column's gate must also be met. The floor
	// bounds the gain per sweep; it does not pace the gate.
	floor := opts.ClearAtLeast
	if opts.FloorTokens > floor {
		floor = opts.FloorTokens
	}
	if opts.FloorPct > 0 && opts.Window > 0 {
		if n := opts.FloorPct * opts.Window / 100; n > floor {
			floor = n
		}
	}
	mass := 0
	for _, i := range eligible {
		mass += results[i].tokens
	}
	if opts.GatePct > 0 && opts.Window > 0 && opts.EstimatedInput*100 < opts.GatePct*opts.Window {
		return ContextEmulateResult{Body: body, Skipped: "below_gate"}, nil
	}
	if mass < floor {
		return ContextEmulateResult{Body: body, Skipped: "below_floor"}, nil
	}

	// Clear down to TargetPct of the window: oldest results first until the
	// estimate reaches the target, or every eligible result when the window is
	// unknown. The gain must still clear the floor, so a sweep that would free
	// almost nothing is skipped rather than paying a cache rewrite.
	clearSet := eligible
	if opts.Window > 0 && opts.TargetPct > 0 {
		target := opts.TargetPct * opts.Window / 100
		if opts.EstimatedInput <= target {
			return ContextEmulateResult{Body: body, Skipped: "below_target"}, nil
		}
		clearSet = nil
		freed := 0
		for _, i := range eligible {
			if opts.EstimatedInput-freed <= target {
				break
			}
			clearSet = append(clearSet, i)
			freed += results[i].tokens
		}
		if len(clearSet) == 0 {
			return ContextEmulateResult{Body: body, Skipped: "below_target"}, nil
		}
		if freed < floor {
			return ContextEmulateResult{Body: body, Skipped: "below_floor"}, nil
		}
	}

	// Rewrite: only the selected tool-result content changes, to the one
	// marker; with ClearInputs the paired tool_use.input / tool_calls
	// arguments are emptied too. Untouched messages keep their original bytes;
	// a changed message is re-encoded from its raw fields with only those
	// values replaced, so key order and every other field survive.
	contentEdits := make(map[int]map[int]struct{}) // msgIdx -> Anthropic block indices
	wholeMsgEdits := make(map[int]struct{})        // OpenAI: tool messages rewritten whole
	inputEdits := make(map[int][]int)              // msgIdx -> Anthropic tool_use block / OpenAI tool_calls indices
	freed := 0
	for _, i := range clearSet {
		r := results[i]
		freed += r.tokens
		if opts.Wire == OpenAI {
			wholeMsgEdits[r.msgIdx] = struct{}{}
		} else {
			if contentEdits[r.msgIdx] == nil {
				contentEdits[r.msgIdx] = map[int]struct{}{}
			}
			contentEdits[r.msgIdx][r.blockIdx] = struct{}{}
		}
	}
	// Input side: empty the paired tool_use.input / tool_calls arguments when
	// the client asked clear_tool_inputs.
	if opts.ClearInputs {
		for _, i := range clearSet {
			ref := results[i].inputRef
			if ref == nil {
				continue
			}
			// Exactly one of blockIdx (Anthropic) / callIdx (OpenAI) is set per wire.
			inputEdits[ref.msgIdx] = append(inputEdits[ref.msgIdx], ref.blockIdx+ref.callIdx)
		}
	}

	out := make([]json.RawMessage, len(msgs))
	copy(out, msgs)
	for msgIdx, blocks := range contentEdits {
		changed, err := clearAnthropicMessage(msgs[msgIdx], blocks, inputEdits[msgIdx])
		if err != nil {
			return unchanged, err
		}
		if changed != nil {
			out[msgIdx] = changed
		}
	}
	for msgIdx := range wholeMsgEdits {
		changed, err := clearOpenAIMessage(msgs[msgIdx])
		if err != nil {
			return unchanged, err
		}
		out[msgIdx] = changed
	}
	for msgIdx, idxs := range inputEdits {
		if opts.Wire == Anthropic {
			if _, isContentEdit := contentEdits[msgIdx]; isContentEdit {
				continue // already re-encoded with its input edits above
			}
			changed, err := emptyAnthropicInputs(msgs[msgIdx], idxs)
			if err != nil {
				return unchanged, err
			}
			if changed != nil {
				out[msgIdx] = changed
			}
		} else {
			changed, err := emptyOpenAIArguments(msgs[msgIdx], idxs)
			if err != nil {
				return unchanged, err
			}
			if changed != nil {
				out[msgIdx] = changed
			}
		}
	}

	newMsgs, err := marshalNoEscapeHTML(out)
	if err != nil {
		return unchanged, fmt.Errorf("context emulation: re-encode messages: %w", err)
	}
	top["messages"] = newMsgs
	newBody, err := marshalNoEscapeHTML(top)
	if err != nil {
		return unchanged, fmt.Errorf("context emulation: re-encode request: %w", err)
	}
	return ContextEmulateResult{Body: newBody, Changed: true, Cleared: len(clearSet), FreedTokens: freed}, nil
}

// StripClearToolUsesEdit removes the client's clear_tool_uses_20250919 entry
// from the body's context_management.edits, so an emulated route's upstream
// cannot act on the same edit a second time (design section 4.1, rule 2). When
// no edits remain, the context_management key is removed entirely: an empty
// edits array is not a valid ask. Other entries (clear_thinking, compact) and
// every other field survive untouched. A body without the field, or one that
// does not parse, is returned unchanged.
func StripClearToolUsesEdit(body []byte) []byte {
	var top map[string]json.RawMessage
	if json.Unmarshal(body, &top) != nil {
		return body
	}
	rawCM, ok := top["context_management"]
	if !ok {
		return body
	}
	var cm map[string]json.RawMessage
	if json.Unmarshal(rawCM, &cm) != nil {
		return body
	}
	editsRaw, ok := cm["edits"]
	if !ok {
		return body
	}
	var edits []json.RawMessage
	if json.Unmarshal(editsRaw, &edits) != nil {
		return body
	}
	kept := make([]json.RawMessage, 0, len(edits))
	removed := false
	for _, e := range edits {
		var obj struct {
			Type string `json:"type"`
		}
		if json.Unmarshal(e, &obj) == nil && obj.Type == ClearToolUsesEditType {
			removed = true
			continue
		}
		kept = append(kept, e)
	}
	if !removed {
		return body
	}
	if len(kept) == 0 {
		delete(top, "context_management")
	} else {
		keptRaw, err := marshalNoEscapeHTML(kept)
		if err != nil {
			return body
		}
		cm["edits"] = keptRaw
		newCM, err := marshalNoEscapeHTML(cm)
		if err != nil {
			return body
		}
		top["context_management"] = newCM
	}
	out, err := marshalNoEscapeHTML(top)
	if err != nil {
		return body
	}
	return out
}

// scanToolResults walks the messages and returns every tool result in
// conversation order, paired with the tool_use / tool_call that carries its
// input side. Unparseable messages contribute nothing: the pass is tolerant of
// shapes it does not know and never fails on them.
func scanToolResults(msgs []json.RawMessage, wire string, est *tokenest.Estimator) []toolResultRef {
	inputs := map[string]*toolInputRef{}
	var results []toolResultRef
	for mi, raw := range msgs {
		var msg struct {
			Role      string          `json:"role"`
			Content   json.RawMessage `json:"content"`
			ToolCalls json.RawMessage `json:"tool_calls"`
		}
		if json.Unmarshal(raw, &msg) != nil {
			continue
		}
		if wire == OpenAI {
			// Input side: tool_calls[].function.arguments on assistant messages.
			if len(msg.ToolCalls) > 0 {
				var calls []json.RawMessage
				if json.Unmarshal(msg.ToolCalls, &calls) == nil {
					for ci, c := range calls {
						var call struct {
							ID string `json:"id"`
						}
						if json.Unmarshal(c, &call) == nil && call.ID != "" {
							inputs[call.ID] = &toolInputRef{msgIdx: mi, callIdx: ci}
						}
					}
				}
			}
			// Target: role:"tool" messages matched by tool_call_id.
			if msg.Role == "tool" && len(msg.Content) > 0 {
				var full struct {
					ToolCallID string `json:"tool_call_id"`
				}
				id := ""
				if json.Unmarshal(raw, &full) == nil {
					id = full.ToolCallID
				}
				results = append(results, toolResultRef{
					msgIdx:   mi,
					content:  msg.Content,
					tokens:   estimateContentTokens(msg.Content, est),
					inputRef: inputs[id],
				})
			}
			continue
		}
		// Anthropic wire: content is (usually) an array of blocks. tool_use
		// blocks carry the input side and a status; tool_result blocks are the
		// targets.
		var blocks []json.RawMessage
		if len(msg.Content) == 0 || json.Unmarshal(msg.Content, &blocks) != nil {
			continue
		}
		for bi, b := range blocks {
			var blk struct {
				Type   string `json:"type"`
				ID     string `json:"id"`
				Status string `json:"status"`
			}
			if json.Unmarshal(b, &blk) != nil {
				continue
			}
			switch blk.Type {
			case "tool_use":
				if blk.ID != "" {
					inputs[blk.ID] = &toolInputRef{msgIdx: mi, blockIdx: bi}
				}
			case "tool_result":
				var res struct {
					ToolUseID string          `json:"tool_use_id"`
					Content   json.RawMessage `json:"content"`
					Status    string          `json:"status"`
				}
				if json.Unmarshal(b, &res) == nil {
					results = append(results, toolResultRef{
						msgIdx:   mi,
						blockIdx: bi,
						content:  res.Content,
						tokens:   estimateContentTokens(res.Content, est),
						running:  res.Status == "running" || blk.Status == "running",
						inputRef: inputs[res.ToolUseID],
					})
				}
			}
		}
	}
	return results
}

// estimateContentTokens estimates the tokens a tool result's content carries:
// the string itself, or the text of its blocks concatenated. Precision is not
// the point — the estimate gates and bounds the sweep, and the same tokenest
// machinery the router already uses is what the design prescribes.
func estimateContentTokens(content json.RawMessage, est *tokenest.Estimator) int {
	if len(content) == 0 {
		return 0
	}
	var s string
	if json.Unmarshal(content, &s) == nil {
		return est.EstimateText(s)
	}
	var blocks []struct {
		Type string `json:"type"`
		Text string `json:"text"`
	}
	if json.Unmarshal(content, &blocks) == nil {
		text := ""
		for _, b := range blocks {
			text += b.Text
		}
		return est.EstimateText(text)
	}
	return est.EstimateText(string(content))
}

// clearAnthropicMessage replaces the content of the selected tool_result
// blocks with the marker and empties the input of the selected tool_use
// blocks. It returns nil when the message could not be parsed (the caller
// then treats it as an error of the whole pass, never a partial rewrite).
func clearAnthropicMessage(raw json.RawMessage, blocks map[int]struct{}, inputIdxs []int) (json.RawMessage, error) {
	var msg map[string]json.RawMessage
	if err := json.Unmarshal(raw, &msg); err != nil {
		return nil, fmt.Errorf("context emulation: parse message: %w", err)
	}
	marker, err := marshalNoEscapeHTML(ToolResultClearedMarker)
	if err != nil {
		return nil, fmt.Errorf("context emulation: encode marker: %w", err)
	}
	var rawBlocks []json.RawMessage
	if err := json.Unmarshal(msg["content"], &rawBlocks); err != nil {
		return nil, fmt.Errorf("context emulation: parse content blocks: %w", err)
	}
	for bi := range blocks {
		if bi < 0 || bi >= len(rawBlocks) {
			continue
		}
		rawBlocks[bi] = replaceBlockField(rawBlocks[bi], "content", marker)
	}
	for _, bi := range inputIdxs {
		if bi < 0 || bi >= len(rawBlocks) {
			continue
		}
		rawBlocks[bi] = replaceBlockField(rawBlocks[bi], "input", json.RawMessage(`{}`))
	}
	encoded, err := marshalNoEscapeHTML(rawBlocks)
	if err != nil {
		return nil, fmt.Errorf("context emulation: re-encode content: %w", err)
	}
	msg["content"] = encoded
	return marshalNoEscapeHTML(msg)
}

// clearOpenAIMessage replaces a role:"tool" message's content with the marker.
func clearOpenAIMessage(raw json.RawMessage) (json.RawMessage, error) {
	var msg map[string]json.RawMessage
	if err := json.Unmarshal(raw, &msg); err != nil {
		return nil, fmt.Errorf("context emulation: parse message: %w", err)
	}
	marker, err := marshalNoEscapeHTML(ToolResultClearedMarker)
	if err != nil {
		return nil, fmt.Errorf("context emulation: encode marker: %w", err)
	}
	msg["content"] = marker
	return marshalNoEscapeHTML(msg)
}

// emptyAnthropicInputs empties the input of the selected tool_use blocks.
func emptyAnthropicInputs(raw json.RawMessage, idxs []int) (json.RawMessage, error) {
	var msg map[string]json.RawMessage
	if err := json.Unmarshal(raw, &msg); err != nil {
		return nil, fmt.Errorf("context emulation: parse message: %w", err)
	}
	var rawBlocks []json.RawMessage
	if err := json.Unmarshal(msg["content"], &rawBlocks); err != nil {
		return nil, fmt.Errorf("context emulation: parse content blocks: %w", err)
	}
	changed := false
	for _, bi := range idxs {
		if bi < 0 || bi >= len(rawBlocks) {
			continue
		}
		rawBlocks[bi] = replaceBlockField(rawBlocks[bi], "input", json.RawMessage(`{}`))
		changed = true
	}
	if !changed {
		return nil, nil
	}
	encoded, err := marshalNoEscapeHTML(rawBlocks)
	if err != nil {
		return nil, fmt.Errorf("context emulation: re-encode content: %w", err)
	}
	msg["content"] = encoded
	return marshalNoEscapeHTML(msg)
}

// emptyOpenAIArguments empties the arguments of the selected tool_calls
// entries (an assistant message) to "{}".
func emptyOpenAIArguments(raw json.RawMessage, idxs []int) (json.RawMessage, error) {
	var msg map[string]json.RawMessage
	if err := json.Unmarshal(raw, &msg); err != nil {
		return nil, fmt.Errorf("context emulation: parse message: %w", err)
	}
	var calls []json.RawMessage
	if err := json.Unmarshal(msg["tool_calls"], &calls); err != nil {
		return nil, fmt.Errorf("context emulation: parse tool_calls: %w", err)
	}
	changed := false
	for _, ci := range idxs {
		if ci < 0 || ci >= len(calls) {
			continue
		}
		var call map[string]json.RawMessage
		if json.Unmarshal(calls[ci], &call) != nil {
			continue
		}
		var fn map[string]json.RawMessage
		if json.Unmarshal(call["function"], &fn) != nil {
			continue
		}
		fn["arguments"] = json.RawMessage(`"{}"`)
		encodedFn, err := marshalNoEscapeHTML(fn)
		if err != nil {
			return nil, fmt.Errorf("context emulation: re-encode function: %w", err)
		}
		call["function"] = encodedFn
		encodedCall, err := marshalNoEscapeHTML(call)
		if err != nil {
			return nil, fmt.Errorf("context emulation: re-encode tool_call: %w", err)
		}
		calls[ci] = encodedCall
		changed = true
	}
	if !changed {
		return nil, nil
	}
	encoded, err := marshalNoEscapeHTML(calls)
	if err != nil {
		return nil, fmt.Errorf("context emulation: re-encode tool_calls: %w", err)
	}
	msg["tool_calls"] = encoded
	return marshalNoEscapeHTML(msg)
}

// replaceBlockField swaps one top-level field of a JSON object block, leaving
// every other field's bytes untouched. An unparseable block is returned as-is.
func replaceBlockField(block json.RawMessage, field string, value json.RawMessage) json.RawMessage {
	var obj map[string]json.RawMessage
	if json.Unmarshal(block, &obj) != nil {
		return block
	}
	obj[field] = value
	out, err := marshalNoEscapeHTML(obj)
	if err != nil {
		return block
	}
	return out
}
