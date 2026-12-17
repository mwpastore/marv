package proxy

import (
	"bytes"
	"context"
	"encoding/json"
	"slices"
	"strings"
	"time"

	"github.com/mwpastore/marv/internal/catalog"
	"github.com/mwpastore/marv/internal/router"
	"github.com/mwpastore/marv/internal/store"
	"github.com/mwpastore/marv/internal/tokenest"
)

// Responses API state (a stored response and its output items, a conversation) is held by
// the upstream under the account of the key that created it. marv remembers which target
// and key served each response and conversation it relays, so that a request continuing one is sent
// back there: with the same key on a provider that has several, and straight to that
// target when the request asks for a virtual model.
//
// The memory is bounded and lost on restart. A request whose state marv does not know
// (created elsewhere, or forgotten), or whose target the requested virtual model is not
// configured to route to, is handled as if there were no such memory: it must name a
// concrete model, and the provider's keys are used in rotation.
//
// Of a response's output items marv remembers only the last, and if that is a tool call the
// client runs, also the last that is not. That is enough for clients that name items by
// item_reference: they resend the whole conversation, and some (the Vercel AI SDK since
// version 6) name everything but such calls.

// lookupResponsesState returns where the state a /v1/responses request continues is held,
// if marv knows. A previous response is the most specific reference, so it wins. Of the items
// the request names, the last one known does: it belongs to the latest response.
func (s *Server) lookupResponsesState(ctx context.Context, virtualKeyID string, ins tokenest.Inspection) (store.ResponseState, bool) {
	states := s.router.ResponseStates()
	if states == nil {
		return store.ResponseState{}, false
	}
	type ref struct{ kind, id string }
	refs := []ref{
		{store.ResponseStateResponse, ins.Responses.PreviousResponseID},
		{store.ResponseStateConversation, ins.Responses.ConversationID},
	}
	for _, id := range slices.Backward(ins.Responses.ItemReferences) {
		refs = append(refs, ref{store.ResponseStateItem, id})
	}
	// Each miss may wait for the store's backend; all of them together must not for long.
	ctx, cancel := context.WithTimeout(ctx, stateLookupTimeout)
	defer cancel()
	for _, ref := range refs {
		if ref.id == "" {
			continue
		}
		if st, ok := states.Get(ctx, store.ResponseStateKey{VirtualKeyID: virtualKeyID, Kind: ref.kind, ID: ref.id}); ok {
			return st, true
		}
	}
	return store.ResponseState{}, false
}

const stateLookupTimeout = 100 * time.Millisecond

// responsesStateObserver picks out of a native Responses API answer what is needed to
// find its state again: the response ID, the last of its output items (see above), the
// conversation it belongs to, whether it was stored, and how large it is.
type responsesStateObserver struct {
	id           string
	lastItem     string
	lastNonCall  string // "" if that is lastItem
	conversation string
	notStored    bool
	failed       bool
	tokens       int
}

// responseStateFields is the part of a Responses API response object the observer reads.
type responseStateFields struct {
	ID           string          `json:"id"`
	Status       string          `json:"status"`
	Store        *bool           `json:"store"`
	Conversation json.RawMessage `json:"conversation"`
	Output       json.RawMessage `json:"output"`
	Usage        *struct {
		TotalTokens int `json:"total_tokens"`
	} `json:"usage"`
}

func (o *responsesStateObserver) note(f responseStateFields) {
	if f.ID != "" {
		o.id = f.ID
	}
	if f.Store != nil {
		o.notStored = !*f.Store
	}
	if f.Status != "" {
		o.failed = f.Status == "failed" || f.Status == "cancelled"
	}
	// An object carrying the ID, or (as a request may spell it) the ID itself.
	var conv struct {
		ID string `json:"id"`
	}
	var convID string
	if len(f.Conversation) > 0 {
		if json.Unmarshal(f.Conversation, &convID) != nil && json.Unmarshal(f.Conversation, &conv) == nil {
			convID = conv.ID
		}
	}
	if convID = strings.TrimSpace(convID); convID != "" {
		o.conversation = convID
	}
	if f.Usage != nil && f.Usage.TotalTokens > 0 {
		o.tokens = f.Usage.TotalTokens
	}
	o.noteItems(f.Output)
}

// noteItems reads a response's output. It is empty until the event that ends a stream.
func (o *responsesStateObserver) noteItems(output json.RawMessage) {
	var items []json.RawMessage
	if json.Unmarshal(output, &items) != nil {
		return
	}
	last := ""
	for _, raw := range slices.Backward(items) {
		var item struct {
			ID   string `json:"id"`
			Type string `json:"type"`
		}
		if json.Unmarshal(raw, &item) != nil || item.ID == "" {
			continue
		}
		clientCall := clientToolCallTypes[item.Type]
		if last == "" {
			last = item.ID
			o.lastItem, o.lastNonCall = last, ""
		} else if !clientCall {
			o.lastNonCall = item.ID
		}
		if !clientCall {
			return
		}
	}
}

// clientToolCallTypes are the output items that ask the client to run a tool.
var clientToolCallTypes = map[string]bool{
	"function_call":    true,
	"custom_tool_call": true,
	"computer_call":    true,
	"local_shell_call": true,
	"shell_call":       true,
	"apply_patch_call": true,
}

// noteBody reads a non-streaming response body.
func (o *responsesStateObserver) noteBody(body []byte) {
	var f responseStateFields
	if json.Unmarshal(body, &f) == nil {
		o.note(f)
	}
}

// Lifecycle events that carry the whole response object. response.created has the ID
// before anything is generated; the terminal events add usage and the final status.
var responsesStateEventTypes = [][]byte{
	[]byte(`"response.created"`),
	[]byte(`"response.completed"`),
	[]byte(`"response.incomplete"`),
	[]byte(`"response.failed"`),
	[]byte(`"response.cancelled"`),
}

// noteLine reads one line of a streamed answer. Only the few lifecycle events are parsed.
func (o *responsesStateObserver) noteLine(line []byte) {
	if o == nil {
		return
	}
	lifecycle := false
	for _, typ := range responsesStateEventTypes {
		if bytes.Contains(line, typ) {
			lifecycle = true
			break
		}
	}
	if !lifecycle {
		return
	}
	trimmed := bytes.TrimSpace(line)
	if !bytes.HasPrefix(trimmed, []byte("data:")) {
		return
	}
	var ev struct {
		Type     string              `json:"type"`
		Response responseStateFields `json:"response"`
	}
	if json.Unmarshal(bytes.TrimSpace(trimmed[len("data:"):]), &ev) != nil {
		return
	}
	switch ev.Type {
	case "response.failed", "response.cancelled":
		// The event decides, whatever status its response object carries.
		ev.Response.Status = strings.TrimPrefix(ev.Type, "response.")
		o.note(ev.Response)
	case "response.created", "response.completed", "response.incomplete":
		o.note(ev.Response)
	}
}

// rememberResponsesState records that cand, reached with upstreamKey, holds the state a
// served /v1/responses request created or continued:
//   - the response it returned and the last of its items, unless it was not stored or failed;
//   - the conversation it belongs to;
//   - the previous response and the last item the request named, which that key has now shown
//     it can see.
//
// It runs once the answer is written, so ctx must not end with the request.
func (s *Server) rememberResponsesState(ctx context.Context, virtualKeyID string, ins tokenest.Inspection, o *responsesStateObserver, cand router.ResolvedTarget, upstreamKey string) {
	states := s.router.ResponseStates()
	if states == nil || o == nil || o.failed {
		return
	}
	st := store.ResponseState{
		TargetID:       cand.CanonicalID,
		ProviderID:     cand.ProviderID,
		KeyFingerprint: catalog.KeyFingerprint(upstreamKey),
		Tokens:         o.tokens,
	}
	key := func(kind, id string) store.ResponseStateKey {
		return store.ResponseStateKey{VirtualKeyID: virtualKeyID, Kind: kind, ID: id}
	}
	if o.id != "" && !o.notStored {
		states.Set(ctx, key(store.ResponseStateResponse, o.id), st)
		for _, id := range []string{o.lastNonCall, o.lastItem} {
			if id != "" {
				states.Set(ctx, key(store.ResponseStateItem, id), st)
			}
		}
	}
	conversation := o.conversation
	if conversation == "" {
		conversation = ins.Responses.ConversationID
	}
	if conversation != "" {
		convState := st
		if convState.Tokens == 0 {
			// This turn reported no size: keep the last one known for the conversation.
			if known, ok := states.Get(ctx, key(store.ResponseStateConversation, conversation)); ok {
				convState.Tokens = known.Tokens
			}
		}
		states.Set(ctx, key(store.ResponseStateConversation, conversation), convState)
	}
	// The size of what the request named is not this response's, and was never reported to
	// marv, so it must not replace an entry that has one.
	named := st
	named.Tokens = 0
	if prev := ins.Responses.PreviousResponseID; prev != "" {
		states.SetIfAbsent(ctx, key(store.ResponseStateResponse, prev), named)
	}
	if refs := ins.Responses.ItemReferences; len(refs) > 0 {
		states.SetIfAbsent(ctx, key(store.ResponseStateItem, refs[len(refs)-1]), named)
	}
}
