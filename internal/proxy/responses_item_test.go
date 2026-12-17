package proxy

import (
	"context"
	"fmt"
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/mwpastore/marv/internal/store"
	"github.com/mwpastore/marv/internal/store/storetest"
	"github.com/mwpastore/marv/internal/telemetry"
	"github.com/mwpastore/marv/internal/tokenest"
)

// refs is an input that names the given items and goes on.
func refs(ids ...string) string {
	var b strings.Builder
	b.WriteString(`[{"role":"user","content":"hi"}`)
	for _, id := range ids {
		fmt.Fprintf(&b, `,{"type":"item_reference","id":%q}`, id)
	}
	b.WriteString(`,{"role":"user","content":"more"}]`)
	return b.String()
}

// Follow-ups that name items go where the items are, as the Vercel AI SDK sends them: all of
// the conversation's, with (version 5) or without (6 and 7) the tool calls.
func TestItemReferencesFollowTheirUpstream(t *testing.T) {
	for _, stream := range []bool{false, true} {
		for _, withCalls := range []bool{false, true} {
			t.Run(fmt.Sprintf("stream=%v calls=%v", stream, withCalls), func(t *testing.T) {
				h := newStateHarness(t)
				h.multi.down.Store(true)
				first := h.post("vk-a", fmt.Sprintf(`{"model":"virtual/auto","input":"tool","stream":%v}`, stream))
				if first.status != http.StatusOK || first.model != "other/m" {
					t.Fatalf("first turn: %d model=%q %s", first.status, first.model, first.body)
				}
				h.multi.down.Store(false)
				multiBefore := h.multi.hits()

				named := []string{"rs_other_1"}
				if withCalls {
					named = append(named, "fc_other_1_a", "fc_other_1_b")
				}
				for turn := 2; turn < 5; turn++ {
					a := h.post("vk-a", fmt.Sprintf(`{"model":"virtual/auto","input":%s,"stream":%v}`, refs(named...), stream))
					if a.status != http.StatusOK || a.model != "other/m" {
						t.Fatalf("turn %d: %d model=%q %s", turn, a.status, a.model, a.body)
					}
					if rec := h.lastRecord(); rec.StatePin != telemetry.StatePinTargetKey || rec.StateRefusal != "" {
						t.Fatalf("turn %d: state_pin=%q state_refusal=%q", turn, rec.StatePin, rec.StateRefusal)
					}
					named = append(named, fmt.Sprintf("rs_other_%d", turn), fmt.Sprintf("msg_other_%d", turn))
				}
				if h.multi.hits() != multiBefore {
					t.Fatal("a follow-up was offered to the virtual model's primary")
				}
			})
		}
	}
}

func TestItemReferencesStayOnTheCreatingKey(t *testing.T) {
	h := newStateHarness(t)
	h.post("vk-a", `{"model":"multi/m","input":"hi"}`)
	for turn := 2; turn < 7; turn++ {
		a := h.post("vk-a", fmt.Sprintf(`{"model":"multi/m","input":%s}`, refs(fmt.Sprintf("msg_multi_%d", turn-1))))
		if a.status != http.StatusOK || h.lastRecord().StatePin != telemetry.StatePinKey {
			t.Fatalf("turn %d: %d state_pin=%q %s", turn, a.status, h.lastRecord().StatePin, a.body)
		}
	}
}

func TestItemReferencesMarvDoesNotKnow(t *testing.T) {
	h := newStateHarness(t)
	h.post("vk-a", `{"model":"other/m","input":"hi"}`)
	h.post("vk-a", `{"model":"other/m","input":"hi","store":false}`)
	post := func(key, model, input string) stateAnswer {
		return h.post(key, fmt.Sprintf(`{"model":%q,"input":%s}`, model, input))
	}
	refused := func(what string, a stateAnswer, reason string) {
		t.Helper()
		if rec := h.lastRecord(); a.status != http.StatusBadRequest || rec.StateRefusal != reason {
			t.Errorf("%s: %d state_refusal=%q %s, want 400 %q", what, a.status, rec.StateRefusal, a.body, reason)
		}
	}
	refused("never seen", post("vk-a", "virtual/auto", refs("msg_elsewhere")), telemetry.StateRefusalItemReference)
	refused("not stored", post("vk-a", "virtual/auto", refs("msg_other_2")), telemetry.StateRefusalItemReference)
	refused("no ID", post("vk-a", "virtual/auto", `[{"type":"item_reference"}]`), telemetry.StateRefusalItemReference)
	refused("another virtual key's", post("vk-b", "virtual/auto", refs("msg_other_1")), telemetry.StateRefusalItemReference)
	refused("held by a target the model does not route to", post("vk-a", "virtual/multi-only", refs("msg_other_1")), telemetry.StateRefusalNotRouted)

	if a := post("vk-a", "virtual/auto:local-only", refs("msg_other_1")); a.status != http.StatusForbidden {
		t.Errorf("local-only: %d %s, want 403", a.status, a.body)
	}
	// Marv need not know them all: here the last is the client's own, or was never relayed.
	h.other.own("msg_elsewhere", "ko")
	if a := post("vk-a", "virtual/auto", refs("msg_other_1", "msg_elsewhere")); a.status != http.StatusOK || a.model != "other/m" {
		t.Errorf("with an older one known: %d model=%q %s", a.status, a.model, a.body)
	}
}

// An upstream that accepts a reference has shown that it holds the item.
func TestItemReferenceIsLearnedWhenAccepted(t *testing.T) {
	h := newStateHarness(t)
	h.other.own("msg_old", "ko")
	if a := h.post("vk-a", `{"model":"other/m","input":`+refs("msg_old")+`}`); a.status != http.StatusOK {
		t.Fatalf("concrete model: %d %s", a.status, a.body)
	}
	st, ok := h.state("a", store.ResponseStateItem, "msg_old")
	if !ok || st.TargetID != "other/m" || st.Tokens != 0 {
		t.Fatalf("state = %+v %v, want other/m with no size", st, ok)
	}
	if a := h.post("vk-a", `{"model":"virtual/auto","input":`+refs("msg_old")+`}`); a.status != http.StatusOK || a.model != "other/m" {
		t.Fatalf("virtual model: %d model=%q %s", a.status, a.model, a.body)
	}
	// Of several, the last.
	h.other.own("msg_a", "ko")
	h.other.own("msg_b", "ko")
	h.post("vk-a", `{"model":"other/m","input":`+refs("msg_a", "msg_b")+`}`)
	_, a := h.state("a", store.ResponseStateItem, "msg_a")
	if _, b := h.state("a", store.ResponseStateItem, "msg_b"); a || !b {
		t.Fatalf("learned msg_a: %v, msg_b: %v; want only msg_b", a, b)
	}
	// Not in place of an entry that has a size.
	h.post("vk-a", `{"model":"other/m","input":"hi"}`)
	last := "msg_other_4"
	h.post("vk-a", `{"model":"other/m","input":`+refs(last)+`}`)
	if st, _ := h.state("a", store.ResponseStateItem, last); st.Tokens != 5000 {
		t.Fatalf("size = %d, want the 5000 reported", st.Tokens)
	}
}

func TestLookupResponsesStateOrder(t *testing.T) {
	h := newStateHarness(t)
	ctx := context.Background()
	for kind, ids := range map[string][]string{
		store.ResponseStateResponse: {"resp"}, store.ResponseStateConversation: {"conv"}, store.ResponseStateItem: {"old", "new"},
	} {
		for _, id := range ids {
			h.server.router.ResponseStates().Set(ctx, store.ResponseStateKey{VirtualKeyID: "a", Kind: kind, ID: id}, store.ResponseState{TargetID: id})
		}
	}
	for _, tc := range []struct {
		prev, conv string
		items      []string
		want       string
	}{
		{"resp", "conv", []string{"new"}, "resp"},
		{"gone", "conv", []string{"new"}, "conv"},
		{"gone", "gone", []string{"old", "new", "gone"}, "new"},
		{"", "", []string{"new", "old"}, "old"},
		{"", "", []string{"resp", "conv"}, ""}, // of another kind
	} {
		var ins tokenest.Inspection
		ins.Responses.PreviousResponseID, ins.Responses.ConversationID, ins.Responses.ItemReferences = tc.prev, tc.conv, tc.items
		if st, _ := h.server.lookupResponsesState(ctx, "a", ins); st.TargetID != tc.want {
			t.Errorf("%+v: found %q", tc, st.TargetID)
		}
	}
}

// Unknown items must not add up to a long wait for a slow backend.
func TestLookupResponsesStateIsBounded(t *testing.T) {
	slow := &storetest.Fault{}
	slow.Set(nil, 40*time.Millisecond, false)
	st := store.NewMemory(0, 0, 0, 0).WithBackends(store.Backends{
		ResponseStates: storetest.FaultyResponseStates{ResponseStateBackend: storetest.NewResponseStateBackend(time.Hour), Fault: slow},
	}, store.AdapterOptions{ReadTimeout: time.Second})
	defer func() { _ = st.Close(context.Background()) }()
	h := newStateHarnessWithStore(t, st)
	var ins tokenest.Inspection
	for i := range 50 {
		ins.Responses.ItemReferences = append(ins.Responses.ItemReferences, fmt.Sprint(i))
	}
	start := time.Now()
	if _, ok := h.server.lookupResponsesState(context.Background(), "a", ins); ok {
		t.Fatal("found")
	}
	if d := time.Since(start); d > time.Second {
		t.Fatalf("took %s", d)
	}
}

func TestObserverForgetsEarlierOutput(t *testing.T) {
	o := &responsesStateObserver{}
	o.noteBody([]byte(`{"id":"resp_1","output":[{"type":"reasoning","id":"r"},{"type":"function_call","id":"f"}]}`))
	o.noteBody([]byte(`{"id":"resp_1","output":[{"type":"message","id":"m"}]}`))
	if o.lastItem != "m" || o.lastNonCall != "" {
		t.Fatalf("last=%q nonCall=%q, want only m", o.lastItem, o.lastNonCall)
	}
}

func TestObserverPicksItems(t *testing.T) {
	for _, tc := range []struct{ output, last, nonCall string }{
		{`[{"type":"reasoning","id":"r"},{"type":"message","id":"m"}]`, "m", ""},
		{`[{"type":"reasoning","id":"r"},{"type":"function_call","id":"f"}]`, "f", "r"},
		{`[{"type":"message","id":"m"},{"type":"custom_tool_call","id":"c"},{"type":"function_call","id":"f"}]`, "f", "m"},
		{`[{"type":"reasoning","id":"r"},{"type":"computer_call","id":"1"},{"type":"local_shell_call","id":"2"},{"type":"shell_call","id":"3"},{"type":"apply_patch_call","id":"4"}]`, "4", "r"},
		{`[{"type":"function_call","id":"e"},{"type":"function_call","id":"f"}]`, "f", ""},
		{`[{"type":"message","id":"m"},{"type":"web_search_call","id":"w"}]`, "w", ""}, // the upstream runs it
		{`[{"type":"reasoning","id":"r"},{"type":"message"},7]`, "r", ""},
		{`[]`, "", ""},
		{`null`, "", ""},
		{`"odd"`, "", ""},
	} {
		o := &responsesStateObserver{}
		o.noteBody([]byte(`{"id":"resp_1","status":"completed","output":` + tc.output + `}`))
		if o.id != "resp_1" || o.lastItem != tc.last || o.lastNonCall != tc.nonCall {
			t.Errorf("%s: id=%q last=%q nonCall=%q, want %q %q", tc.output, o.id, o.lastItem, o.lastNonCall, tc.last, tc.nonCall)
		}
	}
}
