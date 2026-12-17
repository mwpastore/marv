package proxy

import (
	"context"
	"errors"
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/mwpastore/marv/internal/catalog"
	"github.com/mwpastore/marv/internal/store"
	"github.com/mwpastore/marv/internal/store/storetest"
)

// newPersistedStateHarness is the state harness with Responses API state also in a backend,
// which holds one response on other/m, as if marv had restarted since.
func newPersistedStateHarness(t *testing.T) (*stateHarness, store.ResponseStateBackend, *storetest.Fault, *store.Store) {
	t.Helper()
	backend, fault := storetest.NewResponseStateBackend(time.Hour), &storetest.Fault{}
	st := store.NewMemory(0, 0, 0, 0).WithBackends(store.Backends{
		ResponseStates: storetest.FaultyResponseStates{ResponseStateBackend: backend, Fault: fault},
	}, store.AdapterOptions{})
	t.Cleanup(func() {
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		_ = st.Close(ctx)
	})
	if err := backend.Set(context.Background(), stateKey("resp_old"), store.ResponseState{
		TargetID: "other/m", ProviderID: "other", KeyFingerprint: catalog.KeyFingerprint("ko"), Tokens: 42, UpdatedAt: time.Now(),
	}); err != nil {
		t.Fatal(err)
	}
	h := newStateHarnessWithStore(t, st)
	h.other.own("resp_old", "ko")
	return h, backend, fault, st
}

func stateKey(id string) store.ResponseStateKey {
	return store.ResponseStateKey{VirtualKeyID: "a", Kind: store.ResponseStateResponse, ID: id}
}

// A continuation finds its target after a restart, and what it learns is stored.
func TestResponsesStateSurvivesRestart(t *testing.T) {
	h, backend, _, st := newPersistedStateHarness(t)
	a := h.post("vk-a", `{"model":"virtual/auto","input":"more","previous_response_id":"resp_old"}`)
	if a.status != http.StatusOK || a.model != "other/m" {
		t.Fatalf("continuation: %d model=%q %s", a.status, a.model, a.body)
	}
	if err := st.Close(context.Background()); err != nil {
		t.Fatal(err)
	}
	if got, ok, _ := backend.Get(context.Background(), stateKey(a.id)); !ok || got.TargetID != "other/m" {
		t.Errorf("the new response was not stored: %+v, %v", got, ok)
	}
	if got, _, _ := backend.Get(context.Background(), stateKey("resp_old")); got.Tokens != 42 {
		t.Errorf("the continued response lost its size: %+v", got)
	}
}

// A request that names a response marv could not look up in time must not replace what is
// stored about it: the size marv knew, for one, is not in the answer.
func TestResponsesStateBackfillDoesNotOverwrite(t *testing.T) {
	backend := unreadable{storetest.NewResponseStateBackend(time.Hour)}
	st := store.NewMemory(0, 0, 0, 0).WithBackends(store.Backends{ResponseStates: backend}, store.AdapterOptions{})
	if err := backend.Set(context.Background(), stateKey("resp_old"), store.ResponseState{TargetID: "other/m", Tokens: 42, UpdatedAt: time.Now()}); err != nil {
		t.Fatal(err)
	}
	h := newStateHarnessWithStore(t, st)
	h.other.own("resp_old", "ko")
	// On the concrete model the request works without the lookup.
	if a := h.post("vk-a", `{"model":"other/m","input":"more","previous_response_id":"resp_old"}`); a.status != http.StatusOK {
		t.Fatalf("%d %s", a.status, a.body)
	}
	if err := st.Close(context.Background()); err != nil {
		t.Fatal(err)
	}
	if got, ok, _ := backend.ResponseStateBackend.Get(context.Background(), stateKey("resp_old")); !ok || got.Tokens != 42 {
		t.Errorf("stored entry = %+v, %v, want the original", got, ok)
	}
}

// unreadable is a backend whose reads fail but whose writes work.
type unreadable struct{ store.ResponseStateBackend }

func (unreadable) Get(context.Context, store.ResponseStateKey) (store.ResponseState, bool, error) {
	return store.ResponseState{}, false, errors.New("timed out")
}

// State from a backend is held to the same rules as state marv just learned: it cannot take
// a request out of the requested model's route tree, or out of :local-only.
func TestResponsesStateFromBackendIsNotTrusted(t *testing.T) {
	h, _, _, _ := newPersistedStateHarness(t)
	for body, want := range map[string]int{
		`{"model":"virtual/multi-only","input":"more","previous_response_id":"resp_old"}`:      http.StatusBadRequest,
		`{"model":"virtual/auto:local-only","input":"more","previous_response_id":"resp_old"}`: http.StatusForbidden,
	} {
		if a := h.post("vk-a", body); a.status != want {
			t.Errorf("%s: %d %s, want %d", body, a.status, a.body, want)
		}
	}
	if a := h.post("vk-b", `{"model":"virtual/auto","input":"more","previous_response_id":"resp_old"}`); a.status != http.StatusBadRequest {
		t.Errorf("another virtual key: %d %s", a.status, a.body)
	}
	if n := h.other.hits() + h.multi.hits(); n != 0 {
		t.Errorf("%d refused requests reached an upstream", n)
	}
}

// A backend failure is a miss. For a :local-only request a miss may be refused, but never
// sends it somewhere else.
func TestStoreFailureNeverLeavesLocal(t *testing.T) {
	for name, set := range map[string]func(*storetest.Fault){
		"failing": func(f *storetest.Fault) { f.Set(errors.New("down"), 0, false) },
		"hanging": func(f *storetest.Fault) { f.Set(nil, 0, true) },
	} {
		h, _, fault, _ := newPersistedStateHarness(t)
		h.home.limited.Store("no key") // "" would be home's: it is keyless
		set(fault)
		start := time.Now()
		a := h.post("vk-a", `{"model":"virtual/auto:local-only","input":"more","previous_response_id":"resp_old"}`)
		if a.status != http.StatusBadRequest || !strings.Contains(a.body, "must name a concrete model") {
			t.Errorf("%s: %d %s, want the answer for unknown state", name, a.status, a.body)
		}
		if a := h.post("vk-a", `{"model":"virtual/auto:local-only","input":"hi"}`); a.status != http.StatusOK || a.model != "home/m" {
			t.Errorf("%s: a new conversation got %d from %q", name, a.status, a.model)
		}
		if n := h.other.hits() + h.multi.hits(); n != 0 {
			t.Errorf("%s: %d :local-only requests reached a non-local upstream", name, n)
		}
		if took := time.Since(start); took > 2*time.Second {
			t.Errorf("%s: took %s", name, took)
		}
	}
}
