package router

import (
	"context"
	"errors"
	"strings"
	"testing"
	"time"

	"github.com/mwpastore/marv/internal/catalog"
	"github.com/mwpastore/marv/internal/store"
	"github.com/mwpastore/marv/internal/store/storetest"
)

// wrongSessions returns the same pin whatever it is asked for, as a corrupt or shared
// backend might.
type wrongSessions struct {
	store.SessionStore
	pin store.SessionPin
}

func (w wrongSessions) Get(context.Context, store.SessionKey) (store.SessionPin, bool) {
	return w.pin, true
}

// What a store says is never trusted over :local-only: a pin naming a non-local target is
// refused, not followed.
func TestNonLocalPinIsRefusedForLocalOnly(t *testing.T) {
	_, cat, cfg := loadTestRouter(t, "configs/testdata/valid-escalation-policy.yaml", nil)
	cfg.Sessions.Enabled = true
	st := store.NewMemory(0, 0, 0, 0)
	st.Sessions = wrongSessions{st.Sessions, store.SessionPin{TargetID: "cloud/big", VirtualModelID: policyLabVM, ClassName: "big", ClassIndex: 2, UpdatedAt: time.Now()}}
	rt, err := NewWithStore(cfg, cat, &stubClassifier{returnClass: "small"}, st)
	if err != nil {
		t.Fatal(err)
	}
	route := func(model string) (*Decision, error) {
		return rt.Route(context.Background(), Request{
			VirtualKeySecret: cfg.VirtualKeys["tester"].Key, RequestedModel: model, SessionID: "s",
			Capabilities: catalog.RequestCapabilities{EstimatedInputTokens: 500},
		})
	}
	// Control: without the modifier the pin is followed, so it is one the router would use.
	if dec, err := route(policyLabVM); err != nil || dec.Candidates[0].CanonicalID != "cloud/big" {
		t.Fatalf("control: %+v, %v", dec, err)
	}
	dec, err := route(policyLabVM + ":local-only")
	if err != nil && !errors.Is(err, ErrLocalOnlyViolation) {
		t.Fatal(err)
	}
	if dec.SessionHit || dec.EscalationReason != "local_only_privacy" {
		t.Errorf("the pin itself was not refused: hit %v, escalation %q", dec.SessionHit, dec.EscalationReason)
	}
	for _, c := range dec.Candidates {
		if !c.Local {
			t.Errorf("a :local-only request may go to %s", c.CanonicalID)
		}
	}
}

func TestStateCollectorStoreBackends(t *testing.T) {
	rt, cat, cfg := newMetricsTestRouter(t, metricsTestYAML)
	for series := range gather(t, rt) {
		if strings.HasPrefix(series, "marv_store_") {
			t.Errorf("a store in memory only has %s", series)
		}
	}
	fault := &storetest.Fault{}
	fault.Set(errors.New("down"), 0, false)
	st := store.NewMemory(0, 0, 0, 0).WithBackends(store.Backends{
		Sessions:       storetest.NewSessionBackend(time.Hour),
		ResponseStates: storetest.FaultyResponseStates{ResponseStateBackend: storetest.NewResponseStateBackend(time.Hour), Fault: fault},
	}, store.AdapterOptions{})
	rt, err := NewWithStore(cfg, cat, nil, st)
	if err != nil {
		t.Fatal(err)
	}
	st.ResponseStates.Get(context.Background(), store.ResponseStateKey{ID: "a"})
	if err := st.Close(context.Background()); err != nil {
		t.Fatal(err)
	}
	st.Sessions.Set(context.Background(), store.SessionKey{}, store.SessionPin{})
	got := gather(t, rt)
	for series, want := range map[string]float64{
		"marv_store_errors_total{op=read,store=response_states}":  1,
		"marv_store_errors_total{op=write,store=response_states}": 0,
		"marv_store_errors_total{op=write,store=sessions}":        0,
		"marv_store_errors_total{op=delete,store=sessions}":       0,
		"marv_store_queue_dropped_total{store=sessions}":          1,
		"marv_store_queue_dropped_total{store=response_states}":   0,
	} {
		if v, ok := got[series]; !ok || v != want {
			t.Errorf("%s = %v (present %v), want %v", series, v, ok, want)
		}
		delete(got, series)
	}
	for series := range got {
		if strings.HasPrefix(series, "marv_store_") {
			t.Errorf("unexpected %s: sessions are never read, nor response states deleted", series)
		}
	}
}
