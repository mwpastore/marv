package control

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"reflect"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/mwpastore/marv/internal/catalog"
	"github.com/mwpastore/marv/internal/config"
	"github.com/mwpastore/marv/internal/router"
	"github.com/mwpastore/marv/internal/store"
	"github.com/mwpastore/marv/internal/store/storetest"
	"github.com/mwpastore/marv/internal/telemetry"
)

const (
	fastStartup = "vllm[iapetus]/qwen3.8-7b"
	fastOther   = "llamacpp[yoshi]/qwen3.8-flash"
)

func setupPersisted(t *testing.T) (*Manager, *storetest.FaultyControl) {
	t.Helper()
	return setupPersistedTimeout(t, 100*time.Millisecond)
}

func setupPersistedTimeout(t *testing.T, timeout time.Duration) (*Manager, *storetest.FaultyControl) {
	t.Helper()
	b := &storetest.FaultyControl{ControlBackend: storetest.NewControlBackend()}
	mgr, err := startOn(t, b, timeout, nil)
	if err != nil {
		t.Fatal(err)
	}
	return mgr, b
}

// startOn starts another control plane on b: a restart, or a second instance.
func startOn(t *testing.T, b store.ControlBackend, timeout time.Duration, mutate func(*config.Config)) (*Manager, error) {
	t.Helper()
	_, _, cfg, _ := setupTestControlWith(t, mutate)
	st := store.NewMemory(0, 0, 0, 0).WithBackends(store.Backends{Control: b}, store.AdapterOptions{WriteTimeout: timeout, LoadTimeout: timeout})
	t.Cleanup(func() {
		ctx, cancel := context.WithTimeout(context.Background(), time.Second)
		defer cancel()
		_ = st.Close(ctx)
	})
	mgr, _, _, err := startControl(t, cfg, st)
	return mgr, err
}

func retarget(m *Manager, target, ttl string) error {
	_, err := m.UpdateRoute(context.Background(), UpdateRouteRequest{VirtualModel: "virtual/fast", Target: target, TTL: ttl}, "test", "")
	return err
}

// fastTarget returns where requests for virtual/fast go.
func fastTarget(m *Manager) string {
	return m.router.Snapshot().VirtualModels["virtual/fast"].Route.Target
}

// live is everything a mutation can change in memory.
type live struct {
	State    StateSnapshot
	Snapshot *router.Snapshot
	Listed   []*catalog.ModelEntry
	History  []store.VersionRecord
	Audit    []AuditEntry
}

func liveState(m *Manager) live {
	m.mu.Lock()
	defer m.mu.Unlock()
	return live{m.stateLocked(), m.router.Snapshot(), m.catalog.ListExposed(), append([]store.VersionRecord(nil), m.history...), append([]AuditEntry(nil), m.audit...)}
}

// checkSaved fails unless the backend holds what is in force.
func checkSaved(t *testing.T, m *Manager) {
	t.Helper()
	saved, err := m.backend.Load(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if saved.Version != m.version || m.savedVersion != m.version {
		t.Errorf("version %d is in force, %d stored, %d believed stored", m.version, saved.Version, m.savedVersion)
	}
	if set := m.overrides.Load(); len(set)+len(saved.Overrides) > 0 && !reflect.DeepEqual(saved.Overrides, set) {
		t.Errorf("overrides in force: %+v\nstored: %+v", set, saved.Overrides)
	}
	byTarget := func(in []store.DrainEntry) map[string]store.DrainEntry {
		out := map[string]store.DrainEntry{}
		for _, d := range in {
			out[d.Target] = d
		}
		return out
	}
	if a, b := byTarget(m.router.Breaker().ListDrains()), byTarget(saved.Drains); !reflect.DeepEqual(a, b) {
		t.Errorf("drains in force: %+v\nstored: %+v", a, b)
	}
	// Memory also has the version marv started with, which was never committed.
	if n := len(saved.History); !reflect.DeepEqual(saved.History, m.history[len(m.history)-n:]) {
		t.Errorf("history in memory: %+v\nstored: %+v", m.history, saved.History)
	}
	versions := map[uint64]bool{}
	for _, e := range saved.Audit {
		versions[e.Version] = true
	}
	for _, rec := range saved.History {
		if !versions[rec.Version] {
			t.Errorf("version %d has no audit entry", rec.Version)
		}
	}
}

// mutations are all the ways to change state, each of which does change something when run
// after prepareMutations.
var mutations = map[string]func(*Manager) error{
	"update route": func(m *Manager) error { return retarget(m, "openai/gpt-5-mini", "") },
	"clear route": func(m *Manager) error {
		_, err := m.UpdateRoute(context.Background(), UpdateRouteRequest{VirtualModel: "virtual/fast", ClearOverride: true}, "test", "")
		return err
	},
	"rollback": func(m *Manager) error {
		_, err := m.Rollback(context.Background(), RollbackRequest{ResetToStartup: true, ClearDrains: true}, "test", "")
		return err
	},
	"drain": func(m *Manager) error {
		_, _, err := m.Drain(context.Background(), DrainRequest{Target: "openai", TTL: time.Hour, Reason: "why"}, "test", "")
		return err
	},
	"undrain": func(m *Manager) error {
		_, _, err := m.Undrain(context.Background(), DrainRequest{Target: "vllm[iapetus]"}, "test", "")
		return err
	},
}

func prepareMutations(t *testing.T, m *Manager) {
	t.Helper()
	if err := retarget(m, fastOther, ""); err != nil {
		t.Fatal(err)
	}
	if _, err := m.DrainTarget("vllm[iapetus]", 0, "", "test"); err != nil {
		t.Fatal(err)
	}
}

func TestMutationsAreSaved(t *testing.T) {
	for name, mutate := range mutations {
		t.Run(name, func(t *testing.T) {
			mgr, _ := setupPersisted(t)
			prepareMutations(t, mgr)
			before := mgr.State().Version
			if err := mutate(mgr); err != nil {
				t.Fatal(err)
			}
			if v := mgr.State().Version; v != before+1 {
				t.Fatalf("version = %d, want %d", v, before+1)
			}
			checkSaved(t, mgr)
		})
	}
}

func TestFailedSaveChangesNothing(t *testing.T) {
	boom := errors.New("boom")
	faults := map[string]struct {
		set  func(*storetest.FaultyControl)
		want error
	}{
		"refused": {func(b *storetest.FaultyControl) { b.OnCommit.Set(boom, 0, false) }, ErrBackendUnavailable},
		"hanging": {func(b *storetest.FaultyControl) { b.OnCommit.Set(nil, 0, true) }, ErrBackendUnavailable},
		"unknown": {func(b *storetest.FaultyControl) {
			b.OnCommit.Set(boom, 0, false)
			b.OnRead.Set(boom, 0, false)
		}, ErrBackendOutcomeUnknown},
		"unknown, hanging": {func(b *storetest.FaultyControl) {
			b.OnCommit.Set(boom, 0, false)
			b.OnRead.Set(nil, 0, true)
		}, ErrBackendOutcomeUnknown},
		"conflict": {func(b *storetest.FaultyControl) { otherInstance(b) }, ErrBackendConflict},
		// The other instance's commit has the version this one tried to write.
		"conflict behind an error": {func(b *storetest.FaultyControl) {
			otherInstance(b)
			b.OnCommit.Set(boom, 0, false)
		}, ErrBackendConflict},
	}
	for fault, f := range faults {
		for name, mutate := range mutations {
			t.Run(fault+"/"+name, func(t *testing.T) {
				mgr, b := setupPersisted(t)
				prepareMutations(t, mgr)
				before := liveState(mgr)
				f.set(b)
				err := mutate(mgr)
				if !errors.Is(err, f.want) {
					t.Fatalf("err = %v, want %v", err, f.want)
				}
				if status := mutationStatus(err); status != http.StatusServiceUnavailable {
					t.Errorf("HTTP status = %d, want 503", status)
				}
				if f.want == ErrBackendConflict { // what the other instance stored is in force now
					checkSaved(t, mgr)
					if st := mgr.State(); st.Version != before.State.Version+1 || !hasDrain(st, "other") {
						t.Fatalf("State = %+v, want the other instance's", st)
					}
					if fault == "conflict" {
						if err := mutate(mgr); err != nil {
							t.Fatalf("after the conflict: %v", err)
						}
						checkSaved(t, mgr)
					}
					return
				}
				after := liveState(mgr)
				if n := len(after.Audit) - 1; n != len(before.Audit) || !strings.HasPrefix(after.Audit[n].Detail, "rejected: ") {
					t.Fatalf("audit log = %+v, want one rejection added", after.Audit)
				} else {
					after.Audit = after.Audit[:n]
				}
				if !reflect.DeepEqual(before, after) {
					t.Fatalf("state changed from\n%+v to\n%+v", before, after)
				}
				if fault == "refused" || fault == "hanging" {
					b.OnCommit.Set(nil, 0, false)
					if err := mutate(mgr); err != nil {
						t.Fatalf("after the backend recovered: %v", err)
					}
					checkSaved(t, mgr)
				}
			})
		}
	}
}

// otherInstance commits the next version as another process would: a drain on "other".
func otherInstance(b *storetest.FaultyControl) {
	st, err := b.ControlBackend.Load(context.Background())
	if err == nil {
		err = b.ControlBackend.Commit(context.Background(), store.ControlCommit{
			ID: "other", ExpectedVersion: st.Version,
			History:   store.VersionRecord{Version: st.Version + 1, Overrides: cloneOverrides(st.Overrides)},
			Audit:     AuditEntry{Timestamp: time.Now().UTC(), Version: st.Version + 1, Action: "drain_target"},
			DrainSave: &store.DrainEntry{Target: "other", CreatedAt: time.Now()},
		})
	}
	if err != nil {
		panic(err)
	}
}

func hasDrain(st StateSnapshot, target string) bool {
	return slices.ContainsFunc(st.Drains, func(d router.DrainEntry) bool { return d.Target == target })
}

// A commit whose answer got lost is a success, not an error about a change that will be
// back after a restart.
func TestSaveWithLostAnswerIsApplied(t *testing.T) {
	for name, set := range map[string]func(*storetest.Fault){
		"error":   func(f *storetest.Fault) { f.Set(errors.New("connection reset"), 0, false) },
		"timeout": func(f *storetest.Fault) { f.Set(nil, 0, true) },
	} {
		for mutation, mutate := range mutations {
			t.Run(name+"/"+mutation, func(t *testing.T) {
				mgr, b := setupPersisted(t)
				prepareMutations(t, mgr)
				before := mgr.State().Version
				set(&b.OnAnswer)
				if err := mutate(mgr); err != nil {
					t.Fatal(err)
				}
				if v := mgr.State().Version; v != before+1 {
					t.Fatalf("version = %d, want %d", v, before+1)
				}
				checkSaved(t, mgr)
			})
		}
	}
}

func TestSaveOutlivesItsCaller(t *testing.T) {
	mgr, _ := setupPersisted(t)
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, _, err := mgr.Drain(ctx, DrainRequest{Target: "openai"}, "test", ""); err != nil {
		t.Fatal(err)
	}
	checkSaved(t, mgr)
}

func TestStateDoesNotWaitForBackend(t *testing.T) {
	mgr, b := setupPersistedTimeout(t, time.Minute)
	b.OnCommit.Set(nil, 0, true)
	go func() { _ = retarget(mgr, fastOther, "") }()
	waitFor(t, "the commit to start", func() bool { return b.OnCommit.Calls() > 0 })
	done := make(chan StateSnapshot)
	go func() {
		_ = mgr.AuditLog(0)
		done <- mgr.State()
	}()
	select {
	case st := <-done:
		if len(st.Overrides) != 0 || fastTarget(mgr) != fastStartup {
			t.Fatalf("the change shows before it is saved: %+v", st)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("State waits for the backend")
	}
}

func waitFor(t *testing.T, what string, ok func() bool) {
	t.Helper()
	for deadline := time.Now().Add(10 * time.Second); !ok(); time.Sleep(time.Millisecond) {
		if time.Now().After(deadline) {
			t.Fatalf("timed out waiting for %s", what)
		}
	}
}

// clock is a settable time for the timers' goroutines to read too.
type clock struct {
	mu sync.Mutex
	t  time.Time
}

func (c *clock) now() time.Time {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.t
}

func (c *clock) advance(d time.Duration) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.t = c.t.Add(d)
}

func fakeClock(m *Manager) *clock {
	c := &clock{t: time.Now()}
	m.now = c.now
	return c
}

func TestStateChangesNothing(t *testing.T) {
	mgr, b := setupPersisted(t)
	clk := fakeClock(mgr)
	if err := retarget(mgr, fastOther, "5m"); err != nil {
		t.Fatal(err)
	}
	version, calls := mgr.State().Version, b.OnCommit.Calls()
	clk.advance(6 * time.Minute)
	if st := mgr.State(); len(st.Overrides) != 0 || st.Version != version {
		t.Fatalf("State = %+v, want the expired override hidden and the version the same", st)
	}
	if fastTarget(mgr) != fastOther || b.OnCommit.Calls() != calls {
		t.Fatal("State reverted the expired override")
	}
}

func TestExpiryDoesNotWaitForBackend(t *testing.T) {
	mgr, b := setupPersisted(t)
	clk := fakeClock(mgr)
	if err := retarget(mgr, fastOther, "5m"); err != nil {
		t.Fatal(err)
	}
	version := mgr.State().Version
	b.OnCommit.Set(errors.New("down"), 0, false)
	clk.advance(6 * time.Minute)
	mgr.expire()
	if fastTarget(mgr) != fastStartup {
		t.Fatal("the override is still in force")
	}
	if time.Sleep(200 * time.Millisecond); b.OnCommit.Calls() != 2 {
		t.Fatalf("%d commits so far, want the override's and one failed try", b.OnCommit.Calls())
	}
	if v := mgr.State().Version; v != version {
		t.Fatalf("version = %d before the expiry was saved, want %d", v, version)
	}
	b.OnCommit.Set(nil, 0, false)
	waitFor(t, "the expiry to be saved", func() bool { return mgr.State().Version == version+1 })
	checkSaved(t, mgr)
	if e := mgr.AuditLog(1)[0]; e.Action != "override_expired" || e.Version != version+1 {
		t.Fatalf("last audit entry = %+v", e)
	}
}

func TestExpiryRetriesBackOff(t *testing.T) {
	mgr, b := setupPersisted(t)
	clk := fakeClock(mgr)
	if err := retarget(mgr, fastOther, "5m"); err != nil {
		t.Fatal(err)
	}
	b.OnCommit.Set(errors.New("down"), 0, false)
	clk.advance(6 * time.Minute)
	mgr.expire()
	timer := func() *time.Timer {
		mgr.mu.Lock()
		defer mgr.mu.Unlock()
		return mgr.settleTimer
	}
	first := timer()
	var got []time.Duration
	for range 8 {
		mgr.mu.Lock()
		got = append(got, mgr.settleRetry)
		mgr.mu.Unlock()
		mgr.settle()
	}
	want := []time.Duration{time.Second, 2 * time.Second, 4 * time.Second, 8 * time.Second, 16 * time.Second, 32 * time.Second, time.Minute, time.Minute}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("delays = %v, want %v", got, want)
	}
	if timer() != first {
		t.Fatal("a retry was scheduled while one was due")
	}
}

// Nothing is committed on top of an expiry that could not be saved.
func TestMutationFailsWhilePendingExpiryCannotBeSaved(t *testing.T) {
	mgr, b := setupPersisted(t)
	clk := fakeClock(mgr)
	if err := retarget(mgr, fastOther, "5m"); err != nil {
		t.Fatal(err)
	}
	clk.advance(6 * time.Minute)
	b.OnCommit.Set(errors.New("down"), 0, false)
	calls := b.OnCommit.Calls()
	if _, _, err := mgr.Drain(context.Background(), DrainRequest{Target: "openai"}, "test", ""); !errors.Is(err, ErrBackendUnavailable) {
		t.Fatalf("err = %v, want ErrBackendUnavailable", err)
	}
	if n := b.OnCommit.Calls() - calls; n != 1 || len(mgr.State().Drains) != 0 {
		t.Fatalf("%d commits tried, drains = %+v; want only the expiry's, and none", n, mgr.State().Drains)
	}
}

func TestUndrainOfAbsentTargetCommitsNothing(t *testing.T) {
	mgr, b := setupPersisted(t)
	before := liveState(mgr)
	removed, _, err := mgr.Undrain(context.Background(), DrainRequest{Target: "openai"}, "test", "")
	if removed || err != nil {
		t.Fatalf("removed = %v, err = %v", removed, err)
	}
	after := liveState(mgr)
	if after.State.Version != before.State.Version || len(after.History) != len(before.History) || b.OnCommit.Calls() != 0 {
		t.Fatalf("it made a version: %+v", after)
	}
	if len(after.Audit) != 1 || after.Audit[0].Action != "undrain_target" {
		t.Fatalf("audit = %+v, want one entry", after.Audit)
	}
}

// Two instances that write the same version must be able to tell their commits apart.
func TestCommitIDsAreUnique(t *testing.T) {
	ids := map[string]bool{}
	for range 2 {
		mgr, b := setupPersisted(t)
		if err := retarget(mgr, fastOther, ""); err != nil {
			t.Fatal(err)
		}
		_, id, _ := b.ReadVersion(context.Background())
		ids[id] = true
	}
	if len(ids) != 2 {
		t.Fatalf("IDs = %v", ids)
	}
}

// A change that lands while UpdateRoute asks the upstream about its target is kept.
func TestUpdateRouteKeepsChangeMadeDuringVerification(t *testing.T) {
	var block atomic.Bool
	asked, answer := make(chan struct{}), make(chan struct{})
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		if block.CompareAndSwap(true, false) {
			close(asked)
			<-answer
			_, _ = w.Write([]byte(`{"data":[{"id":"m1"},{"id":"other"}]}`)) // loaded since startup
			return
		}
		_, _ = w.Write([]byte(`{"data":[{"id":"m1"}]}`))
	}))
	defer up.Close()
	cfg, err := config.Load([]byte(`
version: 2
server: {allow_anonymous: true, admin_key: secret-key}
control_plane: {rest_enabled: true}
providers:
  cloud:
    endpoint: {dialects: [openai], base_url: `+up.URL+`}
    local: false
    keys: ["k"]
    passthrough: ["m1"]
virtual_providers:
  virtual:
    models:
      s: {type: simple, route: {target: cloud/m1}}
      t: {type: simple, route: {target: cloud/m1}}
`), config.LoadOptions{})
	if err != nil {
		t.Fatal(err)
	}
	cat, err := catalog.New(cfg, nil)
	if err != nil {
		t.Fatal(err)
	}
	cat.RefreshAll(context.Background())
	rt, err := router.New(cfg, cat, nil)
	if err != nil {
		t.Fatal(err)
	}
	mgr, err := NewManager(cfg, rt, cat, telemetry.New(cfg.Telemetry, nil))
	if err != nil {
		t.Fatal(err)
	}
	update := func(vm, target string) error {
		_, err := mgr.UpdateRoute(context.Background(), UpdateRouteRequest{VirtualModel: vm, Target: target}, "test", "")
		return err
	}
	block.Store(true)
	done := make(chan error, 1)
	go func() { done <- update("virtual/s", "cloud/other") }()
	select {
	case <-asked:
	case err := <-done:
		t.Fatalf("the upstream was not asked (err = %v)", err)
	}
	err = update("virtual/t", "cloud/m1")
	close(answer)
	if err := errors.Join(err, <-done); err != nil {
		t.Fatal(err)
	}
	if st := mgr.State(); len(st.Overrides) != 2 {
		t.Fatalf("overrides = %+v, want both", st.Overrides)
	}
}

// A mutation that finds an expired override gives its removal a version of its own first.
func TestMutationCommitsPendingExpiryFirst(t *testing.T) {
	mgr, _ := setupPersisted(t)
	clk := fakeClock(mgr)
	if err := retarget(mgr, fastOther, "5m"); err != nil {
		t.Fatal(err)
	}
	version := mgr.State().Version
	clk.advance(6 * time.Minute)
	if _, _, err := mgr.Drain(context.Background(), DrainRequest{Target: "openai", ExpectedVersion: version}, "test", ""); !errors.Is(err, ErrVersionConflict) {
		t.Fatalf("drain based on the version before the expiry: %v, want a conflict", err)
	}
	if _, _, err := mgr.Drain(context.Background(), DrainRequest{Target: "openai", ExpectedVersion: version + 1}, "test", ""); err != nil {
		t.Fatal(err)
	}
	checkSaved(t, mgr)
	log := mgr.AuditLog(3) // with the rejection in between
	if log[2].Action != "override_expired" || log[2].Version != version+1 || log[0].Action != "drain_target" || log[0].Version != version+2 {
		t.Fatalf("audit log = %+v", log)
	}
}

// An override whose deadline passes while it is being saved must not go into force.
func TestOverrideExpiringDuringSaveIsNotApplied(t *testing.T) {
	mgr, b := setupPersistedTimeout(t, time.Minute)
	clk := fakeClock(mgr)
	version := mgr.State().Version
	b.OnCommit.Set(nil, 200*time.Millisecond, false)
	done := make(chan error, 1)
	go func() { done <- retarget(mgr, fastOther, "1m") }()
	waitFor(t, "the commit to start", func() bool { return b.OnCommit.Calls() == 1 })
	clk.advance(2 * time.Minute)
	if err := <-done; err != nil {
		t.Fatal(err)
	}
	if got := fastTarget(mgr); got != fastStartup {
		t.Fatalf("target = %s, want the startup one", got)
	}
	waitFor(t, "the expiry to be saved", func() bool { return mgr.State().Version == version+2 })
	checkSaved(t, mgr)
}

// Rolling back to a version does not bring back an override that has expired since.
func TestRollbackSkipsExpiredOverrides(t *testing.T) {
	mgr, _ := setupPersisted(t)
	clk := fakeClock(mgr)
	if err := retarget(mgr, fastOther, "5m"); err != nil {
		t.Fatal(err)
	}
	version := mgr.State().Version
	clk.advance(6 * time.Minute)
	st, err := mgr.Rollback(context.Background(), RollbackRequest{ToVersion: version}, "test", "")
	if err != nil || len(st.Overrides) != 0 || fastTarget(mgr) != fastStartup {
		t.Fatalf("rolled back to %+v (%v), target %s", st, err, fastTarget(mgr))
	}
	checkSaved(t, mgr)
}

// If the config is invalid without an expired override, the override stays, and State says
// so, until something else makes its removal possible.
func TestExpiredOverrideThatCannotGo(t *testing.T) {
	mgr, _ := setupPersisted(t)
	clk := fakeClock(mgr)
	set := func(vm, class, target, ttl string) {
		t.Helper()
		if _, err := mgr.UpdateRoute(context.Background(), UpdateRouteRequest{VirtualModel: vm, ClassName: class, Target: target, TTL: ttl}, "test", ""); err != nil {
			t.Fatal(err)
		}
	}
	set("virtual/router-root", "coding", fastOther, "5m")         // no longer to virtual/code-sub
	set("virtual/code-sub", "deep", "virtual/router-root", "10m") // a cycle once the first expires
	version := mgr.State().Version

	clk.advance(6 * time.Minute)
	mgr.expire()
	if st := mgr.State(); len(st.Overrides) != 2 || st.Version != version {
		t.Fatalf("State = %+v, want both overrides still listed", st)
	}
	timer := func() *time.Timer {
		mgr.mu.Lock()
		defer mgr.mu.Unlock()
		return mgr.expiryTimer
	}
	next := timer()
	if next == nil {
		t.Fatal("nothing is scheduled for the second override's deadline")
	}
	if time.Sleep(20 * time.Millisecond); timer() != next {
		t.Fatal("the first override's deadline, which has passed, is scheduled again")
	}
	// Other changes still work.
	set("virtual/fast", "", fastOther, "")

	clk.advance(5 * time.Minute)
	mgr.expire()
	if st := mgr.State(); len(st.Overrides) != 1 || st.Version != version+2 {
		t.Fatalf("State = %+v, want only virtual/fast overridden", st)
	}
	checkSaved(t, mgr)
}

// Version, history, overrides and drains stay in step with the backend under concurrent
// changes while some saves fail, some answers get lost and overrides expire.
func TestConcurrentMutationsOnFaultyBackend(t *testing.T) {
	mgr, b := setupPersistedTimeout(t, 20*time.Millisecond)
	ctx := context.Background()
	stop := make(chan struct{})
	var faults, wg sync.WaitGroup
	faults.Go(func() {
		for i := 0; ; i++ {
			b.OnCommit.Set(nil, 0, false)
			b.OnAnswer.Set(nil, 0, false)
			switch i % 4 {
			case 1:
				b.OnCommit.Set(errors.New("down"), 0, false)
			case 2:
				b.OnAnswer.Set(errors.New("lost"), 0, false)
			case 3:
				b.OnCommit.Set(nil, 2*time.Millisecond, false)
			}
			select {
			case <-stop:
				b.OnCommit.Set(nil, 0, false)
				b.OnAnswer.Set(nil, 0, false)
				return
			case <-time.After(3 * time.Millisecond):
			}
		}
	})
	check := func(err error) {
		if err != nil && !errors.Is(err, ErrBackendUnavailable) {
			t.Error(err)
		}
	}
	for w := range 4 {
		wg.Go(func() {
			for i := range 40 {
				check(retarget(mgr, []string{fastOther, fastStartup}[i%2], "5ms"))
				target := []string{"openai", "vllm[iapetus]"}[w%2]
				_, _, err := mgr.Drain(ctx, DrainRequest{Target: target, TTL: time.Hour, Reason: fmt.Sprint(w, i)}, "test", "")
				check(err)
				_ = mgr.State()
				_, _, err = mgr.Undrain(ctx, DrainRequest{Target: target}, "test", "")
				check(err)
				if i%10 == 0 {
					_, err := mgr.Rollback(ctx, RollbackRequest{ResetToStartup: true, ClearDrains: true}, "test", "")
					check(err)
				}
			}
		})
	}
	wg.Wait()
	close(stop)
	faults.Wait()
	waitFor(t, "every override to expire and that to be saved", func() bool {
		mgr.mu.Lock()
		defer mgr.mu.Unlock()
		return len(mgr.overrides.Load()) == 0 && mgr.unsaved == nil && !mgr.mustReload
	})
	checkSaved(t, mgr)
}

func TestUnsavedMutationIs503(t *testing.T) {
	mgr, b := setupPersisted(t)
	b.OnCommit.Set(errors.New("down"), 0, false)
	mux := http.NewServeMux()
	mgr.RegisterRoutes(mux, func(h http.HandlerFunc) http.HandlerFunc { return h })
	for path, body := range map[string]string{
		"/admin/v1/drains":   `{"target":"openai"}`,
		"/admin/v1/routes":   `{"virtual_model":"virtual/fast","target":"` + fastOther + `"}`,
		"/admin/v1/rollback": `{"reset_to_startup":true}`,
	} {
		req := httptest.NewRequest(http.MethodPost, path, strings.NewReader(body))
		req.Header.Set("Content-Type", "application/json")
		rec := httptest.NewRecorder()
		mux.ServeHTTP(rec, req)
		if rec.Code != http.StatusServiceUnavailable {
			t.Errorf("%s: %d %s, want 503", path, rec.Code, rec.Body)
		}
	}
}
