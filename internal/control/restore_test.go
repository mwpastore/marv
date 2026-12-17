package control

import (
	"context"
	"errors"
	"reflect"
	"strings"
	"testing"
	"time"
	"unicode/utf8"

	"github.com/prometheus/client_golang/prometheus"

	"github.com/mwpastore/marv/internal/config"
	"github.com/mwpastore/marv/internal/store"
	"github.com/mwpastore/marv/internal/store/storetest"
)

func restart(t *testing.T, b store.ControlBackend, mutate func(*config.Config)) *Manager {
	t.Helper()
	mgr, err := startOn(t, b, time.Second, mutate)
	if err != nil {
		t.Fatal(err)
	}
	return mgr
}

// series returns the Manager's metrics by name and label value.
func series(t *testing.T, m *Manager) map[string]float64 {
	t.Helper()
	reg := prometheus.NewPedanticRegistry()
	reg.MustRegister(m)
	families, err := reg.Gather()
	if err != nil {
		t.Fatal(err)
	}
	out := map[string]float64{}
	for _, f := range families {
		for _, metric := range f.GetMetric() {
			name := f.GetName()
			for _, l := range metric.GetLabel() {
				name += " " + l.GetValue()
			}
			out[name] = metric.GetCounter().GetValue()
		}
	}
	return out
}

func TestRestartRestoresState(t *testing.T) {
	ctx := context.Background()
	old, b := setupPersisted(t)
	if err := retarget(old, fastOther, "1h"); err != nil {
		t.Fatal(err)
	}
	withOverride := old.State().Version
	if err := retarget(old, "openai/gpt-5-mini", "1h"); err != nil {
		t.Fatal(err)
	}
	for _, target := range []string{"openai", "vllm[iapetus]"} {
		if _, _, err := old.Drain(ctx, DrainRequest{Target: target, TTL: time.Hour, Reason: "why"}, "rest", "me"); err != nil {
			t.Fatal(err)
		}
	}
	if !old.UndrainTarget("openai", "test") {
		t.Fatal("not undrained")
	}
	want := old.State()

	mgr := restart(t, b, nil)
	checkSaved(t, mgr)
	got := mgr.State()
	if got.Version != want.Version || !reflect.DeepEqual(got.Overrides, want.Overrides) || !reflect.DeepEqual(got.Drains, want.Drains) {
		t.Fatalf("restored\n%+v, want\n%+v", got, want)
	}
	if fastTarget(mgr) != "openai/gpt-5-mini" || mgr.router.Snapshot().Version != want.Version {
		t.Fatalf("routing to %s at version %d", fastTarget(mgr), mgr.router.Snapshot().Version)
	}
	if drained, _ := mgr.router.Breaker().IsDrained("vllm[iapetus]/qwen3.8-7b", "vllm[iapetus]"); !drained {
		t.Fatal("the drain is not in force")
	}
	if !reflect.DeepEqual(mgr.AuditLog(0), old.AuditLog(0)) {
		t.Fatalf("audit log = %+v, want %+v", mgr.AuditLog(0), old.AuditLog(0))
	}
	if mgr.expiryTimer == nil {
		t.Fatal("nothing is scheduled for the override's deadline")
	}

	// Versions go on from there, and the old ones can be rolled back to.
	if _, _, err := mgr.Drain(ctx, DrainRequest{Target: "openai", ExpectedVersion: want.Version - 1}, "test", ""); !errors.Is(err, ErrVersionConflict) {
		t.Fatalf("stale version from before the restart: %v", err)
	}
	st, err := mgr.Rollback(ctx, RollbackRequest{ToVersion: withOverride, ExpectedVersion: want.Version}, "test", "")
	if err != nil || st.Version != want.Version+1 || fastTarget(mgr) != fastOther {
		t.Fatalf("rollback: %+v %v, target %s", st, err, fastTarget(mgr))
	}
	checkSaved(t, mgr)
}

func TestRestartDropsExpiredDrain(t *testing.T) {
	old, b := setupPersisted(t)
	if _, err := old.DrainTarget("openai", time.Millisecond, "", "test"); err != nil {
		t.Fatal(err)
	}
	time.Sleep(5 * time.Millisecond)
	if st := restart(t, b, nil).State(); len(st.Drains) != 0 {
		t.Fatalf("drains = %+v", st.Drains)
	}
}

// renamed renames class trivial of virtual/code-sub to simple.
func renamed(cfg *config.Config) {
	for i, c := range cfg.VirtualProviders["virtual"].Models["code-sub"].Classes {
		if c.Name == "trivial" {
			cfg.VirtualProviders["virtual"].Models["code-sub"].Classes[i].Name = "simple"
		}
	}
}

func TestRestartDropsOverridesThatNoLongerApply(t *testing.T) {
	ctx := context.Background()
	old, b := setupPersisted(t)
	clk := fakeClock(old)
	clk.advance(-10 * time.Minute) // the config has a default TTL of 30m
	for _, req := range []UpdateRouteRequest{
		{VirtualModel: "virtual/fast", Target: fastOther, TTL: "1m"},                          // expired by now
		{VirtualModel: "virtual/router-root", ClassName: "coding", Target: fastOther},         // still fine
		{VirtualModel: "virtual/code-sub", ClassName: "trivial", Target: "openai/gpt-5-mini"}, // its class goes
	} {
		if _, err := old.UpdateRoute(ctx, req, "test", ""); err != nil {
			t.Fatal(err)
		}
	}
	version := old.State().Version
	mgr := restart(t, b, renamed)
	st := mgr.State()
	if len(st.Overrides) != 1 || st.Overrides[0].VirtualModel != "virtual/router-root" || st.Version != version+1 {
		t.Fatalf("State = %+v, want only virtual/router-root overridden, as version %d", st, version+1)
	}
	checkSaved(t, mgr)
	e := mgr.AuditLog(1)[0]
	if e.Action != "overrides_dropped" || e.Version != version+1 || !strings.Contains(e.Detail, "virtual/fast# (expired)") || !strings.Contains(e.Detail, "virtual/code-sub#trivial (invalid: ") {
		t.Fatalf("audit entry = %+v", e)
	}
	if got, want := series(t, mgr), map[string]float64{
		"marv_control_conflicts_total": 0, "marv_overrides_dropped_total expired": 1, "marv_overrides_dropped_total invalid": 1,
	}; !reflect.DeepEqual(got, want) {
		t.Errorf("metrics = %v, want %v", got, want)
	}

	// A version from before can still be rolled back to, without what does not fit.
	st, err := mgr.Rollback(ctx, RollbackRequest{ToVersion: version}, "test", "")
	if err != nil || len(st.Overrides) != 1 {
		t.Fatalf("rollback: %+v, %v", st, err)
	}
	if d := mgr.AuditLog(1)[0].Detail; !strings.Contains(d, "virtual/code-sub#trivial") {
		t.Fatalf("audit detail = %q", d)
	}
	// Nothing is left to drop the next time.
	if st := restart(t, b, renamed).State(); st.Version != version+2 {
		t.Fatalf("version = %d after another restart, want %d", st.Version, version+2)
	}
}

// Of overrides that do not work together, the older one stays, whatever their names.
func TestApplicableKeepsOlder(t *testing.T) {
	mgr, _, _, _ := setupTestControl(t)
	now := time.Now()
	fine := RouteOverride{VirtualModel: "virtual/fast", Target: fastOther, UpdatedAt: now.Add(time.Minute)}
	cycle := RouteOverride{VirtualModel: "virtual/code-sub", ClassName: "deep", Target: "virtual/router-root", UpdatedAt: now}
	breaks := RouteOverride{VirtualModel: "virtual/router-root", ClassName: "coding", Target: fastOther, UpdatedAt: now.Add(time.Second)}
	keys := func(in map[string]RouteOverride) (out []string) {
		for _, k := range []string{"fine", "cycle", "breaks"} {
			if _, ok := in[k]; ok {
				out = append(out, k)
			}
		}
		return out
	}
	// cycle is only valid with breaks, which comes after it.
	bad := RouteOverride{VirtualModel: "virtual/gone", Target: fastOther}
	kept, prepared, dropped, err := mgr.applicable(map[string]RouteOverride{"fine": fine, "cycle": cycle, "breaks": breaks, "bad": bad})
	if err != nil || !reflect.DeepEqual(keys(kept), []string{"fine", "cycle", "breaks"}) || len(dropped) != 1 || dropped[0].key != "bad" {
		t.Fatalf("kept %v, dropped %+v, err %v", keys(kept), dropped, err)
	}
	if got := prepared.Config().VirtualProviders["virtual"].Models["fast"].Route.Target; got != fastOther {
		t.Fatalf("the compiled config routes to %s", got)
	}
	kept, _, dropped, err = mgr.applicable(map[string]RouteOverride{"fine": fine, "cycle": cycle})
	if err != nil || !reflect.DeepEqual(keys(kept), []string{"fine"}) || len(dropped) != 1 {
		t.Fatalf("kept %v, dropped %+v, err %v", keys(kept), dropped, err)
	}
	// These two are a cycle together, and valid apart.
	for _, older := range []string{"a", "z"} {
		one := RouteOverride{VirtualModel: "virtual/code-sub", ClassName: "deep", Target: "team-ml/vision-router", UpdatedAt: now}
		two := RouteOverride{VirtualModel: "team-ml/vision-router", ClassName: "ocr-fast", Target: "virtual/code-sub", UpdatedAt: now.Add(time.Second)}
		newer := map[string]string{"a": "z", "z": "a"}[older]
		kept, _, dropped, err := mgr.applicable(map[string]RouteOverride{older: one, newer: two})
		if _, ok := kept[older]; err != nil || !ok || len(dropped) != 1 || dropped[0].key != newer {
			t.Fatalf("kept %+v, dropped %+v, err %v; want the older one, %q, kept", kept, dropped, err, older)
		}
	}
}

func TestStartFailsWithoutItsState(t *testing.T) {
	old, b := setupPersisted(t)
	clk := fakeClock(old)
	clk.advance(-time.Hour)
	if err := retarget(old, fastOther, "1m"); err != nil {
		t.Fatal(err)
	}
	for name, fault := range map[string]*storetest.Fault{"load": &b.OnLoad, "commit of what was dropped": &b.OnCommit} {
		for _, hang := range []bool{false, true} {
			fault.Set(errors.New("down"), 0, hang)
			b.OnRead.Set(errors.New("down"), 0, false) // so that the outcome is unknown
			if _, err := startOn(t, b, 50*time.Millisecond, nil); err == nil {
				t.Errorf("%s fails (hanging: %v): started", name, hang)
			}
			fault.Set(nil, 0, false)
			b.OnRead.Set(nil, 0, false)
		}
	}
	calls := b.OnCommit.Calls()
	if time.Sleep(minSettleRetry + 200*time.Millisecond); b.OnCommit.Calls() != calls {
		t.Error("a failed start goes on writing")
	}
	checkSaved(t, restart(t, b, nil))
}

func TestConflictAdoptsTheOtherInstancesState(t *testing.T) {
	ctx := context.Background()
	a, b := setupPersisted(t)
	if err := retarget(a, fastOther, ""); err != nil {
		t.Fatal(err)
	}
	if _, err := a.DrainTarget("openai", 0, "", "test"); err != nil {
		t.Fatal(err)
	}
	other := restart(t, b, nil)
	if _, err := other.Rollback(ctx, RollbackRequest{ResetToStartup: true, ClearDrains: true}, "test", ""); err != nil {
		t.Fatal(err)
	}
	if _, err := other.DrainTarget("vllm[iapetus]", 0, "", "test"); err != nil {
		t.Fatal(err)
	}

	_, err := a.DrainTarget("llamacpp[yoshi]", 0, "", "test")
	if !errors.Is(err, ErrBackendConflict) {
		t.Fatalf("err = %v, want ErrBackendConflict", err)
	}
	checkSaved(t, a)
	if st := a.State(); st.Version != other.State().Version || len(st.Overrides) != 0 || len(st.Drains) != 1 || fastTarget(a) != fastStartup {
		t.Fatalf("State = %+v, target %s", st, fastTarget(a))
	}
	if got := series(t, a)["marv_control_conflicts_total"]; got != 1 {
		t.Fatalf("%v conflicts counted", got)
	}
	if _, err := a.DrainTarget("llamacpp[yoshi]", 0, "", "test"); err != nil {
		t.Fatalf("the next change: %v", err)
	}
	checkSaved(t, a)
}

// If the state cannot be loaded right after a conflict, that is tried again: the other
// instance's drains must get into force without anyone making another change.
func TestReloadIsRetried(t *testing.T) {
	mgr, b := setupPersisted(t)
	otherInstance(b)
	b.OnLoad.Set(errors.New("down"), 0, false)
	if _, err := mgr.DrainTarget("openai", 0, "", "test"); !errors.Is(err, ErrBackendConflict) {
		t.Fatalf("err = %v", err)
	}
	b.OnLoad.Set(nil, 0, false)
	waitFor(t, "the other instance's drain", func() bool { return hasDrain(mgr.State(), "other") })
	checkSaved(t, mgr)
}

func TestNoChangeOnUnknownState(t *testing.T) {
	mgr, b := setupPersisted(t)
	otherInstance(b)
	b.OnLoad.Set(errors.New("down"), 0, false)
	if _, err := mgr.DrainTarget("openai", 0, "", "test"); !errors.Is(err, ErrBackendConflict) {
		t.Fatalf("err = %v", err)
	}
	commits := b.OnCommit.Calls()
	if _, err := mgr.DrainTarget("openai", 0, "", "test"); !errors.Is(err, ErrBackendUnavailable) || b.OnCommit.Calls() != commits {
		t.Fatalf("a change while the stored state is unknown: %v", err)
	}
}

// After a conflict with an instance on another config, what does not fit this one is
// dropped, and that is committed without anyone making a change.
func TestConflictDropsOverridesThatDoNotFit(t *testing.T) {
	a, b := setupPersisted(t)
	other := restart(t, b, renamed)
	if _, err := other.UpdateRoute(context.Background(), UpdateRouteRequest{VirtualModel: "virtual/code-sub", ClassName: "simple", Target: "openai/gpt-5-mini"}, "test", ""); err != nil {
		t.Fatal(err)
	}
	if _, err := other.UpdateRoute(context.Background(), UpdateRouteRequest{VirtualModel: "virtual/fast", Target: fastOther, TTL: "1m"}, "test", ""); err != nil {
		t.Fatal(err)
	}
	version := other.State().Version
	clk := fakeClock(a)
	if _, err := a.DrainTarget("openai", 0, "", "test"); !errors.Is(err, ErrBackendConflict) {
		t.Fatalf("err = %v", err)
	}
	if st := a.State(); len(st.Overrides) != 1 || st.Version != version {
		t.Fatalf("State = %+v", st)
	}
	// The other one expires before the drop is committed: one commit tells of both.
	clk.advance(2 * time.Minute)
	a.mu.Lock()
	a.expireLocked()
	a.mu.Unlock()
	waitFor(t, "the drop to be committed", func() bool { return a.State().Version == version+1 })
	checkSaved(t, a)
	for _, e := range a.AuditLog(0) {
		if e.Action == "overrides_dropped" && strings.Contains(e.Detail, "virtual/code-sub#simple (invalid: ") && strings.Contains(e.Detail, expiredDetail) {
			return
		}
	}
	t.Fatalf("audit log = %+v", a.AuditLog(0))
}

func TestFreshBackend(t *testing.T) {
	mgr, b := setupPersisted(t)
	if v, r := mgr.State().Version, mgr.router.Snapshot().Version; v != 1 || r != 1 {
		t.Fatalf("version = %d, the router's %d, want 1", v, r)
	}
	if got, want := series(t, mgr), map[string]float64{
		"marv_control_conflicts_total": 0, "marv_overrides_dropped_total expired": 0, "marv_overrides_dropped_total invalid": 0,
	}; !reflect.DeepEqual(got, want) {
		t.Errorf("metrics = %v, want %v", got, want)
	}
	if _, _, err := mgr.Drain(context.Background(), DrainRequest{Target: "openai", DryRun: true}, "rest", "me"); err != nil {
		t.Fatal(err)
	}
	waitFor(t, "the dry run's audit entry", func() bool {
		st, _ := b.ControlBackend.Load(context.Background())
		return len(st.Audit) == 1
	})
	if again := restart(t, b, nil); again.State().Version != 1 || len(again.AuditLog(0)) != 1 {
		t.Fatalf("after a restart: version %d, audit log %+v", again.State().Version, again.AuditLog(0))
	}
}

func TestRejectedChangesAreAudited(t *testing.T) {
	ctx := context.Background()
	mgr, b := setupPersisted(t)
	long := strings.Repeat("\u00e9", 1000)
	for action, reject := range map[string]func() error{
		"drain_target": func() error {
			_, _, err := mgr.Drain(ctx, DrainRequest{Target: long, DryRun: true}, "rest", "me")
			return err
		},
		"undrain_target": func() error {
			_, _, err := mgr.Undrain(ctx, DrainRequest{Target: "openai", ExpectedVersion: 99, DryRun: true}, "rest", "me")
			return err
		},
		"update_route": func() error {
			_, err := mgr.UpdateRoute(ctx, UpdateRouteRequest{VirtualModel: "virtual/gone", Target: fastOther, DryRun: true}, "rest", "me")
			return err
		},
		"rollback": func() error {
			_, err := mgr.Rollback(ctx, RollbackRequest{ToVersion: 99, DryRun: true}, "rest", "me")
			return err
		},
	} {
		if err := reject(); err == nil {
			t.Fatalf("%s: accepted", action)
		}
		e := mgr.AuditLog(1)[0]
		if e.Action != action || !strings.HasPrefix(e.Detail, "rejected: ") || e.Version != 1 || e.Actor != "rest" || e.ClaimedActor != "me" || !e.DryRun {
			t.Errorf("%s: audit entry = %+v", action, e)
		}
		if len(e.Detail) > 510 || !utf8.ValidString(e.Detail) {
			t.Errorf("%s: detail has %d bytes: %q", action, len(e.Detail), e.Detail)
		}
	}
	waitFor(t, "the entries to be stored", func() bool {
		st, _ := b.ControlBackend.Load(ctx)
		return len(st.Audit) == 4
	})
}

// A Manager that failed to start does not act when an override expires later.
func TestFailedStartLeavesNoExpiry(t *testing.T) {
	old, b := setupPersisted(t)
	clk := fakeClock(old)
	clk.advance(-time.Hour)
	if err := retarget(old, fastOther, "1m"); err != nil { // dropped by the start
		t.Fatal(err)
	}
	if _, err := old.UpdateRoute(context.Background(), UpdateRouteRequest{VirtualModel: "virtual/router-root", ClassName: "coding", Target: fastOther, TTL: "1h0m1s"}, "test", ""); err != nil {
		t.Fatal(err)
	}
	b.OnCommit.Set(errors.New("down"), 0, false)
	if _, err := startOn(t, b, 50*time.Millisecond, nil); err == nil {
		t.Fatal("started")
	}
	b.OnCommit.Set(nil, 0, false)
	calls := b.OnCommit.Calls()
	if time.Sleep(1500 * time.Millisecond); b.OnCommit.Calls() != calls {
		t.Fatal("it committed an expiry")
	}
}

// A commit that was stored although its outcome could not be told gets into force later.
func TestUnknownOutcomeIsResolved(t *testing.T) {
	mgr, b := setupPersisted(t)
	b.OnAnswer.Set(errors.New("lost"), 0, false)
	b.OnRead.Set(errors.New("down"), 0, false)
	if _, err := mgr.DrainTarget("openai", 0, "", "test"); !errors.Is(err, ErrBackendOutcomeUnknown) {
		t.Fatalf("err = %v", err)
	}
	b.OnAnswer.Set(nil, 0, false)
	waitFor(t, "the drain", func() bool { return hasDrain(mgr.State(), "openai") })
	checkSaved(t, mgr)
	if mgr.conflicts != 0 {
		t.Fatal("counted as a conflict")
	}
}

// If it was not stored, nothing changes, and it is settled.
func TestUnknownOutcomeOfUnstoredCommit(t *testing.T) {
	mgr, b := setupPersisted(t)
	if err := retarget(mgr, fastOther, ""); err != nil {
		t.Fatal(err)
	}
	b.OnCommit.Set(errors.New("down"), 0, false)
	b.OnRead.Set(errors.New("down"), 0, false)
	if _, err := mgr.DrainTarget("openai", 0, "", "test"); !errors.Is(err, ErrBackendOutcomeUnknown) {
		t.Fatalf("err = %v", err)
	}
	b.OnCommit.Set(nil, 0, false)
	before, loads := liveState(mgr), b.OnLoad.Calls()
	mgr.settle()
	mgr.settle()
	if after := liveState(mgr); !reflect.DeepEqual(before, after) {
		t.Fatalf("state changed from\n%+v to\n%+v", before, after)
	}
	if n := b.OnLoad.Calls() - loads; n != 1 {
		t.Fatalf("loaded %d times, want once", n)
	}
}

// A database that was emptied or restored while marv runs does not lift its drains.
func TestStoredVersionGoingBackIsNotAdopted(t *testing.T) {
	mgr, _ := setupPersisted(t)
	if _, err := mgr.DrainTarget("openai", 0, "", "test"); err != nil {
		t.Fatal(err)
	}
	mgr.mu.Lock()
	mgr.savedVersion += 10 // which the backend no longer has
	mgr.mu.Unlock()
	for range 2 {
		if _, err := mgr.DrainTarget("vllm[iapetus]", 0, "", "test"); !errors.Is(err, ErrBackendConflict) {
			t.Fatalf("err = %v", err)
		}
	}
	if st := mgr.State(); len(st.Drains) != 1 || !hasDrain(st, "openai") {
		t.Fatalf("drains = %+v", st.Drains)
	}
}

func TestNotesReachTheBackend(t *testing.T) {
	mgr, b := setupPersisted(t)
	b.OnAppend.Set(nil, 50*time.Millisecond, false)
	start := time.Now()
	for range 3 {
		if _, _, err := mgr.Drain(context.Background(), DrainRequest{Target: "openai", DryRun: true}, "rest", "me"); err != nil {
			t.Fatal(err)
		}
	}
	if d := time.Since(start); d > 50*time.Millisecond {
		t.Errorf("dry runs waited for the backend: %s", d)
	}
	waitFor(t, "the entries", func() bool {
		st, _ := b.ControlBackend.Load(context.Background())
		return len(st.Audit) == 3
	})
	st, _ := b.ControlBackend.Load(context.Background())
	if e := st.Audit[0]; !e.DryRun || e.Action != "drain_target" || e.ClaimedActor != "me" || st.Version != 0 {
		t.Fatalf("stored %+v at version %d", e, st.Version)
	}
}

func TestStartPrunes(t *testing.T) {
	ctx := context.Background()
	b := storetest.NewControlBackend()
	now := time.Now().UTC()
	for _, age := range []time.Duration{91 * 24 * time.Hour, 89 * 24 * time.Hour} {
		if err := b.AppendAudit(ctx, AuditEntry{Timestamp: now.Add(-age), Action: "old"}); err != nil {
			t.Fatal(err)
		}
	}
	restart(t, b, nil)
	waitFor(t, "the old entry to go", func() bool {
		st, _ := b.Load(ctx)
		return len(st.Audit) == 1
	})
}

func TestNoMetricsWithoutBackend(t *testing.T) {
	mgr, _, _, _ := setupTestControl(t)
	if got := series(t, mgr); len(got) != 0 {
		t.Fatalf("metrics = %v", got)
	}
}
