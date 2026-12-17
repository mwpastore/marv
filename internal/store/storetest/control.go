package storetest

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"reflect"
	"slices"
	"sort"
	"sync"
	"testing"
	"time"

	"github.com/mwpastore/marv/internal/config"
	"github.com/mwpastore/marv/internal/store"
)

// memoryControl is a store.ControlBackend in memory. What survives a restart of marv is
// what it holds, so a second control plane on the same one stands for a restart, or for
// another instance.
type memoryControl struct {
	mu       sync.Mutex
	commitID string
	state    store.ControlState
	drains   map[string]store.DrainEntry
}

// NewControlBackend returns an empty store.ControlBackend in memory.
func NewControlBackend() store.ControlBackend {
	return &memoryControl{drains: map[string]store.DrainEntry{}}
}

func (b *memoryControl) Load(ctx context.Context) (store.ControlState, error) {
	if err := ctx.Err(); err != nil {
		return store.ControlState{}, err
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	out := b.state
	out.Overrides = maps.Clone(b.state.Overrides)
	out.History = slices.Clone(b.state.History)
	out.Audit = slices.Clone(b.state.Audit)
	now := time.Now()
	for _, d := range b.drains {
		if d.ExpiresAt.IsZero() || d.ExpiresAt.After(now) {
			out.Drains = append(out.Drains, d)
		}
	}
	return out, nil
}

func (b *memoryControl) Commit(ctx context.Context, c store.ControlCommit) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.state.Version != c.ExpectedVersion {
		return fmt.Errorf("%w: stored %d, expected %d", store.ErrCommitConflict, b.state.Version, c.ExpectedVersion)
	}
	b.state.Version, b.commitID = c.History.Version, c.ID
	if c.ReplaceOverrides {
		b.state.Overrides = maps.Clone(c.History.Overrides)
	}
	if c.DrainSave != nil {
		b.drains[c.DrainSave.Target] = *c.DrainSave
	}
	for _, target := range c.DrainRemove {
		delete(b.drains, target)
	}
	b.state.History = last(append(b.state.History, c.History), store.MaxControlHistory)
	b.state.Audit = last(append(b.state.Audit, c.Audit), store.MaxControlAudit)
	return nil
}

func (b *memoryControl) AppendAudit(ctx context.Context, e store.AuditEntry) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	b.state.Audit = last(append(b.state.Audit, e), store.MaxControlAudit)
	return nil
}

func (b *memoryControl) Prune(ctx context.Context, p store.ControlPrune) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	maps.DeleteFunc(b.drains, func(_ string, d store.DrainEntry) bool { return !d.ExpiresAt.IsZero() && !d.ExpiresAt.After(p.Now) })
	b.state.Audit = slices.DeleteFunc(slices.Clone(b.state.Audit), func(e store.AuditEntry) bool { return e.Timestamp.Before(p.AuditBefore) })
	b.state.History = last(b.state.History, p.MaxHistory)
	return nil
}

func last[T any](s []T, n int) []T { return s[max(0, len(s)-n):] }

func (b *memoryControl) ReadVersion(ctx context.Context) (uint64, string, error) {
	if err := ctx.Err(); err != nil {
		return 0, "", err
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.state.Version, b.commitID, nil
}

// FaultyControl wraps a backend so that its calls go through a Fault.
type FaultyControl struct {
	store.ControlBackend
	OnCommit Fault // before a commit is stored
	OnAnswer Fault // after it is, so that it is stored although Commit returns an error
	OnRead   Fault // ReadVersion
	OnLoad   Fault
	OnAppend Fault // AppendAudit
	OnPrune  Fault
}

func (b *FaultyControl) Prune(ctx context.Context, p store.ControlPrune) error {
	if err := b.OnPrune.apply(ctx); err != nil {
		return err
	}
	return b.ControlBackend.Prune(ctx, p)
}

func (b *FaultyControl) Load(ctx context.Context) (store.ControlState, error) {
	if err := b.OnLoad.apply(ctx); err != nil {
		return store.ControlState{}, err
	}
	return b.ControlBackend.Load(ctx)
}

func (b *FaultyControl) AppendAudit(ctx context.Context, e store.AuditEntry) error {
	if err := b.OnAppend.apply(ctx); err != nil {
		return err
	}
	return b.ControlBackend.AppendAudit(ctx, e)
}

func (b *FaultyControl) Commit(ctx context.Context, c store.ControlCommit) error {
	if err := b.OnCommit.apply(ctx); err != nil {
		return err
	}
	if err := b.ControlBackend.Commit(ctx, c); err != nil {
		return err
	}
	return b.OnAnswer.apply(ctx)
}

func (b *FaultyControl) ReadVersion(ctx context.Context) (uint64, string, error) {
	if err := b.OnRead.apply(ctx); err != nil {
		return 0, "", err
	}
	return b.ControlBackend.ReadVersion(ctx)
}

// ControlBackend tests an implementation of store.ControlBackend. newBackend returns an
// empty one.
func ControlBackend(t *testing.T, newBackend func(*testing.T) store.ControlBackend) {
	ctx := context.Background()
	now := time.Now().UTC().Truncate(time.Millisecond) // what any database can hold
	local := "local/m"
	override := func(target string) store.RouteOverride {
		return store.RouteOverride{
			VirtualModel: "virtual/m", ClassName: "big", Target: target, HasFallbacks: true,
			Fallbacks:     []config.FallbackTarget{{Target: "p/a", Weight: 60}, {Target: "p/b", Weight: 40}},
			LocalFallback: &local, UpdatedAt: now, ExpiresAt: now.Add(time.Hour),
		}
	}
	// commit returns a commit that moves the version from v-1 to v and changes nothing else.
	commit := func(v uint64, overrides map[string]store.RouteOverride) store.ControlCommit {
		return store.ControlCommit{
			ID: fmt.Sprintf("commit-%d", v), ExpectedVersion: v - 1,
			History: store.VersionRecord{Version: v, Overrides: overrides},
			Audit:   store.AuditEntry{Timestamp: now, Version: v, Actor: "rest", ClaimedActor: "me", Action: "act", Detail: "detail"},
		}
	}
	mustCommit := func(t *testing.T, b store.ControlBackend, c store.ControlCommit) {
		t.Helper()
		if err := b.Commit(ctx, c); err != nil {
			t.Fatalf("commit %d: %v", c.History.Version, err)
		}
	}
	load := func(t *testing.T, b store.ControlBackend) store.ControlState {
		t.Helper()
		st, err := b.Load(ctx)
		if err != nil {
			t.Fatal(err)
		}
		return normalControl(st)
	}

	t.Run("empty", func(t *testing.T) {
		b := newBackend(t)
		if st := load(t, b); !reflect.DeepEqual(st, normalControl(store.ControlState{})) {
			t.Fatalf("loaded %+v", st)
		}
		if v, id, err := b.ReadVersion(ctx); v != 0 || id != "" || err != nil {
			t.Fatalf("version = %d %q %v", v, id, err)
		}
	})

	t.Run("everything in a commit is stored", func(t *testing.T) {
		b := newBackend(t)
		sets := []map[string]store.RouteOverride{
			{"virtual/m#big": override("p/a"), "virtual/n#": {VirtualModel: "virtual/n", Target: "p/b", UpdatedAt: now}},
			{"virtual/m#big": override("p/c")},
			{},
		}
		var want store.ControlState
		for i, set := range sets {
			c := commit(uint64(i+1), set)
			c.ReplaceOverrides = true
			mustCommit(t, b, c)
			want.Version, want.Overrides = c.History.Version, set
			want.History = append(want.History, c.History)
			want.Audit = append(want.Audit, c.Audit)
			if got := load(t, b); !reflect.DeepEqual(got, normalControl(want)) {
				t.Fatalf("after commit %d loaded\n%+v, want\n%+v", i+1, got, normalControl(want))
			}
			if v, id, err := b.ReadVersion(ctx); v != c.History.Version || id != c.ID || err != nil {
				t.Fatalf("version = %d %q %v, want %d %q", v, id, err, c.History.Version, c.ID)
			}
		}
	})

	// The control plane starts at version 1, which it does not commit.
	t.Run("the version can skip", func(t *testing.T) {
		b := newBackend(t)
		expected := uint64(0)
		for _, v := range []uint64{2, 3, 7} {
			c := commit(v, nil)
			c.ExpectedVersion = expected
			mustCommit(t, b, c)
			if got, _, err := b.ReadVersion(ctx); got != v || err != nil {
				t.Fatalf("ReadVersion = %d (%v), want %d", got, err, v)
			}
			if st := load(t, b); st.Version != v || st.History[len(st.History)-1].Version != v {
				t.Fatalf("loaded version %d with history %+v, want %d", st.Version, st.History, v)
			}
			expected = v
		}
	})

	t.Run("expired overrides are loaded", func(t *testing.T) {
		b := newBackend(t)
		o := override("p/a")
		o.ExpiresAt = now.Add(-time.Hour)
		c := commit(1, map[string]store.RouteOverride{"virtual/m#big": o})
		c.ReplaceOverrides = true
		mustCommit(t, b, c)
		if st := load(t, b); len(st.Overrides) != 1 {
			t.Fatalf("overrides = %+v, want the expired one", st.Overrides)
		}
	})

	t.Run("drains are removed by exact target", func(t *testing.T) {
		b := newBackend(t)
		for i, target := range []string{"p", "p/m", "pq"} {
			c := commit(uint64(i+1), nil)
			c.DrainSave = &store.DrainEntry{Target: target, CreatedAt: now}
			mustCommit(t, b, c)
		}
		c := commit(4, nil)
		c.DrainRemove = []string{"p"}
		mustCommit(t, b, c)
		if st := load(t, b); len(st.Drains) != 2 || st.Drains[0].Target != "p/m" || st.Drains[1].Target != "pq" {
			t.Fatalf("drains = %+v, want p/m and pq", st.Drains)
		}
	})

	t.Run("drains", func(t *testing.T) {
		b := newBackend(t)
		drain := func(target, reason string, ttl time.Duration) *store.DrainEntry {
			d := &store.DrainEntry{Target: target, Reason: reason, CreatedAt: now}
			if ttl != 0 {
				d.ExpiresAt = now.Add(ttl)
			}
			return d
		}
		set := map[string]store.RouteOverride{"virtual/m#big": override("p/a")}
		c := commit(1, set)
		c.ReplaceOverrides = true
		mustCommit(t, b, c)
		for i, d := range []*store.DrainEntry{drain("p", "old", 0), drain("p", "new", time.Hour), drain("q/m", "", 0), drain("r", "", 0), drain("s", "", -time.Second)} {
			c := commit(uint64(i+2), set)
			c.DrainSave = d
			mustCommit(t, b, c)
		}
		want := []store.DrainEntry{*drain("p", "new", time.Hour), *drain("q/m", "", 0), *drain("r", "", 0)}
		got := load(t, b)
		if !reflect.DeepEqual(got.Drains, want) {
			t.Fatalf("drains = %+v, want %+v", got.Drains, want)
		}
		if len(got.Overrides) != 1 {
			t.Fatalf("a drain changed the overrides: %+v", got.Overrides)
		}
		// With an override change, as a rollback does, and one that is not there.
		c = commit(7, map[string]store.RouteOverride{})
		c.ReplaceOverrides = true
		c.DrainRemove = []string{"p", "r", "absent"}
		mustCommit(t, b, c)
		if got := load(t, b); !reflect.DeepEqual(got.Drains, want[1:2]) || len(got.Overrides) != 0 {
			t.Fatalf("after removal: drains = %+v, overrides = %+v", got.Drains, got.Overrides)
		}
	})

	t.Run("a conflict stores nothing", func(t *testing.T) {
		b := newBackend(t)
		c := commit(1, map[string]store.RouteOverride{"virtual/m#big": override("p/a")})
		c.ReplaceOverrides = true
		c.DrainSave = &store.DrainEntry{Target: "p", CreatedAt: now}
		mustCommit(t, b, c)
		want := load(t, b)
		for _, expected := range []uint64{0, 2} {
			c := commit(expected+1, map[string]store.RouteOverride{})
			c.ID, c.ReplaceOverrides = "loser", true
			c.DrainSave, c.DrainRemove = &store.DrainEntry{Target: "q", CreatedAt: now}, []string{"p"}
			if err := b.Commit(ctx, c); !errors.Is(err, store.ErrCommitConflict) {
				t.Fatalf("expecting version %d: %v, want a conflict", expected, err)
			}
			if got := load(t, b); !reflect.DeepEqual(got, want) {
				t.Fatalf("the conflict stored something:\n%+v, want\n%+v", got, want)
			}
		}
		if _, id, _ := b.ReadVersion(ctx); id != c.ID {
			t.Fatalf("commit ID = %q, want the winner's", id)
		}
	})

	t.Run("one of several concurrent commits wins", func(t *testing.T) {
		b := newBackend(t)
		const n = 8
		for v := uint64(1); v <= 5; v++ {
			errs := make([]error, n)
			var wg sync.WaitGroup
			for i := range n {
				wg.Go(func() {
					c := commit(v, nil)
					c.ID = fmt.Sprint(i)
					errs[i] = b.Commit(ctx, c)
				})
			}
			wg.Wait()
			winner := ""
			for i, err := range errs {
				switch {
				case err == nil && winner == "":
					winner = fmt.Sprint(i)
				case err == nil:
					t.Fatalf("version %d was committed twice", v)
				case !errors.Is(err, store.ErrCommitConflict):
					t.Fatalf("the loser got %v, want a conflict", err)
				}
			}
			if got, id, _ := b.ReadVersion(ctx); winner == "" || got != v || id != winner {
				t.Fatalf("version = %d by %q, want %d by %q", got, id, v, winner)
			}
		}
		if st := load(t, b); len(st.History) != 5 || len(st.Audit) != 5 {
			t.Fatalf("%d history and %d audit rows for 5 versions", len(st.History), len(st.Audit))
		}
	})

	t.Run("load is bounded", func(t *testing.T) {
		b := newBackend(t)
		const n = store.MaxControlAudit + 5
		for v := uint64(1); v <= n; v++ {
			mustCommit(t, b, commit(v, nil))
		}
		st := load(t, b)
		if len(st.History) != store.MaxControlHistory || len(st.Audit) != store.MaxControlAudit {
			t.Fatalf("loaded %d history and %d audit rows", len(st.History), len(st.Audit))
		}
		for i, rec := range st.History {
			if want := uint64(n - store.MaxControlHistory + 1 + i); rec.Version != want {
				t.Fatalf("history[%d] is version %d, want %d", i, rec.Version, want)
			}
		}
		for i, e := range st.Audit {
			if want := uint64(n - store.MaxControlAudit + 1 + i); e.Version != want {
				t.Fatalf("audit[%d] is version %d, want %d", i, e.Version, want)
			}
		}
	})

	t.Run("audit entries without a change", func(t *testing.T) {
		b := newBackend(t)
		c := commit(1, nil)
		mustCommit(t, b, c)
		note := store.AuditEntry{Timestamp: now.Add(time.Second), Version: 1, Actor: "mcp", ClaimedActor: "me", Action: "drain_target", Detail: "dry", DryRun: true}
		if err := b.AppendAudit(ctx, note); err != nil {
			t.Fatal(err)
		}
		st := load(t, b)
		if want := []store.AuditEntry{c.Audit, note}; !reflect.DeepEqual(st.Audit, want) || st.Version != 1 || len(st.History) != 1 {
			t.Fatalf("loaded %+v, want audit %+v and nothing else new", st, want)
		}
		if v, id, err := b.ReadVersion(ctx); v != 1 || id != c.ID || err != nil {
			t.Fatalf("version = %d %q %v", v, id, err)
		}
	})

	t.Run("one audit log", func(t *testing.T) {
		b := newBackend(t)
		var want []store.AuditEntry
		note := func(version uint64, at time.Duration) {
			t.Helper()
			e := store.AuditEntry{Timestamp: now.Add(at), Version: version, Actor: "rest", Action: "note", Detail: fmt.Sprint(len(want))}
			if err := b.AppendAudit(ctx, e); err != nil {
				t.Fatal(err)
			}
			want = append(want, e)
		}
		entry := func(version uint64, at time.Duration) {
			t.Helper()
			c := commit(version, nil)
			c.ExpectedVersion = version - 1
			if version == 2 {
				c.ExpectedVersion = 0
			}
			c.Audit.Timestamp = now.Add(at)
			mustCommit(t, b, c)
			want = append(want, c.Audit)
		}
		note(1, 0) // a fresh marv is at version 1, which it has not committed
		entry(2, time.Minute)
		note(2, 3*time.Minute)
		entry(3, 2*time.Minute) // made before the last, stored after it
		note(3, 4*time.Minute)
		if got := load(t, b).Audit; !reflect.DeepEqual(got, want) {
			t.Fatalf("audit log =\n%+v, want\n%+v", got, want)
		}
		if err := b.Prune(ctx, store.ControlPrune{Now: now, AuditBefore: now.Add(150 * time.Second), MaxHistory: 50}); err != nil {
			t.Fatal(err)
		}
		if got := load(t, b).Audit; !reflect.DeepEqual(got, []store.AuditEntry{want[2], want[4]}) {
			t.Fatalf("after pruning: %+v", got)
		}
		for range store.MaxControlAudit {
			note(3, time.Hour)
		}
		if got := load(t, b).Audit; !reflect.DeepEqual(got, want[5:]) {
			t.Fatalf("loaded %d entries, want the last %d", len(got), store.MaxControlAudit)
		}
	})

	t.Run("prune", func(t *testing.T) {
		b := newBackend(t)
		set := map[string]store.RouteOverride{"virtual/m#big": override("p/a")} // expires in an hour
		for v := uint64(1); v <= 5; v++ {
			c := commit(v, set)
			c.ReplaceOverrides = v == 1
			c.Audit.Timestamp = now.Add(time.Duration(v) * time.Minute)
			c.DrainSave = &store.DrainEntry{Target: fmt.Sprint("p", v), CreatedAt: now}
			if v > 1 {
				c.DrainSave.ExpiresAt = now.Add(time.Duration(v) * time.Hour)
			}
			mustCommit(t, b, c)
		}
		want := load(t, b)
		if err := b.Prune(ctx, store.ControlPrune{Now: now.Add(3 * time.Hour), AuditBefore: now.Add(3 * time.Minute), MaxHistory: 2}); err != nil {
			t.Fatal(err)
		}
		want.Drains = []store.DrainEntry{want.Drains[0], want.Drains[3], want.Drains[4]} // 2 and 3 expired
		want.Audit, want.History = want.Audit[2:], want.History[3:]
		if got := load(t, b); !reflect.DeepEqual(got, want) {
			t.Fatalf("left\n%+v, want\n%+v", got, want)
		}
		if v, id, err := b.ReadVersion(ctx); v != 5 || id != "commit-5" || err != nil {
			t.Fatalf("version = %d %q %v", v, id, err)
		}
	})

	t.Run("cancelled", func(t *testing.T) {
		b := newBackend(t)
		done, cancel := context.WithCancel(ctx)
		cancel()
		if err := b.AppendAudit(done, store.AuditEntry{Timestamp: now}); err == nil {
			t.Error("AppendAudit succeeded")
		}
		if err := b.Prune(done, store.ControlPrune{}); err == nil {
			t.Error("Prune succeeded")
		}
		if err := b.Commit(done, commit(1, nil)); err == nil || errors.Is(err, store.ErrCommitConflict) {
			t.Errorf("Commit = %v", err)
		}
		if _, err := b.Load(done); err == nil {
			t.Error("Load succeeded")
		}
		if _, _, err := b.ReadVersion(done); err == nil {
			t.Error("ReadVersion succeeded")
		}
		if st := load(t, b); st.Version != 0 {
			t.Errorf("the cancelled commit was stored: %+v", st)
		}
	})
}

// normalControl makes states comparable: times in UTC, no nil maps, drains by target.
func normalControl(st store.ControlState) store.ControlState {
	set := func(in map[string]store.RouteOverride) map[string]store.RouteOverride {
		out := map[string]store.RouteOverride{}
		for k, o := range in {
			o.UpdatedAt, o.ExpiresAt = o.UpdatedAt.UTC(), o.ExpiresAt.UTC()
			out[k] = o
		}
		return out
	}
	st.Overrides = set(st.Overrides)
	st.Drains = append([]store.DrainEntry{}, st.Drains...)
	for i, d := range st.Drains {
		st.Drains[i].CreatedAt, st.Drains[i].ExpiresAt = d.CreatedAt.UTC(), d.ExpiresAt.UTC()
	}
	sort.Slice(st.Drains, func(i, j int) bool { return st.Drains[i].Target < st.Drains[j].Target })
	st.History = append([]store.VersionRecord{}, st.History...)
	for i := range st.History {
		st.History[i].Overrides = set(st.History[i].Overrides)
	}
	st.Audit = append([]store.AuditEntry{}, st.Audit...)
	for i := range st.Audit {
		st.Audit[i].Timestamp = st.Audit[i].Timestamp.UTC()
	}
	return st
}
