package storetest

import (
	"context"
	"errors"
	"fmt"
	"reflect"
	"sync"
	"testing"
	"time"

	"github.com/mwpastore/marv/internal/store"
)

// testTTL is the TTL the implementation under test is built with.
const testTTL = time.Hour

// Two virtual keys, models and so on, so that a key compared by only part of itself shows.
func sessionKeys() []store.SessionKey {
	base := store.SessionKey{VirtualKeyID: "vk", BaseModel: "virtual/m", SessionID: "s"}
	out := []store.SessionKey{base}
	for _, change := range []func(*store.SessionKey){
		func(k *store.SessionKey) { k.VirtualKeyID = "other" },
		func(k *store.SessionKey) { k.BaseModel = "virtual/other" },
		func(k *store.SessionKey) { k.LocalOnly = true },
		func(k *store.SessionKey) { k.SessionID = "other" },
	} {
		k := base
		change(&k)
		out = append(out, k)
	}
	return out
}

func stateKeys() []store.ResponseStateKey {
	return []store.ResponseStateKey{
		{VirtualKeyID: "vk", Kind: store.ResponseStateResponse, ID: "a"},
		{VirtualKeyID: "other", Kind: store.ResponseStateResponse, ID: "a"},
		{VirtualKeyID: "vk", Kind: store.ResponseStateConversation, ID: "a"},
		{VirtualKeyID: "vk", Kind: store.ResponseStateResponse, ID: "b"},
	}
}

// Values with every field set, so that one an implementation forgets shows.
func pin(target string, at time.Time) store.SessionPin {
	return store.SessionPin{TargetID: target, VirtualModelID: "virtual/m", ClassName: "big", ClassIndex: 2, UpdatedAt: at, Floors: map[string]string{"virtual/m": "big"}}
}

func state(target string, at time.Time) store.ResponseState {
	return store.ResponseState{TargetID: target, ProviderID: "p", KeyFingerprint: "fp", Tokens: 7, UpdatedAt: at}
}

// pins and states return values to write over one another: every field set, every field set
// to something else, and as empty as marv writes them (a simple virtual model's pin; state
// on a keyless provider whose size is unknown).
func pins(at time.Time) []store.SessionPin {
	return []store.SessionPin{
		pin("p/m", at),
		{TargetID: "q/n", VirtualModelID: "virtual/n", ClassName: "small", ClassIndex: 1, UpdatedAt: at.Add(time.Second), Floors: map[string]string{"virtual/n": "small", "virtual/o": "mid"}},
		{TargetID: "p/m", ClassIndex: -1, UpdatedAt: at.Add(2 * time.Second)},
	}
}

func states(at time.Time) []store.ResponseState {
	return []store.ResponseState{
		state("p/m", at),
		{TargetID: "q/n", ProviderID: "q", KeyFingerprint: "other", Tokens: 9, UpdatedAt: at.Add(time.Second)},
		{TargetID: "p/m", ProviderID: "p", UpdatedAt: at.Add(2 * time.Second)},
	}
}

// An instant is the same in any location, and no floors are the same as an empty map.
func normalPin(p store.SessionPin) store.SessionPin {
	p.UpdatedAt = p.UpdatedAt.UTC()
	if len(p.Floors) == 0 {
		p.Floors = nil
	}
	return p
}

func normalState(s store.ResponseState) store.ResponseState {
	s.UpdatedAt = s.UpdatedAt.UTC()
	return s
}

// SessionStore tests an implementation of store.SessionStore that holds maxEntries pins for
// an hour.
func SessionStore(t *testing.T, newStore func(maxEntries int, ttl time.Duration) store.SessionStore) {
	ctx := context.Background()
	t.Run("keys, overwrite and delete", func(t *testing.T) {
		s, now := newStore(100, testTTL), time.Now()
		keys := sessionKeys()
		for i, k := range keys {
			s.Set(ctx, k, pin(fmt.Sprint("p/", i), now))
		}
		for i, k := range keys {
			if got, ok := s.Get(ctx, k); !ok || !reflect.DeepEqual(got, pin(fmt.Sprint("p/", i), now)) {
				t.Errorf("%+v: got %+v, %v", k, got, ok)
			}
		}
		s.Set(ctx, keys[0], pin("p/new", now))
		if got, _ := s.Get(ctx, keys[0]); got.TargetID != "p/new" {
			t.Errorf("after overwrite: %+v", got)
		}
		if n := s.Approx(); n != len(keys) {
			t.Errorf("Approx = %d, want %d", n, len(keys))
		}
		s.Delete(ctx, keys[0])
		s.Delete(ctx, keys[0]) // again: not there
		if _, ok := s.Get(ctx, keys[0]); ok {
			t.Error("a deleted pin was returned")
		}
		if _, ok := s.Get(ctx, keys[1]); !ok {
			t.Error("deleting one pin removed another")
		}
	})
	t.Run("expiry", func(t *testing.T) {
		s, keys := newStore(100, testTTL), sessionKeys()
		s.Set(ctx, keys[0], pin("p/m", time.Now().Add(-testTTL-time.Minute)))
		s.Set(ctx, keys[1], pin("p/m", time.Now().Add(-testTTL+time.Minute)))
		s.Set(ctx, keys[2], pin("p/m", time.Time{}))
		if _, ok := s.Get(ctx, keys[0]); ok {
			t.Error("an expired pin was returned")
		}
		if _, ok := s.Get(ctx, keys[1]); !ok {
			t.Error("a pin expired early")
		}
		if got, ok := s.Get(ctx, keys[2]); !ok || time.Since(got.UpdatedAt) > time.Minute {
			t.Errorf("a zero UpdatedAt was not stamped with the current time: %+v", got)
		}
	})
	t.Run("update", func(t *testing.T) {
		s, keys := newStore(100, testTTL), sessionKeys()
		update := func(k store.SessionKey, target string) (cur store.SessionPin, found bool) {
			s.Update(ctx, k, func(c store.SessionPin, f bool) store.SessionPin {
				cur, found = c, f
				return pin(target, time.Time{})
			})
			return cur, found
		}
		if cur, found := update(keys[0], "p/a"); found || !reflect.DeepEqual(cur, store.SessionPin{}) {
			t.Errorf("a missing pin was given as %+v, %v", cur, found)
		}
		if cur, found := update(keys[0], "p/b"); !found || cur.TargetID != "p/a" || cur.UpdatedAt.IsZero() {
			t.Errorf("the stored pin was given as %+v, %v", cur, found)
		}
		if got, ok := s.Get(ctx, keys[0]); !ok || got.TargetID != "p/b" || got.UpdatedAt.IsZero() {
			t.Errorf("after Update: %+v, %v", got, ok)
		}
		s.Set(ctx, keys[1], pin("p/old", time.Now().Add(-testTTL-time.Minute)))
		if cur, found := update(keys[1], "p/new"); found || cur.TargetID != "" {
			t.Errorf("an expired pin was given as %+v, %v", cur, found)
		}
		// Atomic: no increment is lost.
		hammer(func(_, _ int) {
			s.Update(ctx, keys[2], func(c store.SessionPin, _ bool) store.SessionPin {
				c.ClassIndex++
				return store.SessionPin{TargetID: "p/m", ClassIndex: c.ClassIndex}
			})
		})
		if got, _ := s.Get(ctx, keys[2]); got.ClassIndex != 8*50 {
			t.Errorf("%d updates counted, want %d", got.ClassIndex, 8*50)
		}
	})
	t.Run("bound", func(t *testing.T) {
		s, keys := newStore(2, testTTL), sessionKeys()
		s.Set(ctx, keys[0], pin("p/m", time.Time{}))
		s.Set(ctx, keys[1], pin("p/m", time.Time{}))
		s.Get(ctx, keys[0])
		s.Set(ctx, keys[2], pin("p/m", time.Time{}))
		if _, ok := s.Get(ctx, keys[1]); ok || s.Approx() != 2 {
			t.Errorf("the least recently used pin was kept, Approx = %d", s.Approx())
		}
		if _, ok := s.Get(ctx, keys[0]); !ok {
			t.Error("a recently used pin was evicted")
		}
	})
	t.Run("concurrent use", func(t *testing.T) {
		s := newStore(8, testTTL)
		hammer(func(g, i int) {
			k := store.SessionKey{SessionID: fmt.Sprint(i % 12)}
			s.Set(ctx, k, pin("p/m", time.Time{}))
			s.Get(ctx, k)
			if g == 0 {
				s.Delete(ctx, k)
			}
			s.Approx()
		})
		if n := s.Approx(); n > 8 {
			t.Errorf("Approx = %d exceeds the bound", n)
		}
	})
}

// ResponseStateStore tests an implementation of store.ResponseStateStore that holds
// maxEntries entries for an hour.
func ResponseStateStore(t *testing.T, newStore func(maxEntries int, ttl time.Duration) store.ResponseStateStore) {
	ctx := context.Background()
	t.Run("keys and overwrite", func(t *testing.T) {
		s, now := newStore(100, testTTL), time.Now()
		keys := stateKeys()
		for i, k := range keys {
			s.Set(ctx, k, state(fmt.Sprint("p/", i), now))
		}
		for i, k := range keys {
			if got, ok := s.Get(ctx, k); !ok || !reflect.DeepEqual(got, state(fmt.Sprint("p/", i), now)) {
				t.Errorf("%+v: got %+v, %v", k, got, ok)
			}
		}
		s.Set(ctx, keys[0], state("p/new", now))
		if got, _ := s.Get(ctx, keys[0]); got.TargetID != "p/new" {
			t.Errorf("after overwrite: %+v", got)
		}
		if n := s.Approx(); n != len(keys) {
			t.Errorf("Approx = %d, want %d", n, len(keys))
		}
	})
	t.Run("set if absent", func(t *testing.T) {
		s, keys := newStore(100, testTTL), stateKeys()
		if !s.SetIfAbsent(ctx, keys[0], state("p/first", time.Time{})) || s.SetIfAbsent(ctx, keys[0], state("p/second", time.Time{})) {
			t.Error("SetIfAbsent misreports whether it stored the entry")
		}
		if got, ok := s.Get(ctx, keys[0]); !ok || got.TargetID != "p/first" || got.UpdatedAt.IsZero() {
			t.Errorf("got %+v, %v", got, ok)
		}
		s.Set(ctx, keys[1], state("p/old", time.Now().Add(-testTTL-time.Minute)))
		if !s.SetIfAbsent(ctx, keys[1], state("p/new", time.Time{})) {
			t.Error("an expired entry counted as present")
		}
	})
	t.Run("expiry", func(t *testing.T) {
		s, keys := newStore(100, testTTL), stateKeys()
		s.Set(ctx, keys[0], state("p/m", time.Now().Add(-testTTL-time.Minute)))
		s.Set(ctx, keys[1], state("p/m", time.Now().Add(-testTTL+time.Minute)))
		s.Set(ctx, keys[2], state("p/m", time.Time{}))
		if _, ok := s.Get(ctx, keys[0]); ok {
			t.Error("an expired entry was returned")
		}
		if _, ok := s.Get(ctx, keys[1]); !ok {
			t.Error("an entry expired early")
		}
		if got, ok := s.Get(ctx, keys[2]); !ok || time.Since(got.UpdatedAt) > time.Minute {
			t.Errorf("a zero UpdatedAt was not stamped with the current time: %+v", got)
		}
	})
	t.Run("bound", func(t *testing.T) {
		s, keys := newStore(2, testTTL), stateKeys()
		s.Set(ctx, keys[0], state("p/m", time.Time{}))
		s.Set(ctx, keys[1], state("p/m", time.Time{}))
		s.SetIfAbsent(ctx, keys[0], state("p/m", time.Time{})) // present, but counts as use
		s.Set(ctx, keys[2], state("p/m", time.Time{}))
		if s.Approx() != 2 || s.Evictions() != 1 {
			t.Errorf("Approx = %d, Evictions = %d, want 2 and 1", s.Approx(), s.Evictions())
		}
		if _, ok := s.Get(ctx, keys[0]); !ok {
			t.Error("a recently used entry was evicted")
		}
	})
	t.Run("concurrent use", func(t *testing.T) {
		s := newStore(8, testTTL)
		hammer(func(_, i int) {
			k := store.ResponseStateKey{ID: fmt.Sprint(i % 12)}
			s.Set(ctx, k, state("p/m", time.Time{}))
			s.SetIfAbsent(ctx, k, state("p/m", time.Time{}))
			s.Get(ctx, k)
			s.Approx()
		})
		if n := s.Approx(); n > 8 {
			t.Errorf("Approx = %d exceeds the bound", n)
		}
	})
}

// SessionBackend tests an implementation of store.SessionBackend. newBackend returns an
// empty one.
func SessionBackend(t *testing.T, newBackend func(t *testing.T, ttl time.Duration) store.SessionBackend) {
	b := newBackend(t, testTTL)
	backend(t, backendUnderTest[store.SessionKey, store.SessionPin]{
		reset: func(t *testing.T) { b = newBackend(t, testTTL) },
		keys:  sessionKeys(), value: pin, values: pins, normal: normalPin,
		get: func(ctx context.Context, k store.SessionKey) (store.SessionPin, bool, error) { return b.Get(ctx, k) },
		set: func(ctx context.Context, k store.SessionKey, p store.SessionPin) error { return b.Set(ctx, k, p) },
		recent: func(ctx context.Context, n int) ([]store.SessionKey, []store.SessionPin, error) {
			es, err := b.LoadRecent(ctx, n)
			var ks []store.SessionKey
			var ps []store.SessionPin
			for _, e := range es {
				ks, ps = append(ks, e.Key), append(ps, e.Pin)
			}
			return ks, ps, err
		},
		prune: func(ctx context.Context, now time.Time, n int) (store.PruneResult, error) {
			return b.Prune(ctx, now, n)
		},
	})
	t.Run("delete", func(t *testing.T) {
		ctx, b, keys := context.Background(), newBackend(t, testTTL), sessionKeys()
		must(t, b.Set(ctx, keys[0], pin("p/a", time.Now())))
		must(t, b.Set(ctx, keys[1], pin("p/b", time.Now())))
		must(t, b.Delete(ctx, keys[0]))
		must(t, b.Delete(ctx, keys[0]))
		if _, ok, err := b.Get(ctx, keys[0]); ok || err != nil {
			t.Errorf("a deleted row: found %v, err %v", ok, err)
		}
		if _, ok, _ := b.Get(ctx, keys[1]); !ok {
			t.Error("deleting one row removed another")
		}
		if err := b.Delete(canceled(), keys[1]); !errors.Is(err, context.Canceled) {
			t.Errorf("Delete with a done context: %v", err)
		}
	})
}

// ResponseStateBackend tests an implementation of store.ResponseStateBackend. newBackend
// returns an empty one.
func ResponseStateBackend(t *testing.T, newBackend func(t *testing.T, ttl time.Duration) store.ResponseStateBackend) {
	b := newBackend(t, testTTL)
	backend(t, backendUnderTest[store.ResponseStateKey, store.ResponseState]{
		reset: func(t *testing.T) { b = newBackend(t, testTTL) },
		keys:  stateKeys(), value: state, values: states, normal: normalState,
		get: func(ctx context.Context, k store.ResponseStateKey) (store.ResponseState, bool, error) {
			return b.Get(ctx, k)
		},
		set: func(ctx context.Context, k store.ResponseStateKey, s store.ResponseState) error {
			return b.Set(ctx, k, s)
		},
		recent: func(ctx context.Context, n int) ([]store.ResponseStateKey, []store.ResponseState, error) {
			es, err := b.LoadRecent(ctx, n)
			var ks []store.ResponseStateKey
			var ss []store.ResponseState
			for _, e := range es {
				ks, ss = append(ks, e.Key), append(ss, e.State)
			}
			return ks, ss, err
		},
		prune: func(ctx context.Context, now time.Time, n int) (store.PruneResult, error) {
			return b.Prune(ctx, now, n)
		},
	})
	t.Run("set if absent", func(t *testing.T) {
		ctx, b, keys := context.Background(), newBackend(t, testTTL), stateKeys()
		must(t, b.SetIfAbsent(ctx, keys[0], state("p/first", time.Now())))
		must(t, b.SetIfAbsent(ctx, keys[0], state("p/second", time.Now())))
		// Over an expired row it writes a whole new one, whatever is and is not set in it.
		for _, fresh := range states(time.Now().UTC().Truncate(time.Millisecond)) {
			must(t, b.Set(ctx, keys[1], state("p/old", time.Now().Add(-testTTL-time.Minute))))
			must(t, b.SetIfAbsent(ctx, keys[1], fresh))
			if got, ok, err := b.Get(ctx, keys[1]); !ok || err != nil || normalState(got) != fresh {
				t.Errorf("over an expired row: got %+v, %v, %v, want %+v", got, ok, err, fresh)
			}
		}
		for k, want := range map[store.ResponseStateKey]string{keys[0]: "p/first"} {
			if got, ok, err := b.Get(ctx, k); !ok || err != nil || got.TargetID != want {
				t.Errorf("got %+v, %v, %v, want %s", got, ok, err, want)
			}
		}
		if err := b.SetIfAbsent(canceled(), keys[2], state("p/m", time.Now())); !errors.Is(err, context.Canceled) {
			t.Errorf("SetIfAbsent with a done context: %v", err)
		}
	})
}

// backendUnderTest is what the two backends have in common.
type backendUnderTest[K comparable, V any] struct {
	reset  func(*testing.T)
	keys   []K
	value  func(target string, updated time.Time) V
	values func(updated time.Time) []V // to write over one another
	normal func(V) V                   // equal values become identical
	get    func(context.Context, K) (V, bool, error)
	set    func(context.Context, K, V) error
	recent func(context.Context, int) ([]K, []V, error)
	prune  func(context.Context, time.Time, int) (store.PruneResult, error)
}

func backend[K comparable, V any](t *testing.T, b backendUnderTest[K, V]) {
	ctx := context.Background()
	// Databases keep microseconds and no location.
	now := time.Now().UTC().Truncate(time.Millisecond)
	ago := func(d time.Duration) time.Time { return now.Add(-d) }

	t.Run("keys and overwrite", func(t *testing.T) {
		b.reset(t)
		for i, k := range b.keys {
			must(t, b.set(ctx, k, b.value(fmt.Sprint("p/", i), now)))
		}
		for i, k := range b.keys {
			if got, ok, err := b.get(ctx, k); !ok || err != nil || !reflect.DeepEqual(b.normal(got), b.value(fmt.Sprint("p/", i), now)) {
				t.Errorf("%+v: got %+v, %v, %v", k, got, ok, err)
			}
		}
	})
	t.Run("every field is replaced", func(t *testing.T) {
		b.reset(t)
		vs := b.values(now)
		for from := range vs {
			for to := range vs {
				must(t, b.set(ctx, b.keys[0], vs[from]))
				must(t, b.set(ctx, b.keys[0], vs[to]))
				if got, ok, err := b.get(ctx, b.keys[0]); !ok || err != nil || !reflect.DeepEqual(b.normal(got), b.normal(vs[to])) {
					t.Errorf("value %d over %d: got %+v, %v, %v, want %+v", to, from, got, ok, err, vs[to])
				}
			}
			if _, rows, err := b.recent(ctx, 1); err != nil || len(rows) != 1 || !reflect.DeepEqual(b.normal(rows[0]), b.normal(vs[len(vs)-1])) {
				t.Errorf("LoadRecent: %+v, %v", rows, err)
			}
		}
	})
	t.Run("missing", func(t *testing.T) {
		b.reset(t)
		if _, ok, err := b.get(ctx, b.keys[0]); ok || err != nil {
			t.Errorf("a missing row: found %v, err %v", ok, err)
		}
		if ks, _, err := b.recent(ctx, 5); len(ks) != 0 || err != nil {
			t.Errorf("LoadRecent of an empty table: %v, %v", ks, err)
		}
	})
	t.Run("expiry", func(t *testing.T) {
		b.reset(t)
		must(t, b.set(ctx, b.keys[0], b.value("p/old", ago(testTTL+time.Minute))))
		must(t, b.set(ctx, b.keys[1], b.value("p/m", ago(testTTL-time.Minute))))
		if _, ok, err := b.get(ctx, b.keys[0]); ok || err != nil {
			t.Errorf("an expired row: found %v, err %v", ok, err)
		}
		if _, ok, _ := b.get(ctx, b.keys[1]); !ok {
			t.Error("a row expired early")
		}
		if ks, _, err := b.recent(ctx, 5); err != nil || !reflect.DeepEqual(ks, b.keys[1:2]) {
			t.Errorf("LoadRecent = %v, %v, want only the unexpired row", ks, err)
		}
		// Overwriting a row restarts its life.
		must(t, b.set(ctx, b.keys[0], b.value("p/again", now)))
		if _, ok, _ := b.get(ctx, b.keys[0]); !ok {
			t.Error("an overwritten row kept its old expiry")
		}
	})
	t.Run("load recent", func(t *testing.T) {
		b.reset(t)
		// Written out of order.
		for _, i := range []int{2, 0, 3, 1} {
			must(t, b.set(ctx, b.keys[i], b.value(fmt.Sprint("p/", i), ago(time.Duration(i)*time.Minute))))
		}
		ks, vs, err := b.recent(ctx, 3)
		if err != nil || !reflect.DeepEqual(ks, b.keys[:3]) {
			t.Fatalf("LoadRecent(3) = %v, %v, want the three newest, newest first", ks, err)
		}
		if !reflect.DeepEqual(b.normal(vs[1]), b.value("p/1", ago(time.Minute))) {
			t.Errorf("LoadRecent value = %+v", vs[1])
		}
		if ks, _, err := b.recent(ctx, 100); len(ks) != 4 || err != nil {
			t.Errorf("LoadRecent(100) = %d rows, %v, want all 4", len(ks), err)
		}
	})
	t.Run("prune", func(t *testing.T) {
		b.reset(t)
		must(t, b.set(ctx, b.keys[0], b.value("p/expired", ago(testTTL+time.Minute))))
		for i := 1; i < 4; i++ {
			must(t, b.set(ctx, b.keys[i], b.value("p/m", ago(time.Duration(i)*time.Minute))))
		}
		if res, err := b.prune(ctx, now, 0); err != nil || res != (store.PruneResult{Expired: 1}) {
			t.Errorf("without a cap: %+v, %v", res, err)
		}
		if res, err := b.prune(ctx, now, 3); err != nil || res != (store.PruneResult{}) {
			t.Errorf("at the cap: %+v, %v", res, err)
		}
		if res, err := b.prune(ctx, now, 1); err != nil || res != (store.PruneResult{OverCap: 2}) {
			t.Errorf("over the cap: %+v, %v", res, err)
		}
		if ks, _, _ := b.recent(ctx, 5); !reflect.DeepEqual(ks, b.keys[1:2]) {
			t.Errorf("left %v, want the newest row", ks)
		}
		if res, err := b.prune(ctx, now.Add(2*testTTL), 1); err != nil || res != (store.PruneResult{Expired: 1}) {
			t.Errorf("later: %+v, %v (now is the caller's)", res, err)
		}
	})
	t.Run("prune expired rows before counting", func(t *testing.T) {
		b.reset(t)
		must(t, b.set(ctx, b.keys[0], b.value("p/expired", ago(testTTL+time.Minute))))
		for i := 1; i < 4; i++ {
			must(t, b.set(ctx, b.keys[i], b.value("p/m", ago(time.Duration(i)*time.Minute))))
		}
		if res, err := b.prune(ctx, now, 2); err != nil || res != (store.PruneResult{Expired: 1, OverCap: 1}) {
			t.Errorf("with an expired row: %+v, %v", res, err)
		}
		if ks, _, _ := b.recent(ctx, 5); !reflect.DeepEqual(ks, b.keys[1:3]) {
			t.Errorf("left %v, want the two newest rows", ks)
		}
		if res, err := b.prune(ctx, now, -1); err != nil || res != (store.PruneResult{}) {
			t.Errorf("a negative cap: %+v, %v, want none", res, err)
		}
	})
	t.Run("ties", func(t *testing.T) {
		b.reset(t)
		for _, k := range b.keys {
			must(t, b.set(ctx, k, b.value("p/m", now)))
		}
		if res, err := b.prune(ctx, now, 2); err != nil || res.OverCap != len(b.keys)-2 {
			t.Errorf("prune of equally old rows: %+v, %v, want exactly the cap left", res, err)
		}
		if ks, _, err := b.recent(ctx, 1); len(ks) != 1 || err != nil {
			t.Errorf("LoadRecent(1) of equally old rows: %d, %v", len(ks), err)
		}
	})
	t.Run("cancellation", func(t *testing.T) {
		b.reset(t)
		must(t, b.set(ctx, b.keys[0], b.value("p/m", now)))
		_, _, getErr := b.get(canceled(), b.keys[0])
		_, _, recentErr := b.recent(canceled(), 1)
		_, pruneErr := b.prune(canceled(), now, 1)
		for op, err := range map[string]error{"Get": getErr, "LoadRecent": recentErr, "Prune": pruneErr, "Set": b.set(canceled(), b.keys[0], b.value("p/m", now))} {
			if !errors.Is(err, context.Canceled) {
				t.Errorf("%s with a done context: %v", op, err)
			}
		}
	})
	t.Run("concurrent use", func(t *testing.T) {
		b.reset(t)
		hammer(func(g, i int) {
			k := b.keys[i%len(b.keys)]
			if err := b.set(ctx, k, b.value("p/m", now)); err != nil {
				t.Error(err)
			}
			if _, _, err := b.get(ctx, k); err != nil {
				t.Error(err)
			}
			if g == 0 && i%10 == 0 {
				if _, err := b.prune(ctx, now, 2); err != nil {
					t.Error(err)
				}
			}
		})
	})
}

func hammer(do func(goroutine, i int)) {
	var wg sync.WaitGroup
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; i < 50; i++ {
				do(g, i)
			}
		}()
	}
	wg.Wait()
}

func canceled() context.Context {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	return ctx
}

func must(t *testing.T, err error) {
	t.Helper()
	if err != nil {
		t.Fatal(err)
	}
}
