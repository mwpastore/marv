package store_test

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"testing"
	"time"

	"github.com/mwpastore/marv/internal/store"
	"github.com/mwpastore/marv/internal/store/storetest"
)

func TestConformance(t *testing.T) {
	memorySessions := func(n int, ttl time.Duration) store.SessionStore { return store.NewMemorySessions(n, ttl) }
	memoryStates := func(n int, ttl time.Duration) store.ResponseStateStore { return store.NewMemoryResponseStates(n, ttl) }
	t.Run("memory sessions", func(t *testing.T) { storetest.SessionStore(t, memorySessions) })
	t.Run("memory response states", func(t *testing.T) { storetest.ResponseStateStore(t, memoryStates) })

	// An adapter is a store like any other. Its backend fails, so that what it keeps in
	// memory has to be enough.
	down := &storetest.Fault{}
	down.Set(errors.New("down"), 0, false)
	t.Run("persisted sessions", func(t *testing.T) {
		storetest.SessionStore(t, func(n int, ttl time.Duration) store.SessionStore {
			return persisted(t, n, ttl, down, store.AdapterOptions{}).Sessions
		})
	})
	t.Run("persisted response states", func(t *testing.T) {
		storetest.ResponseStateStore(t, func(n int, ttl time.Duration) store.ResponseStateStore {
			return persisted(t, n, ttl, down, store.AdapterOptions{}).ResponseStates
		})
	})

	t.Run("reference control backend", func(t *testing.T) {
		storetest.ControlBackend(t, func(*testing.T) store.ControlBackend { return storetest.NewControlBackend() })
	})
	t.Run("reference session backend", func(t *testing.T) {
		storetest.SessionBackend(t, func(_ *testing.T, ttl time.Duration) store.SessionBackend { return storetest.NewSessionBackend(ttl) })
	})
	t.Run("reference response state backend", func(t *testing.T) {
		storetest.ResponseStateBackend(t, func(_ *testing.T, ttl time.Duration) store.ResponseStateBackend {
			return storetest.NewResponseStateBackend(ttl)
		})
	})
}

// persisted returns a Store with both backends behind one Fault.
func persisted(t testing.TB, n int, ttl time.Duration, fault *storetest.Fault, opts store.AdapterOptions) *store.Store {
	t.Helper()
	s := store.NewMemory(n, ttl, n, ttl).WithBackends(store.Backends{
		Sessions:       storetest.FaultySessions{SessionBackend: storetest.NewSessionBackend(ttl), Fault: fault},
		ResponseStates: storetest.FaultyResponseStates{ResponseStateBackend: storetest.NewResponseStateBackend(ttl), Fault: fault},
	}, opts)
	t.Cleanup(func() { closeNow(s) })
	return s
}

// closeNow stops the writers without waiting for what is queued.
func closeNow(s *store.Store) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	_ = s.Close(ctx)
}

// The default deployment has no backend: it must not pay for the possibility, and a backend
// must not slow down the calls memory answers.
func BenchmarkSessionStore(b *testing.B) {
	ctx := context.Background()
	mem := store.NewMemory(10000, time.Hour, 0, 0)
	for name, s := range map[string]*store.Store{
		"memory":               mem,
		"memory, no backends":  store.NewMemory(10000, time.Hour, 0, 0).WithBackends(store.Backends{}, store.AdapterOptions{}),
		"memory and a backend": persisted(b, 10000, time.Hour, &storetest.Fault{}, store.AdapterOptions{}),
	} {
		key := store.SessionKey{SessionID: "s"}
		s.Sessions.Set(ctx, key, store.SessionPin{TargetID: "p/m"})
		b.Run("Get/"+name, func(b *testing.B) {
			for b.Loop() {
				s.Sessions.Get(ctx, key)
			}
		})
		b.Run("Set/"+name, func(b *testing.B) {
			for b.Loop() {
				s.Sessions.Set(ctx, key, store.SessionPin{TargetID: "p/m"})
			}
		})
	}
}

func respKey(id string) store.ResponseStateKey {
	return store.ResponseStateKey{VirtualKeyID: "vk", Kind: store.ResponseStateResponse, ID: id}
}

func stats(t *testing.T, s *store.Store, name string) store.BackendStats {
	t.Helper()
	for _, st := range s.BackendStats() {
		if st.Store == name {
			return st
		}
	}
	t.Fatalf("no stats for %s", name)
	return store.BackendStats{}
}

func eventually(t *testing.T, what string, ok func() bool) {
	t.Helper()
	for deadline := time.Now().Add(5 * time.Second); !ok(); time.Sleep(time.Millisecond) {
		if time.Now().After(deadline) {
			t.Fatalf("timed out waiting for %s", what)
		}
	}
}

func TestWithBackendsLeavesOthersAlone(t *testing.T) {
	mem := store.NewMemory(0, 0, 0, 0)
	same := mem.WithBackends(store.Backends{}, store.AdapterOptions{})
	if same.Sessions != mem.Sessions || same.ResponseStates != mem.ResponseStates || same.BackendStats() != nil {
		t.Error("a store without a backend was wrapped")
	}
	one := mem.WithBackends(store.Backends{Sessions: storetest.NewSessionBackend(time.Hour)}, store.AdapterOptions{})
	if one.Sessions == mem.Sessions || one.ResponseStates != mem.ResponseStates || one.Drains != mem.Drains || len(one.BackendStats()) != 1 {
		t.Error("want only the session store wrapped")
	}
	if err := one.Validate(); err != nil {
		t.Error(err)
	}
	for _, s := range []*store.Store{mem, one, one} { // closing again is harmless
		if err := s.Close(context.Background()); err != nil {
			t.Errorf("Close: %v", err)
		}
	}
}

// What is set reaches the backend, in order and whatever became of the request.
func TestAdapterWritesThrough(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	sessions, states := storetest.NewSessionBackend(time.Hour), storetest.NewResponseStateBackend(time.Hour)
	s := store.NewMemory(0, 0, 0, 0).WithBackends(store.Backends{Sessions: sessions, ResponseStates: states}, store.AdapterOptions{})
	cancel() // the client has gone
	kept, gone := store.SessionKey{SessionID: "kept"}, store.SessionKey{SessionID: "gone"}
	s.Sessions.Set(ctx, kept, store.SessionPin{TargetID: "p/old"})
	s.Sessions.Set(ctx, kept, store.SessionPin{TargetID: "p/new"})
	s.Sessions.Set(ctx, gone, store.SessionPin{TargetID: "p/m"})
	s.Sessions.Delete(ctx, gone)
	s.ResponseStates.Set(ctx, respKey("a"), store.ResponseState{TargetID: "p/a", Tokens: 5})
	if s.ResponseStates.SetIfAbsent(ctx, respKey("a"), store.ResponseState{TargetID: "p/other"}) || !s.ResponseStates.SetIfAbsent(ctx, respKey("b"), store.ResponseState{TargetID: "p/b"}) {
		t.Error("SetIfAbsent misreports")
	}
	// Stored already, though memory does not know it.
	bg := context.Background()
	if err := states.Set(bg, respKey("c"), store.ResponseState{TargetID: "p/c", UpdatedAt: time.Now()}); err != nil {
		t.Fatal(err)
	}
	s.ResponseStates.SetIfAbsent(ctx, respKey("c"), store.ResponseState{TargetID: "p/other"})
	if err := s.Close(bg); err != nil {
		t.Fatal(err)
	}
	if st, _ := s.ResponseStates.Get(bg, respKey("c")); st.TargetID != "p/c" {
		t.Errorf("memory kept %+v over the stored entry", st)
	}
	if st, _ := s.ResponseStates.Get(bg, respKey("b")); st.TargetID != "p/b" {
		t.Errorf("memory has %+v for an entry that was absent", st)
	}

	pin, ok, _ := sessions.Get(bg, kept)
	mem, _ := s.Sessions.Get(bg, kept)
	if !ok || pin.TargetID != "p/new" || pin.UpdatedAt.IsZero() || !pin.UpdatedAt.Equal(mem.UpdatedAt) {
		t.Errorf("stored pin %+v, %v; in memory %+v", pin, ok, mem)
	}
	if _, ok, _ := sessions.Get(bg, gone); ok {
		t.Error("a deleted pin is still stored")
	}
	for id, want := range map[string]string{"a": "p/a", "b": "p/b", "c": "p/c"} {
		if st, ok, _ := states.Get(bg, respKey(id)); !ok || st.TargetID != want {
			t.Errorf("stored state %s: %+v, %v", id, st, ok)
		}
	}
	// Closed: still a working memory store, and it says what it did not write.
	s.Sessions.Set(bg, gone, store.SessionPin{TargetID: "p/late"})
	if pin, ok := s.Sessions.Get(bg, gone); !ok || pin.TargetID != "p/late" || stats(t, s, store.StoreSessions).Dropped != 1 {
		t.Errorf("after Close: %+v, %v, stats %+v", pin, ok, stats(t, s, store.StoreSessions))
	}
}

func TestAdapterReadsStateThroughButNotSessions(t *testing.T) {
	ctx := context.Background()
	fault := &storetest.Fault{}
	states := storetest.FaultyResponseStates{ResponseStateBackend: storetest.NewResponseStateBackend(time.Hour), Fault: fault}
	sessions := storetest.NewSessionBackend(time.Hour)
	s := store.NewMemory(0, 0, 0, 0).WithBackends(store.Backends{Sessions: sessions, ResponseStates: states}, store.AdapterOptions{})
	t.Cleanup(func() { closeNow(s) })
	updated := time.Now().Add(-time.Minute)
	if err := states.ResponseStateBackend.Set(ctx, respKey("a"), store.ResponseState{TargetID: "p/a", Tokens: 5, UpdatedAt: updated}); err != nil {
		t.Fatal(err)
	}
	for i := range 2 {
		if st, ok := s.ResponseStates.Get(ctx, respKey("a")); !ok || st.TargetID != "p/a" || st.Tokens != 5 || !st.UpdatedAt.Equal(updated) {
			t.Errorf("read %d: %+v, %v", i, st, ok)
		}
	}
	if fault.Calls() != 1 {
		t.Errorf("the backend was asked %d times, want once: memory has it then", fault.Calls())
	}
	if _, ok := s.ResponseStates.Get(ctx, respKey("unknown")); ok || stats(t, s, store.StoreResponseStates).Errors[store.OpRead] != 0 {
		t.Error("an unknown ID is a plain miss, not an error")
	}

	key := store.SessionKey{SessionID: "s"}
	if err := sessions.Set(ctx, key, store.SessionPin{TargetID: "p/m", UpdatedAt: time.Now()}); err != nil {
		t.Fatal(err)
	}
	if _, ok := s.Sessions.Get(ctx, key); ok {
		t.Error("a session was read from the backend")
	}
}

// Nor does finding a better entry in the backend undo what was learned since.
func TestAdapterReconcileKeepsNewerEntry(t *testing.T) {
	ctx := context.Background()
	fault := &storetest.Fault{}
	backend := storetest.NewResponseStateBackend(time.Hour)
	s := store.NewMemory(0, 0, 0, 0).WithBackends(store.Backends{ResponseStates: storetest.FaultyResponseStates{ResponseStateBackend: backend, Fault: fault}}, store.AdapterOptions{})
	if err := backend.Set(ctx, respKey("a"), store.ResponseState{TargetID: "p/stored", UpdatedAt: time.Now()}); err != nil {
		t.Fatal(err)
	}
	fault.Set(nil, 50*time.Millisecond, false) // the writer is still busy when the next one comes
	s.ResponseStates.SetIfAbsent(ctx, respKey("a"), store.ResponseState{TargetID: "p/guess"})
	s.ResponseStates.Set(ctx, respKey("a"), store.ResponseState{TargetID: "p/new"})
	eventually(t, "the first write and its check", func() bool { return fault.Calls() >= 3 })
	if st, _ := s.ResponseStates.Get(ctx, respKey("a")); st.TargetID != "p/new" {
		t.Errorf("memory went back to %+v", st)
	}
	if err := s.Close(ctx); err != nil {
		t.Fatal(err)
	}
	if st, _, _ := backend.Get(ctx, respKey("a")); st.TargetID != "p/new" {
		t.Errorf("stored %+v", st)
	}
}

// An entry learned while a read was on its way is newer than what the read brings back.
func TestAdapterReadDoesNotReplaceNewerEntry(t *testing.T) {
	ctx := context.Background()
	mem := store.NewMemoryResponseStates(0, 0)
	b := &learnsDuringGet{ResponseStateBackend: storetest.NewResponseStateBackend(time.Hour)}
	b.during = func() { mem.Set(ctx, respKey("a"), store.ResponseState{TargetID: "p/new"}) }
	s := store.NewMemory(0, 0, 0, 0)
	s.ResponseStates = mem
	s = s.WithBackends(store.Backends{ResponseStates: b}, store.AdapterOptions{})
	t.Cleanup(func() { closeNow(s) })
	for range 2 {
		if st, ok := s.ResponseStates.Get(ctx, respKey("a")); !ok || st.TargetID != "p/new" {
			t.Fatalf("got %+v, %v, want the newer entry", st, ok)
		}
	}
}

type learnsDuringGet struct {
	store.ResponseStateBackend
	during func()
}

func (b *learnsDuringGet) Get(context.Context, store.ResponseStateKey) (store.ResponseState, bool, error) {
	b.during()
	return store.ResponseState{TargetID: "p/old", UpdatedAt: time.Now()}, true, nil
}

// A backend that fails or hangs costs a request at most the read timeout, and after a few
// failures nothing until the cooldown is over.
func TestAdapterBackendDown(t *testing.T) {
	for name, set := range map[string]func(*storetest.Fault){
		"failing": func(f *storetest.Fault) { f.Set(errors.New("down"), 0, false) },
		"hanging": func(f *storetest.Fault) { f.Set(nil, 0, true) },
	} {
		t.Run(name, func(t *testing.T) {
			ctx, fault := context.Background(), &storetest.Fault{}
			s := persisted(t, 10, time.Hour, fault, store.AdapterOptions{ReadTimeout: 10 * time.Millisecond, FailureLimit: 3, Cooldown: 300 * time.Millisecond})
			set(fault)
			start := time.Now()
			for i := range 50 {
				if _, ok := s.ResponseStates.Get(ctx, respKey(fmt.Sprint(i))); ok {
					t.Fatal("a failed read found something")
				}
			}
			if took := time.Since(start); took > 200*time.Millisecond {
				t.Errorf("50 misses took %s", took)
			}
			if n := fault.Calls(); n != 3 || stats(t, s, store.StoreResponseStates).Errors[store.OpRead] != 3 {
				t.Errorf("%d calls, stats %+v, want 3 and then none", n, stats(t, s, store.StoreResponseStates))
			}
			fault.Set(nil, 0, false)
			time.Sleep(350 * time.Millisecond)
			s.ResponseStates.Get(ctx, respKey("x"))
			s.ResponseStates.Get(ctx, respKey("x"))
			if n := fault.Calls(); n != 5 {
				t.Errorf("%d calls, want reads to resume after the cooldown", n)
			}
		})
	}
}

// Only failures in a row count toward the cooldown.
func TestAdapterOccasionalFailures(t *testing.T) {
	fault := &storetest.Fault{}
	s := persisted(t, 10, time.Hour, fault, store.AdapterOptions{FailureLimit: 2, Cooldown: time.Hour})
	for i := range 10 {
		var err error
		if i%2 == 0 {
			err = errors.New("down")
		}
		fault.Set(err, 0, false)
		s.ResponseStates.Get(context.Background(), respKey(fmt.Sprint(i)))
	}
	if n := fault.Calls(); n != 10 {
		t.Errorf("the backend was asked %d times, want every time", n)
	}
}

// A request that is cancelled while it waits says nothing about the backend.
func TestAdapterCancelledReadIsNotAFailure(t *testing.T) {
	fault := &storetest.Fault{}
	s := persisted(t, 10, time.Hour, fault, store.AdapterOptions{ReadTimeout: 5 * time.Second, FailureLimit: 1})
	fault.Set(nil, 0, true)
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Millisecond)
	defer cancel()
	start := time.Now()
	if _, ok := s.ResponseStates.Get(ctx, respKey("a")); ok || time.Since(start) > time.Second {
		t.Errorf("found %v after %s", ok, time.Since(start))
	}
	if n := stats(t, s, store.StoreResponseStates).Errors[store.OpRead]; n != 0 {
		t.Errorf("%d errors counted", n)
	}
	fault.Set(nil, 0, false)
	s.ResponseStates.Get(context.Background(), respKey("a"))
	if fault.Calls() != 2 {
		t.Error("the backend was put on cooldown")
	}
}

// A failed write is tried once more and then given up; sets never wait for the backend, and
// the oldest write is the one dropped when too many are waiting.
func TestAdapterWriteFailures(t *testing.T) {
	ctx, fault := context.Background(), &storetest.Fault{}
	s := persisted(t, 100, time.Hour, fault, store.AdapterOptions{FailureLimit: 100})
	fault.Set(errors.New("down"), 0, false)
	s.Sessions.Set(ctx, store.SessionKey{SessionID: "a"}, store.SessionPin{TargetID: "p/m"})
	eventually(t, "two attempts", func() bool { return stats(t, s, store.StoreSessions).Errors[store.OpWrite] == 2 })
	s.Sessions.Delete(ctx, store.SessionKey{SessionID: "a"})
	eventually(t, "two attempts to delete", func() bool { return stats(t, s, store.StoreSessions).Errors[store.OpDelete] == 2 })
	eventually(t, "both to be given up", func() bool { return stats(t, s, store.StoreSessions).Dropped == 2 })
	if n := fault.Calls(); n != 4 {
		t.Errorf("%d calls, want 4", n)
	}

	backend := storetest.NewSessionBackend(time.Hour)
	stuck := &storetest.Fault{}
	stuck.Set(nil, 0, true)
	s = store.NewMemory(0, 0, 0, 0).WithBackends(store.Backends{Sessions: storetest.FaultySessions{SessionBackend: backend, Fault: stuck}},
		store.AdapterOptions{QueueSize: 3, WriteTimeout: 100 * time.Millisecond, FailureLimit: 100})
	set := func(id string) {
		s.Sessions.Set(ctx, store.SessionKey{SessionID: id}, store.SessionPin{TargetID: "p/m"})
	}
	set("first")
	eventually(t, "the writer to take the first", func() bool { return stuck.Calls() == 1 })
	start := time.Now()
	for i := range 5 {
		set(fmt.Sprint(i))
	}
	if took := time.Since(start); took > 50*time.Millisecond {
		t.Errorf("sets waited %s for a stuck backend", took)
	}
	stuck.Set(nil, 0, false)
	if err := s.Close(ctx); err != nil {
		t.Fatal(err)
	}
	if n := stats(t, s, store.StoreSessions).Dropped; n != 2 {
		t.Errorf("%d dropped, want 2", n)
	}
	for id, want := range map[string]bool{"first": true, "0": false, "1": false, "2": true, "3": true, "4": true} {
		if _, ok, _ := backend.Get(ctx, store.SessionKey{SessionID: id}); ok != want {
			t.Errorf("write %s stored: %v, want %v", id, ok, want)
		}
		if _, ok := s.Sessions.Get(ctx, store.SessionKey{SessionID: id}); !ok {
			t.Errorf("%s is missing from memory", id)
		}
	}
}

// Close gives up on a stuck backend when its context ends.
func TestAdapterCloseIsBounded(t *testing.T) {
	fault := &storetest.Fault{}
	fault.Set(nil, 0, true)
	s := persisted(t, 10, time.Hour, fault, store.AdapterOptions{WriteTimeout: time.Hour})
	for _, id := range []string{"a", "b", "c"} {
		s.Sessions.Set(context.Background(), store.SessionKey{SessionID: id}, store.SessionPin{TargetID: "p/m"})
	}
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Millisecond)
	defer cancel()
	start := time.Now()
	if err := s.Close(ctx); !errors.Is(err, context.DeadlineExceeded) || time.Since(start) > time.Second {
		t.Errorf("Close: %v after %s", err, time.Since(start))
	}
	if st := stats(t, s, store.StoreSessions); st.Dropped != 3 || st.Errors[store.OpWrite] != 0 {
		t.Errorf("stats %+v, want three writes given up and no backend error", st)
	}
}

// Nor does it wait out a cooldown for every write that is left, even without a deadline.
func TestAdapterCloseWhileBackendIsDown(t *testing.T) {
	fault := &storetest.Fault{}
	fault.Set(errors.New("down"), 0, false)
	s := persisted(t, 100, time.Hour, fault, store.AdapterOptions{FailureLimit: 3, Cooldown: time.Hour})
	for i := range 20 {
		s.Sessions.Set(context.Background(), store.SessionKey{SessionID: fmt.Sprint(i)}, store.SessionPin{TargetID: "p/m"})
	}
	start := time.Now()
	if err := s.Close(context.Background()); err != nil || time.Since(start) > 5*time.Second {
		t.Errorf("Close: %v after %s", err, time.Since(start))
	}
	if st := stats(t, s, store.StoreSessions); st.Dropped != 20 || st.Errors[store.OpWrite] != 3 {
		t.Errorf("stats %+v, want all 20 given up after 3 failures", st)
	}
}

// A backend that misses the read timeout can still take writes.
func TestAdapterSlowReadsDoNotStopWrites(t *testing.T) {
	ctx := context.Background()
	b := slowReads{storetest.NewResponseStateBackend(time.Hour)}
	s := store.NewMemory(0, 0, 0, 0).WithBackends(store.Backends{ResponseStates: b}, store.AdapterOptions{ReadTimeout: time.Millisecond, FailureLimit: 2, Cooldown: time.Hour})
	for i := range 5 {
		s.ResponseStates.Get(ctx, respKey(fmt.Sprint("unknown", i)))
	}
	for i := range 20 {
		s.ResponseStates.Set(ctx, respKey(fmt.Sprint(i)), store.ResponseState{TargetID: "p/m"})
	}
	if err := s.Close(ctx); err != nil {
		t.Fatal(err)
	}
	if st := stats(t, s, store.StoreResponseStates); st.Dropped != 0 || st.Errors[store.OpRead] != 2 {
		t.Errorf("stats %+v, want two failed reads and no write lost", st)
	}
	if rows, err := b.LoadRecent(ctx, 100); len(rows) != 20 || err != nil {
		t.Errorf("%d rows stored, %v, want 20", len(rows), err)
	}
}

type slowReads struct{ store.ResponseStateBackend }

func (b slowReads) Get(ctx context.Context, _ store.ResponseStateKey) (store.ResponseState, bool, error) {
	<-ctx.Done()
	return store.ResponseState{}, false, ctx.Err()
}

// A write queued just before Close is written.
func TestAdapterCloseWritesWhatIsQueued(t *testing.T) {
	ctx, backend := context.Background(), storetest.NewSessionBackend(time.Hour)
	for i := range 200 {
		s := store.NewMemory(0, 0, 0, 0).WithBackends(store.Backends{Sessions: backend}, store.AdapterOptions{})
		key := store.SessionKey{SessionID: fmt.Sprint(i)}
		s.Sessions.Set(ctx, key, store.SessionPin{TargetID: "p/m"})
		if err := s.Close(ctx); err != nil {
			t.Fatal(err)
		}
		if _, ok, _ := backend.Get(ctx, key); !ok {
			t.Fatalf("write %d was lost", i)
		}
	}
}

// The backend ends up with what memory has when many turns update a pin at once. (That the
// writes are queued in memory's order is by construction: the window is too short to test.)
func TestAdapterUpdatesInOrder(t *testing.T) {
	ctx, backend := context.Background(), storetest.NewSessionBackend(time.Hour)
	s := store.NewMemory(0, 0, 0, 0).WithBackends(store.Backends{Sessions: backend}, store.AdapterOptions{QueueSize: 10000})
	key := store.SessionKey{SessionID: "s"}
	var wg sync.WaitGroup
	for range 8 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for range 200 {
				s.Sessions.Update(ctx, key, func(cur store.SessionPin, _ bool) store.SessionPin {
					return store.SessionPin{TargetID: "p/m", ClassIndex: cur.ClassIndex + 1}
				})
			}
		}()
	}
	wg.Wait()
	if err := s.Close(ctx); err != nil {
		t.Fatal(err)
	}
	mem, _ := s.Sessions.Get(ctx, key)
	if got, ok, _ := backend.Get(ctx, key); !ok || got.ClassIndex != 1600 || mem.ClassIndex != 1600 || !got.UpdatedAt.Equal(mem.UpdatedAt) {
		t.Errorf("stored %+v, in memory %+v, want 1600 updates in both", got, mem)
	}
}

func TestControlLinkCountsFailures(t *testing.T) {
	ctx := context.Background()
	b := &storetest.FaultyControl{ControlBackend: storetest.NewControlBackend()}
	st := store.NewMemory(0, 0, 0, 0).WithBackends(store.Backends{Control: b}, store.AdapterOptions{WriteTimeout: 20 * time.Millisecond, LoadTimeout: 200 * time.Millisecond})
	check := func(when string, read, write, del, dropped uint64) {
		t.Helper()
		stats := st.BackendStats()
		if len(stats) != 1 || stats[0].Store != store.StoreControl {
			t.Fatalf("stats = %+v", stats)
		}
		if s := stats[0]; s.Errors[store.OpRead] != read || s.Errors[store.OpWrite] != write || s.Errors[store.OpDelete] != del || s.Dropped != dropped || len(s.Errors) != 3 {
			t.Errorf("%s: %+v, want %d read, %d write and %d delete errors, %d dropped", when, s, read, write, del, dropped)
		}
	}
	commit := store.ControlCommit{ID: "a", History: store.VersionRecord{Version: 2}}
	if err := st.Control.Commit(ctx, commit); err != nil {
		t.Fatal(err)
	}
	if err := st.Control.Commit(ctx, commit); !errors.Is(err, store.ErrCommitConflict) {
		t.Fatalf("err = %v, want a conflict", err)
	}
	check("a conflict is not a failure", 0, 0, 0, 0)
	for _, f := range []*storetest.Fault{&b.OnCommit, &b.OnRead, &b.OnLoad} {
		f.Set(nil, 0, true) // the link's timeout ends it
	}
	start := time.Now()
	if _, err := st.Control.Load(ctx); err == nil {
		t.Error("Load succeeded")
	}
	if d := time.Since(start); d < 200*time.Millisecond {
		t.Errorf("Load was given %s", d)
	}
	if _, _, err := st.Control.ReadVersion(ctx); err == nil {
		t.Error("ReadVersion succeeded")
	}
	if err := st.Control.Commit(ctx, commit); err == nil {
		t.Error("Commit succeeded")
	}
	check("after a failure of each", 2, 1, 0, 0)
	b.OnAppend.Set(errors.New("down"), 0, false)
	b.OnPrune.Set(errors.New("down"), 0, false)
	st.Control.AppendAudit(store.AuditEntry{})
	st.Control.Prune(store.ControlPrune{})
	if err := st.Close(ctx); err != nil {
		t.Fatal(err)
	}
	check("after a note and a prune were tried twice each", 2, 3, 2, 2)
}
