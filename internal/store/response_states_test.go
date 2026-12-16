package store

import (
	"fmt"
	"testing"
	"time"
)

func respKey(id string) ResponseStateKey {
	return ResponseStateKey{VirtualKeyID: "vk", Kind: ResponseStateResponse, ID: id}
}

func TestMemoryResponseStates(t *testing.T) {
	d := NewMemoryResponseStates(0, -1)
	if d.maxEntries != DefaultResponseStateMaxEntries || d.ttl != DefaultResponseStateTTL {
		t.Fatalf("defaults: max=%d ttl=%s", d.maxEntries, d.ttl)
	}

	clk := &fakeClock{t: time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)}
	s := NewMemoryResponseStates(3, time.Hour)
	s.now = clk.now

	s.Set(respKey("a"), ResponseState{TargetID: "p/m", ProviderID: "p", KeyFingerprint: "f1", Tokens: 10})
	got, ok := s.Get(respKey("a"))
	if !ok || got.TargetID != "p/m" || got.KeyFingerprint != "f1" || got.Tokens != 10 || !got.UpdatedAt.Equal(clk.now()) {
		t.Fatalf("Get after Set: %+v, %v", got, ok)
	}
	// The key is the whole triple: another virtual key or kind does not see the entry.
	for _, k := range []ResponseStateKey{
		{VirtualKeyID: "other", Kind: ResponseStateResponse, ID: "a"},
		{VirtualKeyID: "vk", Kind: ResponseStateConversation, ID: "a"},
	} {
		if _, ok := s.Get(k); ok {
			t.Errorf("%+v sees an entry stored under %+v", k, respKey("a"))
		}
	}

	// Least recently used goes first; a Get counts as use.
	clk.advance(time.Minute)
	s.Set(respKey("b"), ResponseState{TargetID: "p/m"})
	s.Set(respKey("c"), ResponseState{TargetID: "p/m"})
	s.Get(respKey("a"))
	s.Set(respKey("d"), ResponseState{TargetID: "p/m"})
	if _, ok := s.Get(respKey("b")); ok || s.Len() != 3 {
		t.Fatalf("expected b evicted and 3 entries, Len=%d b present=%v", s.Len(), ok)
	}
	if _, ok := s.Get(respKey("a")); !ok {
		t.Fatalf("a was evicted although it was used most recently")
	}

	// Set on an existing key replaces it and restarts its TTL.
	clk.advance(50 * time.Minute)
	s.Set(respKey("c"), ResponseState{TargetID: "q/m"})
	clk.advance(15 * time.Minute) // a is 66m old, c is 15m old
	if _, ok := s.Get(respKey("a")); ok {
		t.Fatalf("a outlived its TTL")
	}
	if got, ok := s.Get(respKey("c")); !ok || got.TargetID != "q/m" {
		t.Fatalf("c after replace: %+v, %v", got, ok)
	}
	if s.Len() != 1 { // d is 65m old and was never read
		t.Fatalf("expired entries are not counted: Len=%d", s.Len())
	}
}

func TestMemoryResponseStatesConcurrent(t *testing.T) {
	s := NewMemoryResponseStates(50, time.Hour)
	done := make(chan struct{})
	for g := 0; g < 8; g++ {
		go func(g int) {
			defer func() { done <- struct{}{} }()
			for i := 0; i < 500; i++ {
				k := respKey(fmt.Sprintf("%d-%d", g, i%70))
				s.Set(k, ResponseState{TargetID: "p/m"})
				s.Get(k)
				s.Len()
			}
		}(g)
	}
	for g := 0; g < 8; g++ {
		<-done
	}
	if s.Len() > 50 {
		t.Fatalf("Len %d exceeds the bound", s.Len())
	}
}

// Expired entries are not counted and make room for new ones, wherever they are in
// recency order; only a live entry pushed out by the bound counts as evicted.
func TestMemoryResponseStatesSweepAndEvictions(t *testing.T) {
	clk := &fakeClock{t: time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)}
	s := NewMemoryResponseStates(3, time.Hour)
	s.now = clk.now
	set := func(id string) { s.Set(respKey(id), ResponseState{TargetID: "p/m"}) }
	check := func(when string, n int, evicted uint64) {
		t.Helper()
		if s.Len() != n || s.Evictions() != evicted || len(s.items) != n || s.byUse.Len() != n || s.byAge.Len() != n {
			t.Fatalf("%s: Len=%d evictions=%d (items %d, lists %d/%d), want %d and %d", when, s.Len(), s.Evictions(), len(s.items), s.byUse.Len(), s.byAge.Len(), n, evicted)
		}
	}

	set("old")
	clk.advance(40 * time.Minute)
	set("b")
	set("c")
	s.Get(respKey("old")) // most recently used, but still the first to expire
	check("full", 3, 0)

	clk.advance(30 * time.Minute) // old is 70m, b and c are 30m
	set("d")
	if _, ok := s.Get(respKey("b")); !ok {
		t.Fatalf("b was evicted although an expired entry could make room")
	}
	check("expired entry replaced", 3, 0)

	set("e") // all live: c is the least recently used
	if _, ok := s.Get(respKey("c")); ok {
		t.Fatalf("c was kept past the bound")
	}
	check("live entry evicted", 3, 1)

	set("e") // replacing an entry neither grows the map nor evicts
	check("replaced", 3, 1)

	set("d") // the least recently used until now: replacing counts as use, so b is next
	set("f")
	if _, ok := s.Get(respKey("b")); ok {
		t.Fatalf("b outlived a more recently written entry")
	}
	check("evicted after a replace", 3, 2)

	clk.advance(45 * time.Minute)
	set("e") // d and f are 45m
	clk.advance(30 * time.Minute)
	check("two expired, nothing read since", 1, 2)
	clk.advance(time.Hour)
	check("all expired", 0, 2)
}
