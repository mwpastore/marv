package store

import (
	"fmt"
	"strings"
	"testing"
	"time"
)

func sigKey(provider, vk, id string) ThoughtSignatureKey {
	return ThoughtSignatureKey{ProviderID: provider, VirtualKeyID: vk, ToolCallID: id}
}

func TestMemoryThoughtSignatures(t *testing.T) {
	d := NewMemoryThoughtSignatures(0, -1)
	if d.maxEntries != DefaultThoughtSignatureMaxEntries || d.ttl != DefaultThoughtSignatureTTL {
		t.Fatalf("defaults: max=%d ttl=%s", d.maxEntries, d.ttl)
	}

	clk := &fakeClock{t: time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)}
	s := NewMemoryThoughtSignatures(3, time.Hour)
	s.now = clk.now

	s.Set(sigKey("google", "vk", "call_a"), ThoughtSignatureValue{Signature: "SIG-A", Fingerprint: "fp-a"})
	got, ok := s.Get(sigKey("google", "vk", "call_a"))
	if !ok || got.Signature != "SIG-A" || got.Fingerprint != "fp-a" {
		t.Fatalf("Get after Set: %+v, %v", got, ok)
	}
	// The key is the whole triple: another provider or virtual key never sees the
	// entry, so one tenant's signature is never attached to another's request.
	for _, k := range []ThoughtSignatureKey{
		sigKey("other-provider", "vk", "call_a"),
		sigKey("google", "other-vk", "call_a"),
		sigKey("google", "vk", "call_b"),
	} {
		if _, ok := s.Get(k); ok {
			t.Errorf("%+v sees an entry stored under %+v", k, sigKey("google", "vk", "call_a"))
		}
	}

	// Least recently used goes first; a Get counts as use.
	clk.advance(time.Minute)
	s.Set(sigKey("google", "vk", "call_b"), ThoughtSignatureValue{Signature: "SIG-B"})
	s.Set(sigKey("google", "vk", "call_c"), ThoughtSignatureValue{Signature: "SIG-C"})
	s.Get(sigKey("google", "vk", "call_a"))
	s.Set(sigKey("google", "vk", "call_d"), ThoughtSignatureValue{Signature: "SIG-D"})
	if _, ok := s.Get(sigKey("google", "vk", "call_b")); ok || s.Len() != 3 {
		t.Fatalf("expected call_b evicted and 3 entries, Len=%d present=%v", s.Len(), ok)
	}
	if _, ok := s.Get(sigKey("google", "vk", "call_a")); !ok {
		t.Fatalf("call_a was evicted although it was used most recently")
	}

	// Set on an existing key replaces it and restarts its TTL.
	clk.advance(50 * time.Minute)
	s.Set(sigKey("google", "vk", "call_c"), ThoughtSignatureValue{Signature: "SIG-C2"})
	clk.advance(15 * time.Minute) // call_a is 66m old, call_c 15m old
	if _, ok := s.Get(sigKey("google", "vk", "call_a")); ok {
		t.Fatalf("call_a outlived its TTL")
	}
	if got, ok := s.Get(sigKey("google", "vk", "call_c")); !ok || got.Signature != "SIG-C2" {
		t.Fatalf("call_c after replace: %+v, %v", got, ok)
	}
	if s.Len() != 2 {
		t.Fatalf("an expired entry is removed when it is read: Len=%d", s.Len())
	}
}

func TestMemoryThoughtSignaturesConcurrent(t *testing.T) {
	s := NewMemoryThoughtSignatures(50, time.Hour)
	done := make(chan struct{})
	for g := 0; g < 8; g++ {
		go func(g int) {
			defer func() { done <- struct{}{} }()
			for i := 0; i < 500; i++ {
				k := sigKey("google", "vk", fmt.Sprintf("%d-%d", g, i%70))
				s.Set(k, ThoughtSignatureValue{Signature: "SIG"})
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

// Encrypted reasoning has no size limit of its own, so the store bounds the total.
func TestMemoryEncryptedReasoningBoundsBytes(t *testing.T) {
	if d := NewMemoryEncryptedReasoning(0); d.maxBytes != DefaultEncryptedReasoningMaxBytes || d.maxEntries != DefaultThoughtSignatureMaxEntries {
		t.Fatalf("defaults: bytes=%d entries=%d", d.maxBytes, d.maxEntries)
	}
	s := NewMemoryEncryptedReasoning(100)
	clk := &fakeClock{t: time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)}
	s.now = clk.now
	key := func(id string) ThoughtSignatureKey { return ThoughtSignatureKey{ToolCallID: id} }
	set := func(id string, n int) { s.Set(key(id), ThoughtSignatureValue{Signature: strings.Repeat("x", n)}) }
	check := func(when string, bytes int, ids ...string) {
		t.Helper()
		if s.bytes != bytes || s.Len() != len(ids) {
			t.Fatalf("%s: %d bytes in %d entries, want %d in %d", when, s.bytes, s.Len(), bytes, len(ids))
		}
		for _, id := range ids {
			if _, ok := s.items[key(id)]; !ok {
				t.Fatalf("%s: %s is gone", when, id)
			}
		}
	}
	set("a", 40)
	set("b", 60)
	check("at the bound", 100, "a", "b")
	s.Get(key("a"))
	set("c", 10)
	check("least recently used goes", 50, "a", "c")
	set("a", 20)
	check("replacing counts the new size only", 30, "a", "c")
	set("d", 101)
	check("larger than the bound is not kept", 30, "a", "c")
	s.Delete(key("missing"))
	set("f", 70)
	check("at the bound again", 100, "a", "c", "f")
	s.Delete(key("f"))
	check("deleted", 30, "a", "c")
	clk.advance(time.Minute)
	set("e", 5)
	clk.advance(DefaultThoughtSignatureTTL + time.Second)
	if _, ok := s.Get(key("e")); ok {
		t.Fatal("e outlived its TTL")
	}
	check("expired entries give their bytes back when read", 30, "a", "c")
}
