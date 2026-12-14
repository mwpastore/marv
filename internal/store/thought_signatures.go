package store

import (
	"container/list"
	"sync"
	"time"
)

// ThoughtSignatureKey names one Gemini tool-call thought signature. It is scoped
// by provider AND virtual key, so a signature Gemini issued for one provider's
// tool call is never attached to another provider's request, and one virtual
// key's signature is never attached to another's.
type ThoughtSignatureKey struct {
	ProviderID   string
	VirtualKeyID string
	ToolCallID   string
}

// ThoughtSignatureStore maps a tool-call ID to the thought signature the
// Gemini-engine upstream issued for it, so a later turn of the same conversation
// can echo the real signature back instead of the
// skip_thought_signature_validator placeholder.
//
// Implementations bound their size and expire an entry once its TTL has run
// from the Set: Get never returns an expired entry, and an entry that is gone
// is not an error for the caller — the request falls back to the placeholder.
type ThoughtSignatureStore interface {
	Get(key ThoughtSignatureKey) (string, bool)
	Set(key ThoughtSignatureKey, signature string)
	Len() int
}

// Defaults for NewMemoryThoughtSignatures. A signature is a few hundred bytes
// and only needs to live as long as the conversation that produced it, so a day
// is ample; the size bound is what limits memory.
const (
	DefaultThoughtSignatureTTL        = 24 * time.Hour
	DefaultThoughtSignatureMaxEntries = 20000
)

type thoughtSignatureEntry struct {
	key ThoughtSignatureKey
	sig string
	at  time.Time
}

// MemoryThoughtSignatures is a bounded, thread-safe LRU + TTL in-memory
// ThoughtSignatureStore.
type MemoryThoughtSignatures struct {
	mu         sync.Mutex
	maxEntries int
	ttl        time.Duration
	now        func() time.Time
	ll         *list.List
	items      map[ThoughtSignatureKey]*list.Element
}

// NewMemoryThoughtSignatures holds at most maxEntries entries, evicting the
// least recently used, and expires an entry ttl after it was Set (defaults
// apply when <= 0).
func NewMemoryThoughtSignatures(maxEntries int, ttl time.Duration) *MemoryThoughtSignatures {
	if maxEntries <= 0 {
		maxEntries = DefaultThoughtSignatureMaxEntries
	}
	if ttl <= 0 {
		ttl = DefaultThoughtSignatureTTL
	}
	return &MemoryThoughtSignatures{
		maxEntries: maxEntries,
		ttl:        ttl,
		now:        time.Now,
		ll:         list.New(),
		items:      make(map[ThoughtSignatureKey]*list.Element),
	}
}

func (s *MemoryThoughtSignatures) Get(key ThoughtSignatureKey) (string, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()

	elem, ok := s.items[key]
	if !ok {
		return "", false
	}
	ent := elem.Value.(*thoughtSignatureEntry)
	if s.now().Sub(ent.at) > s.ttl {
		s.ll.Remove(elem)
		delete(s.items, key)
		return "", false
	}
	s.ll.MoveToFront(elem)
	return ent.sig, true
}

func (s *MemoryThoughtSignatures) Set(key ThoughtSignatureKey, signature string) {
	s.mu.Lock()
	defer s.mu.Unlock()

	if elem, ok := s.items[key]; ok {
		ent := elem.Value.(*thoughtSignatureEntry)
		ent.sig = signature
		ent.at = s.now()
		s.ll.MoveToFront(elem)
		return
	}
	s.items[key] = s.ll.PushFront(&thoughtSignatureEntry{key: key, sig: signature, at: s.now()})
	for s.ll.Len() > s.maxEntries {
		oldest := s.ll.Back()
		if oldest == nil {
			break
		}
		s.ll.Remove(oldest)
		delete(s.items, oldest.Value.(*thoughtSignatureEntry).key)
	}
}

// Len counts stored entries, including expired ones not yet evicted by a Get.
func (s *MemoryThoughtSignatures) Len() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.ll.Len()
}
