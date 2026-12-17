package store

import (
	"container/list"
	"sync"
	"time"
)

// The types in this file back two stores: Store.ThoughtSignatures, which they are written
// for and describe, and Store.EncryptedReasoning, where Signature holds the encrypted
// reasoning behind a tool call made through the Responses API (a JSON array of blobs of a
// few KB each) and a miss means the request goes without it.

// ThoughtSignatureKey names one Gemini tool-call thought signature. It is scoped
// by provider AND virtual key, so a signature Gemini issued for one provider's
// tool call is never attached to another provider's request, and one virtual
// key's signature is never attached to another's.
type ThoughtSignatureKey struct {
	ProviderID   string
	VirtualKeyID string
	ToolCallID   string
}

// ThoughtSignatureValue is what one store entry holds: the thought signature
// Gemini issued for a tool call, plus a fingerprint of that call's function
// name and arguments. Within the TTL a client could reuse a tool-call ID for a
// different call; a lookup whose fingerprint differs is then a miss, so a
// stale signature is never attached to a call Gemini did not issue it for.
type ThoughtSignatureValue struct {
	Signature   string
	Fingerprint string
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
	Get(key ThoughtSignatureKey) (ThoughtSignatureValue, bool)
	Set(key ThoughtSignatureKey, val ThoughtSignatureValue)
	Delete(key ThoughtSignatureKey)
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
	val ThoughtSignatureValue
	at  time.Time
}

// MemoryThoughtSignatures is a bounded, thread-safe LRU + TTL in-memory
// ThoughtSignatureStore.
type MemoryThoughtSignatures struct {
	mu         sync.Mutex
	maxEntries int
	maxBytes   int // bound on the signatures' total size; 0 means none
	bytes      int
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

// DefaultEncryptedReasoningMaxBytes is the default for NewMemoryEncryptedReasoning. Encrypted reasoning grows with how long the model
// thought: usually a few KB, but with no upper limit, so its total size is bounded too.
const DefaultEncryptedReasoningMaxBytes = 64 << 20

// NewMemoryEncryptedReasoning returns the store for Store.EncryptedReasoning: thought
// signature bounds, plus maxBytes in total (the default applies when <= 0).
func NewMemoryEncryptedReasoning(maxBytes int) *MemoryThoughtSignatures {
	if maxBytes <= 0 {
		maxBytes = DefaultEncryptedReasoningMaxBytes
	}
	s := NewMemoryThoughtSignatures(0, 0)
	s.maxBytes = maxBytes
	return s
}

func (s *MemoryThoughtSignatures) Get(key ThoughtSignatureKey) (ThoughtSignatureValue, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()

	elem, ok := s.items[key]
	if !ok {
		return ThoughtSignatureValue{}, false
	}
	ent := elem.Value.(*thoughtSignatureEntry)
	if s.now().Sub(ent.at) > s.ttl {
		s.remove(elem)
		return ThoughtSignatureValue{}, false
	}
	s.ll.MoveToFront(elem)
	return ent.val, true
}

func (s *MemoryThoughtSignatures) Set(key ThoughtSignatureKey, val ThoughtSignatureValue) {
	s.mu.Lock()
	defer s.mu.Unlock()

	if s.maxBytes > 0 && len(val.Signature) > s.maxBytes {
		return // it would only push everything else out
	}
	s.bytes += len(val.Signature)
	if elem, ok := s.items[key]; ok {
		ent := elem.Value.(*thoughtSignatureEntry)
		s.bytes -= len(ent.val.Signature)
		ent.val = val
		ent.at = s.now()
		s.ll.MoveToFront(elem)
	} else {
		s.items[key] = s.ll.PushFront(&thoughtSignatureEntry{key: key, val: val, at: s.now()})
	}
	for s.ll.Len() > s.maxEntries || (s.maxBytes > 0 && s.bytes > s.maxBytes) {
		s.remove(s.ll.Back())
	}
}

func (s *MemoryThoughtSignatures) Delete(key ThoughtSignatureKey) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if elem, ok := s.items[key]; ok {
		s.remove(elem)
	}
}

func (s *MemoryThoughtSignatures) remove(elem *list.Element) {
	ent := elem.Value.(*thoughtSignatureEntry)
	s.ll.Remove(elem)
	delete(s.items, ent.key)
	s.bytes -= len(ent.val.Signature)
}

// Len counts stored entries, including expired ones not yet evicted by a Get.
func (s *MemoryThoughtSignatures) Len() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.ll.Len()
}
