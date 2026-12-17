package store

import (
	"container/list"
	"context"
	"sync"
	"time"
)

// Kinds of upstream-held state a ResponseStateKey can name.
const (
	ResponseStateResponse     = "response"
	ResponseStateConversation = "conversation"
	ResponseStateItem         = "item"
)

// ResponseStateKey names a piece of OpenAI Responses API state: a stored response, an output
// item of one, or a conversation. It is scoped by virtual key, so one key's requests are never routed by
// what another key's requests created.
type ResponseStateKey struct {
	VirtualKeyID string
	Kind         string // one of the ResponseState* kinds
	ID           string
}

// ResponseState records where a piece of Responses API state lives: the upstream holds it
// under the account of the key that created it, so a later request that refers to it has
// to go to the same target with the same key.
type ResponseState struct {
	// TargetID is the canonical `<provider>/<model>` that served the request.
	TargetID   string `json:"target_id"`
	ProviderID string `json:"provider_id"`
	// KeyFingerprint identifies the provider key that was used (never the key itself);
	// empty for a keyless provider.
	KeyFingerprint string `json:"key_fingerprint,omitempty"`
	// Tokens is the size the upstream last reported for the state (input plus output
	// of the response that created or last extended it), 0 when it reported none.
	Tokens    int       `json:"tokens,omitempty"`
	UpdatedAt time.Time `json:"updated_at"`
}

// ResponseStateStore maps Responses API state to the upstream that holds it.
//
// Implementations bound their size and expire an entry once UpdatedAt is older than
// their TTL: Get never returns an expired entry, and Set stamps a zero UpdatedAt with
// the current time. An entry that is gone is not an error for the caller: the upstream
// still holds the state, marv just no longer knows where.
//
// As for SessionStore, no call fails and ctx only bounds how long the caller may wait.
type ResponseStateStore interface {
	Get(ctx context.Context, key ResponseStateKey) (ResponseState, bool)
	Set(ctx context.Context, key ResponseStateKey, st ResponseState)
	// SetIfAbsent stores st unless the key has an unexpired entry, which counts as used.
	// It reports whether it stored it.
	SetIfAbsent(ctx context.Context, key ResponseStateKey, st ResponseState) bool
	// Approx is about how many unexpired entries there are, as far as this process knows.
	// It never does I/O.
	Approx() int
	// Evictions counts the entries dropped, since the store was created, to stay within
	// its size bound while they were still live. Expiry is not an eviction.
	Evictions() uint64
}

// Defaults for NewMemoryResponseStates, and for the responses_state config section.
// OpenAI keeps a stored response for 30 days, so an entry is kept as long; the size bound
// is what limits memory (an entry is a few hundred bytes).
const (
	DefaultResponseStateTTL        = 30 * 24 * time.Hour
	DefaultResponseStateMaxEntries = 50000
)

type responseStateEntry struct {
	key ResponseStateKey
	st  ResponseState
	// The entry's places in MemoryResponseStates.byUse and byAge.
	use, age *list.Element
}

// MemoryResponseStates is a bounded, thread-safe LRU + TTL in-memory ResponseStateStore.
type MemoryResponseStates struct {
	mu         sync.Mutex
	maxEntries int
	ttl        time.Duration
	now        func() time.Time
	byUse      *list.List // most recently used first: the back is evicted at the bound
	byAge      *list.List // most recently set first: the back expires first
	items      map[ResponseStateKey]*responseStateEntry
	evictions  uint64
}

// NewMemoryResponseStates holds at most maxEntries entries, evicting the least recently
// used, and expires an entry ttl after its UpdatedAt (defaults apply when <= 0).
func NewMemoryResponseStates(maxEntries int, ttl time.Duration) *MemoryResponseStates {
	if maxEntries <= 0 {
		maxEntries = DefaultResponseStateMaxEntries
	}
	if ttl <= 0 {
		ttl = DefaultResponseStateTTL
	}
	return &MemoryResponseStates{
		maxEntries: maxEntries,
		ttl:        ttl,
		now:        time.Now,
		byUse:      list.New(),
		byAge:      list.New(),
		items:      make(map[ResponseStateKey]*responseStateEntry),
	}
}

func (s *MemoryResponseStates) Get(_ context.Context, key ResponseStateKey) (ResponseState, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.get(key)
}

func (s *MemoryResponseStates) get(key ResponseStateKey) (ResponseState, bool) {
	ent, ok := s.items[key]
	if !ok {
		return ResponseState{}, false
	}
	if s.expired(ent) {
		s.remove(ent)
		return ResponseState{}, false
	}
	s.byUse.MoveToFront(ent.use)
	return ent.st, true
}

func (s *MemoryResponseStates) Set(_ context.Context, key ResponseStateKey, st ResponseState) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.set(key, st)
}

func (s *MemoryResponseStates) SetIfAbsent(_ context.Context, key ResponseStateKey, st ResponseState) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	if _, ok := s.get(key); ok {
		return false
	}
	s.set(key, st)
	return true
}

func (s *MemoryResponseStates) set(key ResponseStateKey, st ResponseState) {
	if st.UpdatedAt.IsZero() {
		st.UpdatedAt = s.now()
	}
	if ent, ok := s.items[key]; ok {
		ent.st = st
		s.byUse.MoveToFront(ent.use)
		s.byAge.MoveToFront(ent.age)
		return
	}
	ent := &responseStateEntry{key: key, st: st}
	ent.use, ent.age = s.byUse.PushFront(ent), s.byAge.PushFront(ent)
	s.items[key] = ent
	// Expired entries make room first, so only a live entry counts as evicted.
	s.sweep()
	for len(s.items) > s.maxEntries {
		s.remove(s.byUse.Back().Value.(*responseStateEntry))
		s.evictions++
	}
}

func (s *MemoryResponseStates) Approx() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.sweep()
	return len(s.items)
}

func (s *MemoryResponseStates) Evictions() uint64 {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.evictions
}

func (s *MemoryResponseStates) expired(ent *responseStateEntry) bool {
	return s.now().Sub(ent.st.UpdatedAt) > s.ttl
}

// sweep removes expired entries from the old end. An entry Set with an UpdatedAt out of
// order may be missed until newer ones expire; Get still never returns it.
func (s *MemoryResponseStates) sweep() {
	for e := s.byAge.Back(); e != nil; e = s.byAge.Back() {
		ent := e.Value.(*responseStateEntry)
		if !s.expired(ent) {
			return
		}
		s.remove(ent)
	}
}

func (s *MemoryResponseStates) remove(ent *responseStateEntry) {
	s.byUse.Remove(ent.use)
	s.byAge.Remove(ent.age)
	delete(s.items, ent.key)
}
