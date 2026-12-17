// Package storetest has the conformance tests every store and backend implementation must
// pass, a reference backend in memory, and a wrapper that makes a backend misbehave. It is
// for tests only.
package storetest

import (
	"context"
	"sort"
	"sync"
	"time"

	"github.com/mwpastore/marv/internal/store"
)

// table is a backend in memory: rows that expire ttl after they were updated, and no bound
// but Prune's.
type table[K comparable, V any] struct {
	mu      sync.Mutex
	ttl     time.Duration
	updated func(V) time.Time
	rows    map[K]V
}

func newTable[K comparable, V any](ttl time.Duration, updated func(V) time.Time) *table[K, V] {
	return &table[K, V]{ttl: ttl, updated: updated, rows: map[K]V{}}
}

func (t *table[K, V]) expired(v V, now time.Time) bool { return now.Sub(t.updated(v)) > t.ttl }

func (t *table[K, V]) Get(ctx context.Context, key K) (v V, ok bool, err error) {
	if err := ctx.Err(); err != nil {
		return v, false, err
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	if row, found := t.rows[key]; found && !t.expired(row, time.Now()) {
		return row, true, nil
	}
	return v, false, nil
}

func (t *table[K, V]) Set(ctx context.Context, key K, v V) error {
	return t.write(ctx, func() { t.rows[key] = v })
}

func (t *table[K, V]) SetIfAbsent(ctx context.Context, key K, v V) error {
	return t.write(ctx, func() {
		if row, found := t.rows[key]; !found || t.expired(row, time.Now()) {
			t.rows[key] = v
		}
	})
}

func (t *table[K, V]) Delete(ctx context.Context, key K) error {
	return t.write(ctx, func() { delete(t.rows, key) })
}

func (t *table[K, V]) write(ctx context.Context, do func()) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	do()
	return nil
}

// newest returns the keys, most recently updated first. t.mu is held.
func (t *table[K, V]) newest() []K {
	keys := make([]K, 0, len(t.rows))
	for k := range t.rows {
		keys = append(keys, k)
	}
	sort.Slice(keys, func(i, j int) bool { return t.updated(t.rows[keys[i]]).After(t.updated(t.rows[keys[j]])) })
	return keys
}

func (t *table[K, V]) recent(ctx context.Context, n int, add func(K, V)) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	now := time.Now()
	for _, k := range t.newest() {
		if n <= 0 || t.expired(t.rows[k], now) {
			break
		}
		add(k, t.rows[k])
		n--
	}
	return nil
}

func (t *table[K, V]) Prune(ctx context.Context, now time.Time, maxRows int) (store.PruneResult, error) {
	var res store.PruneResult
	err := t.write(ctx, func() {
		for k, v := range t.rows {
			if t.expired(v, now) {
				delete(t.rows, k)
				res.Expired++
			}
		}
		if maxRows <= 0 || len(t.rows) <= maxRows {
			return
		}
		for _, k := range t.newest()[maxRows:] {
			delete(t.rows, k)
			res.OverCap++
		}
	})
	return res, err
}

type memorySessions struct {
	*table[store.SessionKey, store.SessionPin]
}

// NewSessionBackend returns a store.SessionBackend in memory.
func NewSessionBackend(ttl time.Duration) store.SessionBackend {
	return memorySessions{newTable[store.SessionKey](ttl, func(p store.SessionPin) time.Time { return p.UpdatedAt })}
}

func (b memorySessions) LoadRecent(ctx context.Context, n int) (out []store.SessionEntry, err error) {
	err = b.recent(ctx, n, func(k store.SessionKey, p store.SessionPin) { out = append(out, store.SessionEntry{Key: k, Pin: p}) })
	return out, err
}

type memoryResponseStates struct {
	*table[store.ResponseStateKey, store.ResponseState]
}

// NewResponseStateBackend returns a store.ResponseStateBackend in memory.
func NewResponseStateBackend(ttl time.Duration) store.ResponseStateBackend {
	return memoryResponseStates{newTable[store.ResponseStateKey](ttl, func(s store.ResponseState) time.Time { return s.UpdatedAt })}
}

func (b memoryResponseStates) LoadRecent(ctx context.Context, n int) (out []store.ResponseStateEntry, err error) {
	err = b.recent(ctx, n, func(k store.ResponseStateKey, s store.ResponseState) {
		out = append(out, store.ResponseStateEntry{Key: k, State: s})
	})
	return out, err
}

// Fault makes the backends that share it slow, failing or stuck. The zero value does
// nothing.
type Fault struct {
	mu    sync.Mutex
	err   error
	delay time.Duration
	hang  bool
	calls int
}

// Set replaces the fault: every call waits delay, or until its context is done if hang is
// set, and then fails with err if that is not nil.
func (f *Fault) Set(err error, delay time.Duration, hang bool) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.err, f.delay, f.hang = err, delay, hang
}

// Calls returns how many calls were made, whatever became of them.
func (f *Fault) Calls() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.calls
}

func (f *Fault) apply(ctx context.Context) error {
	f.mu.Lock()
	f.calls++
	err, delay, hang := f.err, f.delay, f.hang
	f.mu.Unlock()
	if hang {
		<-ctx.Done()
		return ctx.Err()
	}
	if delay > 0 {
		select {
		case <-time.After(delay):
		case <-ctx.Done():
			return ctx.Err()
		}
	}
	return err
}

// FaultySessions wraps a backend so that its request-path calls go through Fault first.
type FaultySessions struct {
	store.SessionBackend
	*Fault
}

func (b FaultySessions) Get(ctx context.Context, key store.SessionKey) (store.SessionPin, bool, error) {
	if err := b.apply(ctx); err != nil {
		return store.SessionPin{}, false, err
	}
	return b.SessionBackend.Get(ctx, key)
}

func (b FaultySessions) Set(ctx context.Context, key store.SessionKey, pin store.SessionPin) error {
	if err := b.apply(ctx); err != nil {
		return err
	}
	return b.SessionBackend.Set(ctx, key, pin)
}

func (b FaultySessions) Delete(ctx context.Context, key store.SessionKey) error {
	if err := b.apply(ctx); err != nil {
		return err
	}
	return b.SessionBackend.Delete(ctx, key)
}

// FaultyResponseStates wraps a backend so that its request-path calls go through Fault
// first.
type FaultyResponseStates struct {
	store.ResponseStateBackend
	*Fault
}

func (b FaultyResponseStates) Get(ctx context.Context, key store.ResponseStateKey) (store.ResponseState, bool, error) {
	if err := b.apply(ctx); err != nil {
		return store.ResponseState{}, false, err
	}
	return b.ResponseStateBackend.Get(ctx, key)
}

func (b FaultyResponseStates) Set(ctx context.Context, key store.ResponseStateKey, st store.ResponseState) error {
	if err := b.apply(ctx); err != nil {
		return err
	}
	return b.ResponseStateBackend.Set(ctx, key, st)
}

func (b FaultyResponseStates) SetIfAbsent(ctx context.Context, key store.ResponseStateKey, st store.ResponseState) error {
	if err := b.apply(ctx); err != nil {
		return err
	}
	return b.ResponseStateBackend.SetIfAbsent(ctx, key, st)
}
