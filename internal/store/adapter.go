package store

import (
	"context"
	"sync"
	"sync/atomic"
	"time"
)

// This file joins the in-memory stores, which serve every request, to a backend that keeps
// their entries. What a slow or failing backend means is decided here and nowhere else: a
// read is a miss, a write is dropped, both are counted, and no caller ever sees an error or
// waits longer than ReadTimeout.

// Backends are the optional durable copies of a Store's entries.
type Backends struct {
	Sessions       SessionBackend
	ResponseStates ResponseStateBackend
	Control        ControlBackend
}

// AdapterOptions tune how a Store uses its backends. The zero value means the defaults.
type AdapterOptions struct {
	// ReadTimeout bounds reading Responses API state through on a memory miss (50ms).
	ReadTimeout time.Duration
	// WriteTimeout bounds each write (2s).
	WriteTimeout time.Duration
	// LoadTimeout bounds loading the control plane's state (10s).
	LoadTimeout time.Duration
	// QueueSize bounds the writes waiting per store; the oldest is dropped (1024).
	QueueSize int
	// After FailureLimit failed reads in a row, reads leave the backend alone for Cooldown
	// (5, 10s). Writes likewise, separately: a backend too slow for ReadTimeout may still
	// keep up with writes.
	FailureLimit int
	Cooldown     time.Duration
}

func (o AdapterOptions) withDefaults() AdapterOptions {
	def := func(d *time.Duration, v time.Duration) {
		if *d <= 0 {
			*d = v
		}
	}
	def(&o.ReadTimeout, 50*time.Millisecond)
	def(&o.WriteTimeout, 2*time.Second)
	def(&o.LoadTimeout, 10*time.Second)
	def(&o.Cooldown, 10*time.Second)
	if o.QueueSize <= 0 {
		o.QueueSize = 1024
	}
	if o.FailureLimit <= 0 {
		o.FailureLimit = 5
	}
	return o
}

// WithBackends returns a copy of s whose sessions and Responses API state are also written
// to the given backends, and whose control plane loads and saves its state in one. A nil
// backend leaves that state purely in memory, as it is. Call Close to write out what is
// queued.
func (s *Store) WithBackends(b Backends, opts AdapterOptions) *Store {
	out := *s
	if b.Sessions != nil {
		out.Sessions = &persistedSessions{SessionStore: s.Sessions, backend: b.Sessions, link: newBackendLink(StoreSessions, opts)}
	}
	if b.ResponseStates != nil {
		out.ResponseStates = &persistedResponseStates{ResponseStateStore: s.ResponseStates, backend: b.ResponseStates, link: newBackendLink(StoreResponseStates, opts)}
	}
	if b.Control != nil {
		out.Control = &ControlLink{backend: b.Control, link: newBackendLink(StoreControl, opts)}
	}
	return &out
}

// Close stops the background writers after they have written what is queued. It gives up,
// dropping the rest, when ctx is done or the backend is failing (see
// AdapterOptions.FailureLimit). Entries set afterwards stay in memory only. A pure in-memory
// Store has no writers.
func (s *Store) Close(ctx context.Context) error {
	var err error
	for _, l := range s.links() {
		if e := l.close(ctx); e != nil {
			err = e
		}
	}
	return err
}

// Values of BackendStats.Store, and of the store label of the marv_store_* metrics.
const (
	StoreSessions       = "sessions"
	StoreResponseStates = "response_states"
	StoreControl        = "control"
)

// BackendOp is a kind of backend call, and a value of the op label of
// marv_store_errors_total.
type BackendOp int

const (
	OpRead BackendOp = iota
	OpWrite
	OpDelete
	numBackendOps
)

func (op BackendOp) String() string { return [...]string{"read", "write", "delete"}[op] }

// BackendStats counts what a store's backend failed to do since the process started.
type BackendStats struct {
	Store   string
	Errors  map[BackendOp]uint64 // failed calls, retries included; has every op the store uses
	Dropped uint64               // writes given up: failed for good, too many waiting, or left over at Close
}

// BackendStats returns the stats of each store that has a backend.
func (s *Store) BackendStats() []BackendStats {
	var out []BackendStats
	for _, l := range s.links() {
		out = append(out, l.stats())
	}
	return out
}

func (s *Store) links() []*backendLink {
	var out []*backendLink
	if p, ok := s.Sessions.(*persistedSessions); ok {
		out = append(out, p.link)
	}
	if p, ok := s.ResponseStates.(*persistedResponseStates); ok {
		out = append(out, p.link)
	}
	if s.Control != nil {
		out = append(out, s.Control.link)
	}
	return out
}

// persistedSessions writes pins through to a backend. It never reads one back: a miss is
// what every conversation starts with.
type persistedSessions struct {
	SessionStore // in memory
	backend      SessionBackend
	link         *backendLink
}

func (p *persistedSessions) Set(ctx context.Context, key SessionKey, pin SessionPin) {
	if pin.UpdatedAt.IsZero() {
		pin.UpdatedAt = time.Now() // the same age in both places
	}
	p.SessionStore.Set(ctx, key, pin)
	p.link.enqueue(OpWrite, func(ctx context.Context) error { return p.backend.Set(ctx, key, pin) })
}

// Update queues the write while memory is still locked, so that the backend sees the
// updates of a key in the order memory did.
func (p *persistedSessions) Update(ctx context.Context, key SessionKey, next func(SessionPin, bool) SessionPin) {
	p.SessionStore.Update(ctx, key, func(cur SessionPin, found bool) SessionPin {
		pin := next(cur, found)
		if pin.UpdatedAt.IsZero() {
			pin.UpdatedAt = time.Now()
		}
		p.link.enqueue(OpWrite, func(ctx context.Context) error { return p.backend.Set(ctx, key, pin) })
		return pin
	})
}

func (p *persistedSessions) Delete(ctx context.Context, key SessionKey) {
	p.SessionStore.Delete(ctx, key)
	p.link.enqueue(OpDelete, func(ctx context.Context) error { return p.backend.Delete(ctx, key) })
}

// persistedResponseStates writes Responses API state through to a backend and reads it back
// on a miss: the upstream keeps state far longer than memory may, and without its entry a
// continuation would go to the wrong place.
type persistedResponseStates struct {
	ResponseStateStore // in memory
	backend            ResponseStateBackend
	link               *backendLink
}

func (p *persistedResponseStates) Get(ctx context.Context, key ResponseStateKey) (ResponseState, bool) {
	if st, ok := p.ResponseStateStore.Get(ctx, key); ok {
		return st, true
	}
	var st ResponseState
	found := false
	if !p.link.read(ctx, func(ctx context.Context) (err error) {
		st, found, err = p.backend.Get(ctx, key)
		return err
	}) || !found {
		return ResponseState{}, false
	}
	// Not over an entry a concurrent request has just learned.
	if !p.ResponseStateStore.SetIfAbsent(ctx, key, st) {
		if newer, ok := p.ResponseStateStore.Get(ctx, key); ok {
			return newer, true
		}
	}
	return st, true
}

func (p *persistedResponseStates) Set(ctx context.Context, key ResponseStateKey, st ResponseState) {
	if st.UpdatedAt.IsZero() {
		st.UpdatedAt = time.Now()
	}
	p.ResponseStateStore.Set(ctx, key, st)
	p.link.enqueue(OpWrite, func(ctx context.Context) error { return p.backend.Set(ctx, key, st) })
}

func (p *persistedResponseStates) SetIfAbsent(ctx context.Context, key ResponseStateKey, st ResponseState) bool {
	if st.UpdatedAt.IsZero() {
		st.UpdatedAt = time.Now()
	}
	if !p.ResponseStateStore.SetIfAbsent(ctx, key, st) {
		return false
	}
	p.link.enqueue(OpWrite, func(ctx context.Context) error {
		if err := p.backend.SetIfAbsent(ctx, key, st); err != nil {
			return err
		}
		// The backend may have had an entry that memory did not know of. It is the better
		// one, so it replaces st in memory too, unless something newer already has.
		row, ok, err := p.backend.Get(ctx, key)
		if err != nil || !ok {
			return nil // written, which is what counts
		}
		if cur, ok := p.ResponseStateStore.Get(ctx, key); ok && cur == st {
			p.ResponseStateStore.Set(ctx, key, row)
		}
		return nil
	})
	return true
}

// backendLink is the connection between one store and its backend: the queue and goroutine
// that write in the background, the timeouts, the cooldown and the counters.
type backendLink struct {
	store string
	opts  AdapterOptions

	errors  [numBackendOps]atomic.Uint64
	dropped atomic.Uint64

	mu     sync.Mutex
	queue  []queuedWrite // oldest first, at most opts.QueueSize
	closed bool
	reads  backendHealth
	writes backendHealth

	wake    chan struct{} // capacity 1: something was queued
	closing chan struct{} // closed by close: write out the queue and end
	stop    context.Context
	halt    context.CancelFunc // ends the writer without waiting for the queue
	done    chan struct{}
}

// backendHealth decides when to leave a backend alone. backendLink.mu guards it.
type backendHealth struct {
	failures int       // in a row
	retryAt  time.Time // no calls before this, once failures reached the limit
}

type queuedWrite struct {
	op BackendOp
	do func(context.Context) error
}

func newBackendLink(store string, opts AdapterOptions) *backendLink {
	l := &backendLink{store: store, opts: opts.withDefaults(), wake: make(chan struct{}, 1), closing: make(chan struct{}), done: make(chan struct{})}
	l.stop, l.halt = context.WithCancel(context.Background())
	go l.run()
	return l
}

// read makes one backend read for a request, and reports whether it succeeded.
func (l *backendLink) read(ctx context.Context, do func(context.Context) error) bool {
	if l.cooldown(&l.reads) > 0 {
		return false
	}
	callCtx, cancel := context.WithTimeout(ctx, l.opts.ReadTimeout)
	defer cancel()
	err := do(callCtx)
	if err != nil && ctx.Err() != nil {
		return false // the client went away, which says nothing about the backend
	}
	l.note(&l.reads, OpRead, err)
	return err == nil
}

// enqueue hands a write to the background writer. It never blocks.
func (l *backendLink) enqueue(op BackendOp, do func(context.Context) error) {
	l.mu.Lock()
	if l.closed {
		l.mu.Unlock()
		l.dropped.Add(1)
		return
	}
	if len(l.queue) >= l.opts.QueueSize {
		l.queue[0] = queuedWrite{} // let the closure go
		l.queue = l.queue[1:]
		l.dropped.Add(1)
	}
	l.queue = append(l.queue, queuedWrite{op, do})
	l.mu.Unlock()
	select {
	case l.wake <- struct{}{}:
	default:
	}
}

// run writes the queue in order until close. The writes are not tied to any request, so a
// client that disconnects does not cancel one.
func (l *backendLink) run() {
	defer close(l.done)
	for {
		if wait := l.cooldown(&l.writes); wait > 0 {
			select {
			case <-time.After(wait):
			case <-l.closing:
				return // waiting out the cooldown for each write left could take hours
			}
		}
		w, ok := l.next()
		if !ok {
			select {
			case <-l.wake:
				continue
			case <-l.closing:
			}
			// Nothing is queued after closing, but something may have been just before.
			if w, ok = l.next(); !ok {
				return
			}
		}
		// Once more if it fails: usually that is a lost connection.
		if !l.write(w) && (l.cooldown(&l.writes) > 0 || !l.write(w)) {
			l.dropped.Add(1)
		}
		if l.stop.Err() != nil {
			return
		}
	}
}

func (l *backendLink) write(w queuedWrite) bool {
	if l.stop.Err() != nil {
		return false
	}
	ctx, cancel := context.WithTimeout(l.stop, l.opts.WriteTimeout)
	defer cancel()
	err := w.do(ctx)
	if err != nil && l.stop.Err() != nil {
		return false // cut off by close, which says nothing about the backend
	}
	l.note(&l.writes, w.op, err)
	return err == nil
}

func (l *backendLink) next() (w queuedWrite, ok bool) {
	l.mu.Lock()
	defer l.mu.Unlock()
	if len(l.queue) == 0 {
		return queuedWrite{}, false
	}
	w = l.queue[0]
	l.queue[0] = queuedWrite{}
	l.queue = l.queue[1:]
	return w, true
}

// note records how a call went. After enough failures in a row the backend is left alone
// for a while; the first call after that decides whether to keep waiting.
func (l *backendLink) note(h *backendHealth, op BackendOp, err error) {
	if err != nil {
		l.errors[op].Add(1)
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	if err == nil {
		h.failures = 0
		return
	}
	if h.failures++; h.failures >= l.opts.FailureLimit {
		h.retryAt = time.Now().Add(l.opts.Cooldown)
	}
}

// cooldown returns how long to leave the backend alone, or 0.
func (l *backendLink) cooldown(h *backendHealth) time.Duration {
	l.mu.Lock()
	defer l.mu.Unlock()
	if h.failures < l.opts.FailureLimit {
		return 0
	}
	return max(0, time.Until(h.retryAt))
}

func (l *backendLink) close(ctx context.Context) error {
	l.mu.Lock()
	if !l.closed {
		l.closed = true
		close(l.closing)
	}
	l.mu.Unlock()
	var err error
	select {
	case <-l.done:
	case <-ctx.Done():
		err = ctx.Err()
	}
	l.halt()
	<-l.done
	l.mu.Lock()
	defer l.mu.Unlock()
	l.dropped.Add(uint64(len(l.queue)))
	l.queue = nil
	return err
}

func (l *backendLink) stats() BackendStats {
	st := BackendStats{Store: l.store, Errors: map[BackendOp]uint64{}, Dropped: l.dropped.Load()}
	ops := []BackendOp{OpRead, OpWrite}
	switch l.store {
	case StoreSessions:
		ops = []BackendOp{OpWrite, OpDelete}
	case StoreControl:
		ops = []BackendOp{OpRead, OpWrite, OpDelete}
	}
	for _, op := range ops {
		st.Errors[op] = l.errors[op].Load()
	}
	return st
}
