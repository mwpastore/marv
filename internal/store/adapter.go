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
}

// AdapterOptions tune how a Store uses its backends. The zero value means the defaults.
type AdapterOptions struct {
	// ReadTimeout bounds reading Responses API state through on a memory miss (50ms).
	ReadTimeout time.Duration
	// WriteTimeout bounds each background write (2s).
	WriteTimeout time.Duration
	// QueueSize bounds the writes waiting per store; the oldest is dropped (1024).
	QueueSize int
	// After FailureLimit failures in a row a backend is left alone for Cooldown (5, 10s).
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
// to the given backends. A nil backend leaves that store purely in memory, as it is. Call
// Close to write out what is queued.
func (s *Store) WithBackends(b Backends, opts AdapterOptions) *Store {
	out := *s
	if b.Sessions != nil {
		out.Sessions = &persistedSessions{SessionStore: s.Sessions, backend: b.Sessions, link: newBackendLink(StoreSessions, opts)}
	}
	if b.ResponseStates != nil {
		out.ResponseStates = &persistedResponseStates{ResponseStateStore: s.ResponseStates, backend: b.ResponseStates, link: newBackendLink(StoreResponseStates, opts)}
	}
	return &out
}

// Close stops the background writers after they have written what is queued, or when ctx is
// done. Entries set afterwards stay in memory only. A pure in-memory Store has none.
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
	Errors  map[BackendOp]uint64 // has every op the store uses
	Dropped uint64               // queued writes dropped: too many waiting, or still waiting at Close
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
	p.link.enqueue(OpWrite, func(ctx context.Context) error { return p.backend.SetIfAbsent(ctx, key, st) })
	return true
}

// backendLink is the connection between one store and its backend: the queue and goroutine
// that write in the background, the timeouts, the cooldown and the counters.
type backendLink struct {
	store string
	opts  AdapterOptions

	errors  [numBackendOps]atomic.Uint64
	dropped atomic.Uint64

	mu       sync.Mutex
	queue    []queuedWrite // oldest first, at most opts.QueueSize
	closed   bool
	failures int       // in a row
	retryAt  time.Time // no calls before this, when failures reached the limit

	wake chan struct{} // capacity 1: the queue or closed changed
	stop context.Context
	halt context.CancelFunc // ends the writer without waiting for the queue
	done chan struct{}
}

type queuedWrite struct {
	op BackendOp
	do func(context.Context) error
}

func newBackendLink(store string, opts AdapterOptions) *backendLink {
	l := &backendLink{store: store, opts: opts.withDefaults(), wake: make(chan struct{}, 1), done: make(chan struct{})}
	l.stop, l.halt = context.WithCancel(context.Background())
	go l.run()
	return l
}

// read makes one backend read for a request, and reports whether it succeeded.
func (l *backendLink) read(ctx context.Context, do func(context.Context) error) bool {
	if l.cooldown() > 0 {
		return false
	}
	callCtx, cancel := context.WithTimeout(ctx, l.opts.ReadTimeout)
	defer cancel()
	err := do(callCtx)
	if err != nil && ctx.Err() != nil {
		return false // the client went away, which says nothing about the backend
	}
	l.note(OpRead, err)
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
	l.signal()
}

func (l *backendLink) signal() {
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
		if wait := l.cooldown(); wait > 0 {
			select {
			case <-time.After(wait):
			case <-l.stop.Done():
				return
			}
		}
		w, ok, closed := l.next()
		if !ok {
			if closed {
				return
			}
			select {
			case <-l.wake:
			case <-l.stop.Done():
				return
			}
			continue
		}
		if l.write(w) != nil && l.stop.Err() == nil && l.cooldown() == 0 {
			_ = l.write(w) // once more: most failures are a lost connection
		}
		if l.stop.Err() != nil {
			return
		}
	}
}

func (l *backendLink) write(w queuedWrite) error {
	ctx, cancel := context.WithTimeout(l.stop, l.opts.WriteTimeout)
	defer cancel()
	err := w.do(ctx)
	l.note(w.op, err)
	return err
}

func (l *backendLink) next() (w queuedWrite, ok, closed bool) {
	l.mu.Lock()
	defer l.mu.Unlock()
	if len(l.queue) == 0 {
		return queuedWrite{}, false, l.closed
	}
	w = l.queue[0]
	l.queue[0] = queuedWrite{}
	l.queue = l.queue[1:]
	return w, true, l.closed
}

// note records how a call went. After enough failures in a row the backend is left alone
// for a while; the first call after that decides whether to keep waiting.
func (l *backendLink) note(op BackendOp, err error) {
	if err != nil {
		l.errors[op].Add(1)
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	if err == nil {
		l.failures = 0
		return
	}
	if l.failures++; l.failures >= l.opts.FailureLimit {
		l.retryAt = time.Now().Add(l.opts.Cooldown)
	}
}

// cooldown returns how long to leave the backend alone, or 0.
func (l *backendLink) cooldown() time.Duration {
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.failures < l.opts.FailureLimit {
		return 0
	}
	return max(0, time.Until(l.retryAt))
}

func (l *backendLink) close(ctx context.Context) error {
	l.mu.Lock()
	l.closed = true
	l.mu.Unlock()
	l.signal()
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
	if l.store == StoreSessions {
		ops = []BackendOp{OpWrite, OpDelete}
	}
	for _, op := range ops {
		st.Errors[op] = l.errors[op].Load()
	}
	return st
}
