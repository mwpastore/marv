package store

import (
	"context"
	"time"
)

// SessionBackend persists sticky-session pins outside the process. Unlike SessionStore,
// which the request path uses, its calls can wait and fail; an adapter (see WithBackends)
// joins the two. internal/store/storetest has the conformance tests for an implementation.
//
// Every method returns promptly once ctx is done: Store.Close waits for a call in progress. A
// row expires once its age, by UpdatedAt, is more than the backend's TTL, from when no method
// returns it, whether or not Prune has run. One that is set already expired need not be kept.
type SessionBackend interface {
	Get(ctx context.Context, key SessionKey) (SessionPin, bool, error)
	// Set inserts or replaces. The caller stamps UpdatedAt.
	Set(ctx context.Context, key SessionKey, pin SessionPin) error
	// Delete of a key that is not there is not an error.
	Delete(ctx context.Context, key SessionKey) error
	// LoadRecent returns up to n unexpired rows, most recently updated first. Rows updated
	// at the same time come in any order; the same goes for which of them Prune deletes.
	LoadRecent(ctx context.Context, n int) ([]SessionEntry, error)
	// Prune deletes the rows expired at now and then, while more than maxRows are left,
	// those with the oldest UpdatedAt. maxRows <= 0 means no cap.
	Prune(ctx context.Context, now time.Time, maxRows int) (PruneResult, error)
}

// ResponseStateBackend is SessionBackend for the map of Responses API state.
type ResponseStateBackend interface {
	Get(ctx context.Context, key ResponseStateKey) (ResponseState, bool, error)
	Set(ctx context.Context, key ResponseStateKey, st ResponseState) error
	// SetIfAbsent inserts, and leaves an unexpired row as it is.
	SetIfAbsent(ctx context.Context, key ResponseStateKey, st ResponseState) error
	LoadRecent(ctx context.Context, n int) ([]ResponseStateEntry, error)
	Prune(ctx context.Context, now time.Time, maxRows int) (PruneResult, error)
}

// SessionEntry is a stored pin with its key.
type SessionEntry struct {
	Key SessionKey
	Pin SessionPin
}

// ResponseStateEntry is a stored piece of Responses API state with its key.
type ResponseStateEntry struct {
	Key   ResponseStateKey
	State ResponseState
}

// PruneResult counts the rows a Prune deleted, by why.
type PruneResult struct {
	Expired int
	OverCap int
}
