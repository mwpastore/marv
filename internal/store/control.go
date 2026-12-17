package store

import (
	"context"
	"errors"
	"time"
)

// What a ControlBackend's Load returns at most, newest kept.
const (
	MaxControlHistory = 50
	MaxControlAudit   = 500
)

// ErrCommitConflict is what Commit returns when the stored version is not the one the
// commit was based on: another process writes to the same backend.
var ErrCommitConflict = errors.New("stored control-plane version is not the expected one")

// ControlBackend persists what the control plane changes at run time: its version, the
// route overrides, the drains, the rollback history and the audit log. Only the control
// plane writes to it, before it applies a change. Unlike OverrideStore and DrainStore,
// which requests read, its calls can wait and fail. internal/store/storetest has the
// conformance tests for an implementation.
//
// Every method returns promptly once ctx is done.
type ControlBackend interface {
	// Load returns what is stored. An empty backend holds version 0 and nothing else.
	Load(ctx context.Context) (ControlState, error)
	// Commit stores all of c, or nothing and returns an error: ErrCommitConflict if the
	// stored version is not c.ExpectedVersion, also if a concurrent commit just changed it.
	// After any other error it may have been stored all the same (the connection broke before
	// the answer came), unless ctx was done from the start; ReadVersion tells. The stored
	// version becomes c.History.Version, which need not be c.ExpectedVersion+1.
	Commit(ctx context.Context, c ControlCommit) error
	// ReadVersion returns the stored version and the ID of the commit that wrote it, or 0 and
	// "" for an empty backend.
	ReadVersion(ctx context.Context) (version uint64, commitID string, err error)
	// AppendAudit stores an entry about something that changed no state, such as a dry run. It
	// goes into the same log as those of commits, after what is there. The backend may be
	// empty, and e.Version need not be stored.
	AppendAudit(ctx context.Context, e AuditEntry) error
	// Prune deletes what p says is too old. None of it counts as a change of state.
	Prune(ctx context.Context, p ControlPrune) error
}

// ControlPrune says what a ControlBackend's Prune deletes. Expired overrides are not among
// it: the control plane removes those itself, with a commit.
type ControlPrune struct {
	// Now is the time by which drains have expired.
	Now time.Time
	// AuditBefore is when the oldest audit entry to keep was made.
	AuditBefore time.Time
	// MaxHistory is how many of the last versions to keep.
	MaxHistory int
}

// ControlCommit is one change of the control plane's state.
type ControlCommit struct {
	// ID is unique to this commit. Two processes can both try to write version N, so the
	// version alone does not tell whose commit was stored.
	ID              string
	ExpectedVersion uint64
	// History has the new version, and the overrides in force at it.
	History VersionRecord
	Audit   AuditEntry
	// ReplaceOverrides makes History.Overrides the stored set. Otherwise they are the same.
	ReplaceOverrides bool
	// DrainSave adds a drain or replaces the one on the same target.
	DrainSave *DrainEntry
	// DrainRemove lists the exact targets whose drain goes: removing a provider's leaves those
	// on its models. One that is not stored is not an error.
	DrainRemove []string
}

// ControlState is everything a ControlBackend holds.
type ControlState struct {
	Version   uint64
	Overrides map[string]RouteOverride // keyed as in OverrideStore; expired ones included
	Drains    []DrainEntry             // unexpired only, in no particular order
	History   []VersionRecord          // the last MaxControlHistory, oldest first
	Audit     []AuditEntry             // the last MaxControlAudit, in the order they were stored
}

// VersionRecord is the set of route overrides in force at a version, to roll back to.
type VersionRecord struct {
	Version   uint64
	Overrides map[string]RouteOverride
}

// AuditEntry logs every runtime control-plane mutation.
// Actor identifies the authenticated control-plane surface ("rest", "mcp", "system").
// ClaimedActor records any caller-asserted X-Marv-Actor header value — it is a
// caller claim for attribution among trusted admin-key holders, NOT a verified identity.
type AuditEntry struct {
	Timestamp    time.Time `json:"timestamp"`
	Version      uint64    `json:"version"`
	Actor        string    `json:"actor"`
	ClaimedActor string    `json:"claimed_actor,omitempty"`
	Action       string    `json:"action"`
	Detail       string    `json:"detail"`
	DryRun       bool      `json:"dry_run,omitempty"`
}

// ControlLink is the control plane's connection to its backend. It bounds how long each
// call takes and counts those that fail. Unlike the other stores' links it returns errors,
// except from what it does in the background: audit entries that change no state, and
// pruning.
type ControlLink struct {
	backend ControlBackend
	link    *backendLink
}

// Load is ControlBackend.Load.
func (c *ControlLink) Load(ctx context.Context) (st ControlState, err error) {
	err = c.call(ctx, OpRead, c.link.opts.LoadTimeout, func(ctx context.Context) error {
		st, err = c.backend.Load(ctx)
		return err
	})
	return st, err
}

// Commit is ControlBackend.Commit.
func (c *ControlLink) Commit(ctx context.Context, commit ControlCommit) error {
	return c.call(ctx, OpWrite, c.link.opts.WriteTimeout, func(ctx context.Context) error { return c.backend.Commit(ctx, commit) })
}

// ReadVersion is ControlBackend.ReadVersion.
func (c *ControlLink) ReadVersion(ctx context.Context) (version uint64, commitID string, err error) {
	err = c.call(ctx, OpRead, c.link.opts.WriteTimeout, func(ctx context.Context) error {
		version, commitID, err = c.backend.ReadVersion(ctx)
		return err
	})
	return version, commitID, err
}

func (c *ControlLink) call(ctx context.Context, op BackendOp, timeout time.Duration, do func(context.Context) error) error {
	ctx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()
	err := do(ctx)
	if err != nil && !errors.Is(err, ErrCommitConflict) { // a conflict is an answer
		c.link.errors[op].Add(1)
	}
	return err
}

// AppendAudit stores an entry in the background.
func (c *ControlLink) AppendAudit(e AuditEntry) {
	c.link.enqueue(OpWrite, func(ctx context.Context) error { return c.backend.AppendAudit(ctx, e) })
}

// Prune prunes in the background.
func (c *ControlLink) Prune(p ControlPrune) {
	c.link.enqueue(OpDelete, func(ctx context.Context) error { return c.backend.Prune(ctx, p) })
}
