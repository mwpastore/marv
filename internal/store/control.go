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
	Audit     []AuditEntry             // the last MaxControlAudit, oldest first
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
