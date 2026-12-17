// Package store holds marv's mutable runtime state behind small interfaces:
// sticky-session pins, control-plane route overrides, target drains, where
// Responses API state lives, and the Gemini thought signatures and encrypted
// reasoning upstreams issued for tool calls.
//
// v1 ships only the in-memory implementations here (spec §4: single replica,
// state resets on restart). Memory serves every request; WithBackends adds a
// durable copy of the sessions and the Responses API state behind it, whose
// failures callers never see (docs/design/store-interfaces.md), and lets the control
// plane save what it changes in a ControlBackend. No backend exists yet
// outside storetest.
//
// This package is a leaf: it imports nothing from marv except internal/config,
// so router and control can both depend on it without a cycle. The value types
// (SessionPin, DrainEntry, RouteOverride, ResponseState) live here for the same reason;
// router and control re-export them as type aliases.
package store

import (
	"errors"
	"time"
)

// Store bundles the runtime state backends a router and its control plane share.
type Store struct {
	Sessions  SessionStore
	Drains    DrainStore
	Overrides OverrideStore
	// ResponseStates maps OpenAI Responses API state (stored responses, conversations)
	// to the target and key that hold it.
	ResponseStates ResponseStateStore
	// ThoughtSignatures maps Gemini tool-call IDs to the real thought signatures
	// the upstream issued for them, so later turns echo the real signature back.
	ThoughtSignatures ThoughtSignatureStore
	// EncryptedReasoning maps the first tool call of an answer from the Responses API to
	// the encrypted reasoning that led to it, for Chat Completions clients, which have no
	// field to send it back in. Unlike the other stores it holds model output, if only
	// OpenAI can read it, so it stays in process: no shared or durable backend.
	EncryptedReasoning ThoughtSignatureStore
	// Control is where the control plane loads and saves its state, or nil: then it is in
	// memory only, like everything else by default.
	Control *ControlLink
}

// NewMemory returns the default pure in-memory store. maxSessions and sessionTTL bound
// the session pins, maxResponseStates and responseStateTTL the map of Responses API state
// (defaults apply when <= 0).
func NewMemory(maxSessions int, sessionTTL time.Duration, maxResponseStates int, responseStateTTL time.Duration) *Store {
	return &Store{
		Sessions:           NewMemorySessions(maxSessions, sessionTTL),
		Drains:             NewMemoryDrains(),
		Overrides:          NewMemoryOverrides(),
		ResponseStates:     NewMemoryResponseStates(maxResponseStates, responseStateTTL),
		ThoughtSignatures:  NewMemoryThoughtSignatures(0, 0),
		EncryptedReasoning: NewMemoryEncryptedReasoning(0),
	}
}

// Validate reports whether every backend is set.
func (s *Store) Validate() error {
	switch {
	case s == nil:
		return errors.New("store: nil store")
	case s.Sessions == nil:
		return errors.New("store: nil session store")
	case s.Drains == nil:
		return errors.New("store: nil drain store")
	case s.Overrides == nil:
		return errors.New("store: nil override store")
	case s.ResponseStates == nil:
		return errors.New("store: nil response state store")
	case s.ThoughtSignatures == nil:
		return errors.New("store: nil thought signature store")
	case s.EncryptedReasoning == nil:
		return errors.New("store: nil encrypted reasoning store")
	}
	return nil
}
