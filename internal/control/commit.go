package control

import (
	"context"
	"crypto/rand"
	"errors"
	"fmt"
	"strings"
	"time"

	"github.com/mwpastore/marv/internal/config"
	"github.com/mwpastore/marv/internal/router"
	"github.com/mwpastore/marv/internal/store"
)

// This file is the one way the control plane's state changes. A change is checked, then
// saved to the backend if there is one, then applied in memory, where nothing can fail
// anymore; so memory never has what the backend refused, and no step is ever undone.
//
// persistMu is held from the check to the end, so that what was checked still holds when the
// change is applied. m.mu is released while the backend writes, so that State never waits
// for it. persistMu is always taken first.
//
// Expiry is the exception: an override past its deadline goes from memory at once, whether
// or not the backend can be written, and its version follows once that is saved. The stored
// row does no harm meanwhile, since it carries its deadline. Overrides that are dropped when
// state is loaded, since they do not fit the config, work the same way. See restore.go.

const (
	minSettleRetry = time.Second
	maxSettleRetry = time.Minute
)

var (
	// ErrBackendUnavailable means a change could not be saved, and was not applied.
	ErrBackendUnavailable = errors.New("control-plane state could not be saved")
	// ErrBackendOutcomeUnknown means a change was not applied, but may have been saved.
	ErrBackendOutcomeUnknown = errors.New("control-plane change was not applied, and whether it was saved is unknown")
	// ErrBackendConflict means another process wrote to the same backend, so the change was
	// not applied. What that process wrote is loaded and put into force.
	ErrBackendConflict = errors.New("another marv instance wrote to the same control-plane state")
)

// change is a checked mutation, ready to be committed.
type change struct {
	actor, claimedActor, action, detail string

	// overrides and prepared are the new set and the config compiled from it; both nil if
	// the change leaves the overrides alone.
	overrides map[string]RouteOverride
	prepared  *router.PreparedConfig

	drainSave   *router.DrainEntry
	drainRemove []string
}

// begin starts a mutation: it takes both locks, settles what is open (see settleLocked), and
// checks the caller's expected version. After an error the locks are not held; otherwise the
// caller must call m.end.
func (m *Manager) begin(ctx context.Context, expectedVersion uint64) error {
	m.persistMu.Lock()
	m.mu.Lock()
	m.expireLocked()
	if err := m.settleLocked(ctx); err != nil {
		m.end()
		return err
	}
	if expectedVersion != 0 && expectedVersion != m.version {
		err := fmt.Errorf("%w: current=%d expected=%d", ErrVersionConflict, m.version, expectedVersion)
		m.end()
		return err
	}
	return nil
}

func (m *Manager) end() {
	m.mu.Unlock()
	m.persistMu.Unlock()
}

// commitLocked saves and applies c under the next version. Both locks are held, and m.mu is
// released while the backend writes. After an error c has not been applied; but after
// ErrBackendConflict, what another process stored may have been.
func (m *Manager) commitLocked(ctx context.Context, c change) error {
	inForce := c.overrides
	if inForce == nil {
		inForce = m.overrides.Load()
	}
	next := m.version + 1
	rec := store.VersionRecord{Version: next, Overrides: cloneOverrides(inForce)}
	entry := m.auditEntry(next, c.actor, c.claimedActor, c.action, c.detail, false)

	if m.backend != nil {
		err := m.saveUnlocked(ctx, store.ControlCommit{
			ID:               rand.Text(),
			ExpectedVersion:  m.savedVersion,
			History:          rec,
			Audit:            entry,
			ReplaceOverrides: c.overrides != nil,
			DrainSave:        c.drainSave,
			DrainRemove:      c.drainRemove,
		})
		if err != nil {
			m.logger.Error("control-plane change not applied", "action", c.action, "detail", c.detail, "error", err)
			m.recoverLocked(ctx, err)
			return err
		}
		m.savedVersion = next
	}

	m.version = next
	if c.overrides != nil {
		m.applyOverridesLocked(c.overrides, c.prepared)
	}
	if c.drainSave != nil {
		m.router.Breaker().InstallDrain(*c.drainSave)
	}
	for _, target := range c.drainRemove {
		m.router.Breaker().Undrain(target)
	}
	m.history = append(m.history, rec)
	if len(m.history) > store.MaxControlHistory {
		m.history = m.history[len(m.history)-store.MaxControlHistory:]
	}
	m.recordAuditLocked(entry)
	return nil
}

// applyOverridesLocked puts a committed set into force, less what expired while it was being
// saved.
func (m *Manager) applyOverridesLocked(set map[string]RouteOverride, prepared *router.PreparedConfig) {
	m.unsaved = nil
	if live := unexpired(set, m.now()); len(live) < len(set) {
		if p, err := m.prepare(live); err == nil {
			set, prepared = live, p
			m.unsaved = &unsaved{"override_expired", expiredDetail}
			m.settleLaterLocked(0)
		}
	}
	m.expiryBlocked = false
	m.publishLocked(set, prepared)
	m.scheduleExpiryLocked()
}

// publishLocked routes by a new set of overrides. The catalog goes first, so that it knows
// every target by the time a request can be routed to it.
func (m *Manager) publishLocked(set map[string]RouteOverride, prepared *router.PreparedConfig) {
	if m.catalog != nil {
		m.catalog.ApplyConfig(prepared.Config())
	}
	m.router.CommitConfig(prepared, m.version)
	m.overrides.Replace(set)
}

// prepare builds, validates and compiles the base config with the given overrides.
func (m *Manager) prepare(overrides map[string]RouteOverride) (*router.PreparedConfig, error) {
	cfg, err := m.buildEffectiveConfig(overrides)
	if err != nil {
		return nil, err
	}
	p, err := m.router.PrepareConfig(cfg)
	if err != nil {
		return nil, fmt.Errorf("validation failed: %w", err)
	}
	return p, nil
}

// saveUnlocked is save with m.mu, which is held, released meanwhile.
func (m *Manager) saveUnlocked(ctx context.Context, c store.ControlCommit) error {
	m.mu.Unlock()
	defer m.mu.Lock()
	return m.save(ctx, c)
}

// save writes c to the backend and returns nil only if it is stored.
func (m *Manager) save(ctx context.Context, c store.ControlCommit) error {
	// A caller who goes away does not leave a commit half done.
	ctx = context.WithoutCancel(ctx)
	err := m.backend.Commit(ctx, c)
	if err == nil {
		return nil
	}
	if errors.Is(err, store.ErrCommitConflict) {
		return fmt.Errorf("%w: %w", ErrBackendConflict, err)
	}
	// It may have been stored all the same.
	version, id, readErr := m.backend.ReadVersion(ctx)
	switch {
	case readErr != nil:
		return fmt.Errorf("%w: %w; reading back: %w", ErrBackendOutcomeUnknown, err, readErr)
	case version == c.History.Version && id == c.ID:
		return nil
	case version == c.ExpectedVersion:
		return fmt.Errorf("%w: %w", ErrBackendUnavailable, err)
	default:
		return fmt.Errorf("%w: expected version %d, found %d", ErrBackendConflict, c.ExpectedVersion, version)
	}
}

// expire is the expiry timer's function.
func (m *Manager) expire() {
	m.mu.Lock()
	m.expireLocked()
	m.scheduleExpiryLocked()
	m.mu.Unlock()
	m.settle()
}

// expireLocked takes expired overrides out of force. The version stays as it is until
// settleLocked.
func (m *Manager) expireLocked() {
	current := m.overrides.Load()
	live := unexpired(current, m.now())
	if len(live) == len(current) {
		return
	}
	prepared, err := m.prepare(live)
	if err != nil {
		// What is left does not work on its own: say, the expired override broke a cycle that
		// a later one closed. Keep it all until another change or expiry resolves it.
		if !m.expiryBlocked {
			m.logger.Warn("expired route overrides stay in force: the config without them is invalid", "error", err)
		}
		m.expiryBlocked = true
		return
	}
	m.expiryBlocked = false
	if m.unsaved == nil {
		m.unsaved = &unsaved{"override_expired", expiredDetail}
	} else if !strings.Contains(m.unsaved.detail, expiredDetail) {
		m.unsaved.detail += "; " + expiredDetail
	}
	m.publishLocked(live, prepared)
}

// unsaved is what happened to the overrides in force that the backend does not know yet, as
// the audit entry will tell it.
type unsaved struct{ action, detail string }

const expiredDetail = "reverted expired route override(s)"

// settle does what settleLocked does, from a timer.
func (m *Manager) settle() {
	m.persistMu.Lock()
	m.mu.Lock()
	defer m.end()
	_ = m.settleLocked(context.Background()) // logged, and tried again
}

// settleLocked brings memory and the backend together where they have parted: it loads what
// is stored if that may have changed behind our back, and commits overrides that went out of
// force without a commit. Both locks are held. If it fails it is tried again later.
func (m *Manager) settleLocked(ctx context.Context) error {
	if !m.mustReload && m.unsaved == nil {
		m.settleRetry = 0
		return nil
	}
	err := m.settleOnceLocked(ctx)
	if err != nil {
		m.settleRetry = min(max(2*m.settleRetry, minSettleRetry), maxSettleRetry)
		m.settleLaterLocked(m.settleRetry)
		return err
	}
	m.settleRetry = 0
	return nil
}

func (m *Manager) settleOnceLocked(ctx context.Context) error {
	if m.mustReload {
		if err := m.reloadLocked(ctx); err != nil {
			return err
		}
	}
	if m.unsaved == nil {
		return nil
	}
	set := m.overrides.Load()
	prepared, err := m.prepare(set)
	if err != nil {
		return err
	}
	return m.commitLocked(ctx, change{
		actor: "system", action: m.unsaved.action,
		detail:    fmt.Sprintf("%s -> version=%d", m.unsaved.detail, m.version+1),
		overrides: set, prepared: prepared,
	})
}

// settleLaterLocked runs settle after a delay, unless that is already due.
func (m *Manager) settleLaterLocked(delay time.Duration) {
	if m.settleTimer != nil {
		return
	}
	m.settleTimer = time.AfterFunc(delay, func() {
		m.mu.Lock()
		m.settleTimer = nil
		m.mu.Unlock()
		m.settle()
	})
}

// scheduleExpiryLocked sets the timer for the next override to expire.
func (m *Manager) scheduleExpiryLocked() {
	if m.expiryTimer != nil {
		m.expiryTimer.Stop()
		m.expiryTimer = nil
	}
	now := m.now()
	var earliest time.Time
	for _, ov := range m.overrides.Load() {
		if ov.ExpiresAt.IsZero() || m.expiryBlocked && expired(ov, now) {
			continue
		}
		if earliest.IsZero() || ov.ExpiresAt.Before(earliest) {
			earliest = ov.ExpiresAt
		}
	}
	if earliest.IsZero() {
		return
	}
	m.expiryTimer = time.AfterFunc(max(earliest.Sub(now), time.Millisecond), m.expire)
}

func expired(ov RouteOverride, now time.Time) bool {
	return !ov.ExpiresAt.IsZero() && !now.Before(ov.ExpiresAt)
}

// unexpired returns a copy of set without the overrides that have expired.
func unexpired(set map[string]RouteOverride, now time.Time) map[string]RouteOverride {
	out := cloneOverrides(set)
	for k, ov := range out {
		if expired(ov, now) {
			delete(out, k)
		}
	}
	return out
}

func (m *Manager) auditEntry(version uint64, actor, claimedActor, action, detail string, dryRun bool) AuditEntry {
	if actor == "" {
		actor = "admin"
	}
	return AuditEntry{
		Timestamp:    m.now().UTC(),
		Version:      version,
		Actor:        actor,
		ClaimedActor: claimedActor,
		Action:       action,
		Detail:       detail,
		DryRun:       dryRun,
	}
}

// noteLocked audits something that changed no state: a dry run, a rejected change, a probe,
// a drain that was not there to remove. The backend gets it in the background.
func (m *Manager) noteLocked(actor, claimedActor, action, detail string, dryRun bool) {
	entry := m.auditEntry(m.version, actor, claimedActor, action, detail, dryRun)
	m.recordAuditLocked(entry)
	if m.backend != nil {
		m.backend.AppendAudit(entry)
	}
}

// noteRejected audits a mutation that failed with err, if that is not nil. No lock is held.
func (m *Manager) noteRejected(err error, actor, claimedActor, action, detail string, dryRun bool) {
	if err == nil {
		return
	}
	// Neither what was asked for nor the error is checked for length.
	const limit = 500
	if detail = fmt.Sprintf("rejected: %v; %s", err, detail); len(detail) > limit {
		detail = strings.ToValidUTF8(detail[:limit], "") + "..."
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	m.noteLocked(actor, claimedActor, action, detail, dryRun)
}

func (m *Manager) recordAuditLocked(entry AuditEntry) {
	m.audit = append(m.audit, entry)
	if len(m.audit) > store.MaxControlAudit {
		m.audit = m.audit[len(m.audit)-store.MaxControlAudit:]
	}
	m.logger.Info("control_audit",
		"version", entry.Version,
		"actor", entry.Actor,
		"claimed_actor", entry.ClaimedActor,
		"action", entry.Action,
		"detail", entry.Detail,
		"dry_run", entry.DryRun,
	)
}

func cloneOverrides(in map[string]RouteOverride) map[string]RouteOverride {
	out := make(map[string]RouteOverride, len(in))
	for k, v := range in {
		if v.Fallbacks != nil {
			v.Fallbacks = append([]config.FallbackTarget(nil), v.Fallbacks...)
		}
		if v.LocalFallback != nil {
			lf := *v.LocalFallback
			v.LocalFallback = &lf
		}
		out[k] = v
	}
	return out
}
