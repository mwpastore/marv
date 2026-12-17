package control

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"slices"
	"strings"
	"time"

	"github.com/prometheus/client_golang/prometheus"

	"github.com/mwpastore/marv/internal/router"
	"github.com/mwpastore/marv/internal/store"
)

// This file loads the control plane's state from its backend: at startup, and when the
// backend turns out to hold something this process did not write.

const (
	pruneInterval  = time.Hour
	auditRetention = 90 * 24 * time.Hour
)

// restore puts the stored state into force at startup.
func (m *Manager) restore() (err error) {
	m.persistMu.Lock()
	m.mu.Lock()
	defer m.end()
	defer func() {
		if err != nil { // nobody gets this Manager, so its timers must do nothing
			m.unsaved, m.mustReload = nil, false
			m.overrides.Replace(nil)
			m.scheduleExpiryLocked()
		}
	}()
	st, err := m.backend.Load(context.Background())
	if err != nil {
		return err
	}
	if st.Version == 0 {
		m.audit = st.Audit // of what changed no state
		return nil
	}
	if err := m.adoptLocked(st); err != nil {
		return err
	}
	if m.unsaved == nil {
		return nil
	}
	return m.settleOnceLocked(context.Background())
}

// recoverLocked deals with a commit that failed with err.
func (m *Manager) recoverLocked(ctx context.Context, err error) {
	conflict := errors.Is(err, ErrBackendConflict)
	if !conflict && !errors.Is(err, ErrBackendOutcomeUnknown) {
		return
	}
	m.mustReload = true
	if conflict {
		m.conflicts++
		if m.reloadLocked(ctx) == nil && m.unsaved == nil {
			return
		}
	}
	m.settleLaterLocked(minSettleRetry)
}

// reloadLocked loads what is stored and, if this process did not write it, puts it into
// force. Both locks are held, and m.mu is released while the backend reads.
func (m *Manager) reloadLocked(ctx context.Context) error {
	st, err := m.loadUnlocked(context.WithoutCancel(ctx))
	switch {
	case err != nil:
		err = fmt.Errorf("%w: reloading it: %w", ErrBackendUnavailable, err)
	case st.Version == m.savedVersion:
		// Nothing new.
	case st.Version < m.savedVersion:
		// Someone restored or emptied the database. Following it could lift a drain, and its
		// next versions would be numbers already used for something else.
		err = fmt.Errorf("%w: its version went back from %d to %d; restart marv to use it", ErrBackendConflict, m.savedVersion, st.Version)
	default:
		err = m.adoptLocked(st)
	}
	if err != nil {
		m.logger.Error("control-plane state not reloaded", "error", err)
		return err
	}
	m.mustReload = false
	return nil
}

func (m *Manager) loadUnlocked(ctx context.Context) (store.ControlState, error) {
	m.mu.Unlock()
	defer m.mu.Lock()
	return m.backend.Load(ctx)
}

// adoptLocked puts a loaded state into force in place of the current one. Overrides that
// have expired or do not fit the config are left out; m.unsaved then says so.
func (m *Manager) adoptLocked(st store.ControlState) error {
	now := m.now()
	live := unexpired(st.Overrides, now)
	set, prepared, dropped, err := m.applicable(live)
	if err != nil {
		return err
	}
	for key := range st.Overrides {
		if _, ok := live[key]; !ok {
			dropped = append(dropped, droppedOverride{key: key, reason: dropExpired})
		}
	}

	m.version, m.savedVersion = st.Version, st.Version
	m.history, m.audit = st.History, st.Audit
	if n := len(m.history); n == 0 || m.history[n-1].Version != st.Version {
		m.history = append(m.history, store.VersionRecord{Version: st.Version, Overrides: cloneOverrides(st.Overrides)})
	}

	// Drains first, and the new before the old go, so that no request slips through.
	breaker := m.router.Breaker()
	for _, d := range st.Drains {
		breaker.InstallDrain(d)
	}
	for _, d := range breaker.ListDrains() {
		if !slices.ContainsFunc(st.Drains, func(s router.DrainEntry) bool { return s.Target == d.Target }) {
			breaker.Undrain(d.Target)
		}
	}

	m.expiryBlocked = false
	m.unsaved = nil
	m.publishLocked(set, prepared)
	m.scheduleExpiryLocked()
	if len(dropped) > 0 {
		detail := "dropped " + describeDropped(dropped)
		m.unsaved = &unsaved{"overrides_dropped", detail}
		for _, d := range dropped {
			m.dropped[d.reason]++
		}
		m.logger.Warn("stored route overrides no longer apply", "detail", detail)
	}
	m.logger.Info("control-plane state loaded", "version", m.version, "overrides", len(set), "drains", len(st.Drains))
	return nil
}

// Why an override was dropped: values of the reason label of marv_overrides_dropped_total.
const (
	dropExpired = "expired"
	dropInvalid = "invalid"
)

type droppedOverride struct {
	key    string
	reason string
	err    error // why it is invalid
}

func describeDropped(dropped []droppedOverride) string {
	slices.SortFunc(dropped, func(a, b droppedOverride) int { return strings.Compare(a.key, b.key) })
	parts := make([]string, len(dropped))
	for i, d := range dropped {
		parts[i] = fmt.Sprintf("%s (%s)", d.key, d.reason)
		if d.err != nil {
			parts[i] = fmt.Sprintf("%s (%s: %v)", d.key, d.reason, d.err)
		}
	}
	return "route override(s) " + strings.Join(parts, ", ")
}

// applicable returns the overrides of set that the config is valid with, compiled, and the
// others. If they do not all work together, older ones win.
func (m *Manager) applicable(set map[string]RouteOverride) (map[string]RouteOverride, *router.PreparedConfig, []droppedOverride, error) {
	if prepared, err := m.prepare(set); err == nil {
		return cloneOverrides(set), prepared, nil, nil
	}
	kept := map[string]RouteOverride{}
	prepared, err := m.prepare(kept)
	if err != nil {
		return nil, nil, nil, err
	}
	rest := slices.SortedFunc(maps.Keys(set), func(a, b string) int {
		if c := set[a].UpdatedAt.Compare(set[b].UpdatedAt); c != 0 {
			return c
		}
		return strings.Compare(a, b)
	})
	var dropped []droppedOverride
	// One may be valid only with another that comes after it, so repeat while that helps.
	for added := true; added; {
		added, dropped = false, nil
		for _, key := range rest {
			kept[key] = set[key]
			p, err := m.prepare(kept)
			if err != nil {
				delete(kept, key)
				dropped = append(dropped, droppedOverride{key, dropInvalid, err})
				continue
			}
			prepared, added = p, true
		}
		rest = rest[:0]
		for _, d := range dropped {
			rest = append(rest, d.key)
		}
	}
	return cloneOverrides(kept), prepared, dropped, nil
}

// prune has the backend delete what is too old, now and every hour.
func (m *Manager) prune() {
	now := m.now()
	m.backend.Prune(store.ControlPrune{Now: now, AuditBefore: now.Add(-auditRetention), MaxHistory: store.MaxControlHistory})
	time.AfterFunc(pruneInterval, m.prune)
}

var (
	conflictsDesc = prometheus.NewDesc(
		"marv_control_conflicts_total",
		"Control-plane changes refused because another process had written to the same database. Two marv instances must not share one. Absent while control-plane state is kept only in memory.",
		nil, nil,
	)
	droppedDesc = prometheus.NewDesc(
		"marv_overrides_dropped_total",
		"Stored route overrides that were not put back into force when control-plane state was loaded, by reason: expired, or invalid with the current config. Absent while control-plane state is kept only in memory.",
		[]string{"reason"}, nil,
	)
)

// Describe implements prometheus.Collector.
func (m *Manager) Describe(ch chan<- *prometheus.Desc) {
	ch <- conflictsDesc
	ch <- droppedDesc
}

// Collect implements prometheus.Collector.
func (m *Manager) Collect(ch chan<- prometheus.Metric) {
	if m.backend == nil {
		return
	}
	m.mu.Lock()
	conflicts, dropped := m.conflicts, maps.Clone(m.dropped)
	m.mu.Unlock()
	ch <- prometheus.MustNewConstMetric(conflictsDesc, prometheus.CounterValue, float64(conflicts))
	for reason, n := range dropped {
		ch <- prometheus.MustNewConstMetric(droppedDesc, prometheus.CounterValue, float64(n), reason)
	}
}
