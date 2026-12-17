package control

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"slices"
	"sync"
	"time"

	"github.com/mwpastore/marv/internal/catalog"
	"github.com/mwpastore/marv/internal/config"
	"github.com/mwpastore/marv/internal/router"
	"github.com/mwpastore/marv/internal/store"
	"github.com/mwpastore/marv/internal/telemetry"
)

var (
	ErrVersionConflict = errors.New("version conflict (stale expected_version)")
	ErrNotFound        = errors.New("virtual model or class not found")
)

// RouteOverride describes a live in-memory override for a simple virtual model route
// or a complex virtual model's class/catch_all/classifier route. Overrides are held in
// the router's store.OverrideStore; the alias keeps this package's existing name.
type RouteOverride = store.RouteOverride

// AuditEntry is one line of the control-plane audit log; the alias keeps this package's
// existing name.
type AuditEntry = store.AuditEntry

// StateSnapshot summarizes live routing & control-plane state.
type StateSnapshot struct {
	Version        uint64                 `json:"version"`
	ActiveSessions int                    `json:"active_sessions"`
	Drains         []router.DrainEntry    `json:"drains"`
	Breakers       []router.BreakerStatus `json:"breakers"`
	Overrides      []RouteOverride        `json:"overrides"`
}

// Manager coordinates atomic, validated, versioned in-memory routing mutations.
// Provider URLs, API keys, `local` flags, and `:local-only` rules are strictly immutable here.
// Upstream catalog verification I/O is always performed outside its locks so State()
// and Drain() never block behind a slow or hanging provider. Every mutation commits
// through commitLocked (see commit.go).
type Manager struct {
	persistMu sync.Mutex // serialises mutations; taken before mu, and held while a change is saved
	mu        sync.Mutex // guards the fields below; never held across I/O
	baseCfg   *config.Config
	router    *router.Router
	catalog   *catalog.Catalog
	telemetry *telemetry.Collector
	logger    *slog.Logger
	now       func() time.Time

	// backend persists every change, or is nil: then state is in memory only.
	backend      *store.ControlLink
	savedVersion uint64 // what backend holds, as far as we know; written only under both locks
	mustReload   bool   // backend may hold something else (see reloadLocked)
	conflicts    uint64
	dropped      map[string]uint64 // overrides dropped when state was loaded, by reason

	version   uint64              // the one authority; a router snapshot has the version it was published at
	overrides store.OverrideStore // key: vmID + "#" + className; read and replaced only under mu
	history   []store.VersionRecord
	audit     []AuditEntry

	expiryTimer   *time.Timer
	expiryBlocked bool     // expired overrides are still in force (see expireLocked)
	unsaved       *unsaved // overrides went out of force without a commit so far
	settleTimer   *time.Timer
	settleRetry   time.Duration

	probing sync.Mutex // held for the length of a capability probe; never acquired while holding mu
}

// NewManager builds the control plane of rt. If rt's store has a control backend, the state
// saved there is put into force before NewManager returns, so call it before serving. It
// fails if that state cannot be loaded: starting without the drains and overrides an
// operator set would be worse than not starting. The caller may try again.
func NewManager(baseCfg *config.Config, rt *router.Router, cat *catalog.Catalog, tel *telemetry.Collector) (*Manager, error) {
	if baseCfg == nil {
		return nil, errors.New("base config is required")
	}
	cloned := baseCfg.Clone()
	v := rt.Snapshot().Version
	m := &Manager{
		baseCfg:   cloned,
		router:    rt,
		catalog:   cat,
		telemetry: tel,
		logger:    slog.Default(),
		now:       time.Now,
		backend:   rt.Store().Control,
		dropped:   map[string]uint64{dropExpired: 0, dropInvalid: 0},
		version:   v,
		overrides: rt.Store().Overrides,
		history:   []store.VersionRecord{{Version: v, Overrides: make(map[string]RouteOverride)}},
	}
	if m.backend != nil {
		if err := m.restore(); err != nil {
			return nil, fmt.Errorf("restore control-plane state: %w", err)
		}
		m.prune()
	}
	return m, nil
}

// SetLogger attaches a structured logger for durable control-plane audit streaming.
func (m *Manager) SetLogger(l *slog.Logger) {
	if l == nil {
		return
	}
	m.mu.Lock()
	m.logger = l
	m.mu.Unlock()
}

// State returns current live routing state. It changes nothing and waits for no I/O.
func (m *Manager) State() StateSnapshot {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.stateLocked()
}

func (m *Manager) AuditLog(limit int) []AuditEntry {
	m.mu.Lock()
	defer m.mu.Unlock()
	n := len(m.audit)
	if limit <= 0 || limit > n {
		limit = n
	}
	out := make([]AuditEntry, 0, limit)
	for i := n - 1; i >= n-limit; i-- {
		out = append(out, m.audit[i])
	}
	return out
}

// DrainRequest configures a drain or undrain mutation with CAS and dry-run support.
type DrainRequest struct {
	Target          string        `json:"target"`
	TTL             time.Duration `json:"ttl,omitempty"`
	Reason          string        `json:"reason,omitempty"`
	ExpectedVersion uint64        `json:"expected_version,omitempty"`
	DryRun          bool          `json:"dry_run,omitempty"`
}

// validateDrainTarget runs OUTSIDE m.mu so draining a provider ID never blocks on I/O
// and draining a model target honors caller ctx cancellation.
func (m *Manager) validateDrainTarget(ctx context.Context, target string) error {
	if target == "" {
		return fmt.Errorf("target is required")
	}
	// Configured provider ID: pure in-memory check, zero I/O.
	if _, ok := m.baseCfg.Providers[target]; ok {
		return nil
	}
	ref, err := config.ParseModelRef(target)
	if err != nil {
		return fmt.Errorf("unknown drain target %q: must be a configured provider ID or <provider>/<model>", target)
	}
	if _, ok := m.baseCfg.Providers[ref.Provider]; !ok {
		return fmt.Errorf("unknown provider %q in drain target %q", ref.Provider, target)
	}
	if m.catalog != nil {
		if _, exists := m.catalog.Get(target); !exists {
			if err := m.catalog.VerifyOrDiscoverTarget(ctx, target); err != nil {
				return fmt.Errorf("unknown model in drain target %q: %w", target, err)
			}
		}
	}
	return nil
}

// DrainTarget marks a validated provider or model drained.
func (m *Manager) DrainTarget(target string, ttl time.Duration, reason, actor string) (router.DrainEntry, error) {
	ent, _, err := m.Drain(context.Background(), DrainRequest{Target: target, TTL: ttl, Reason: reason}, actor, "")
	return ent, err
}

// Drain validates and optionally applies a drain mutation with expected_version and dry_run support.
func (m *Manager) Drain(ctx context.Context, req DrainRequest, actor, claimedActor string) (_ router.DrainEntry, _ StateSnapshot, err error) {
	defer func() {
		m.noteRejected(err, actor, claimedActor, "drain_target", fmt.Sprintf("target=%s ttl=%s reason=%q", req.Target, req.TTL, req.Reason), req.DryRun)
	}()
	if req.TTL < 0 {
		return router.DrainEntry{}, StateSnapshot{}, fmt.Errorf("ttl must not be negative (got %s)", req.TTL)
	}
	// Validate target (and perform any needed catalog probe) outside both locks!
	if err := m.validateDrainTarget(ctx, req.Target); err != nil {
		return router.DrainEntry{}, StateSnapshot{}, err
	}

	if err := m.begin(ctx, req.ExpectedVersion); err != nil {
		return router.DrainEntry{}, StateSnapshot{}, err
	}
	defer m.end()

	ttl := req.TTL
	if ttl == 0 && m.baseCfg.ControlPlane.DefaultOverrideTTL.Duration > 0 {
		ttl = m.baseCfg.ControlPlane.DefaultOverrideTTL.Duration
	}
	ent := router.DrainEntry{Target: req.Target, Reason: req.Reason, CreatedAt: m.now()}
	if ttl > 0 {
		ent.ExpiresAt = ent.CreatedAt.Add(ttl)
	}
	detail := fmt.Sprintf("target=%s ttl=%s reason=%q", req.Target, ttl, req.Reason)

	if req.DryRun {
		m.noteLocked(actor, claimedActor, "drain_target", detail+" (dry-run valid)", true)
		return ent, m.stateLocked(), nil
	}
	if err := m.commitLocked(ctx, change{
		actor: actor, claimedActor: claimedActor, action: "drain_target", detail: detail,
		drainSave: &ent,
	}); err != nil {
		return router.DrainEntry{}, StateSnapshot{}, err
	}
	return ent, m.stateLocked(), nil
}

func (m *Manager) UndrainTarget(target, actor string) bool {
	removed, _, _ := m.Undrain(context.Background(), DrainRequest{Target: target}, actor, "")
	return removed
}

// Undrain removes a drain entry with optional expected_version CAS and dry_run support.
func (m *Manager) Undrain(ctx context.Context, req DrainRequest, actor, claimedActor string) (_ bool, _ StateSnapshot, err error) {
	defer func() {
		m.noteRejected(err, actor, claimedActor, "undrain_target", "target="+req.Target, req.DryRun)
	}()
	if err := m.begin(ctx, req.ExpectedVersion); err != nil {
		return false, StateSnapshot{}, err
	}
	defer m.end()

	if req.Target == "" {
		return false, StateSnapshot{}, fmt.Errorf("target is required")
	}
	if req.DryRun {
		m.noteLocked(actor, claimedActor, "undrain_target", fmt.Sprintf("target=%s (dry-run)", req.Target), true)
		return false, m.stateLocked(), nil
	}

	drained := slices.ContainsFunc(m.router.Breaker().ListDrains(), func(d router.DrainEntry) bool { return d.Target == req.Target })
	detail := fmt.Sprintf("target=%s removed=%v", req.Target, drained)
	if !drained {
		m.noteLocked(actor, claimedActor, "undrain_target", detail, false)
		return false, m.stateLocked(), nil
	}
	if err := m.commitLocked(ctx, change{
		actor: actor, claimedActor: claimedActor, action: "undrain_target", detail: detail,
		drainRemove: []string{req.Target},
	}); err != nil {
		return false, StateSnapshot{}, err
	}
	return true, m.stateLocked(), nil
}

// UpdateRouteRequest specifies an atomic, validated live mutation to a virtual model route.
// Unset fields preserve any existing override values (patch/merge semantics).
type UpdateRouteRequest struct {
	VirtualModel    string                  `json:"virtual_model"`
	ClassName       string                  `json:"class_name,omitempty"`
	Target          string                  `json:"target,omitempty"`
	Fallbacks       []config.FallbackTarget `json:"fallbacks,omitempty"`
	LocalFallback   *string                 `json:"local_fallback,omitempty"`
	ClearOverride   bool                    `json:"clear_override,omitempty"`
	TTL             string                  `json:"ttl,omitempty"`
	ExpectedVersion uint64                  `json:"expected_version,omitempty"`
	DryRun          bool                    `json:"dry_run,omitempty"`
}

// UpdateRoute validates and optionally applies a live route override with merge semantics,
// lock-free upstream catalog verification, CAS, TTL expiry, and full DAG validation.
func (m *Manager) UpdateRoute(ctx context.Context, req UpdateRouteRequest, actor, claimedActor string) (_ StateSnapshot, err error) {
	defer func() {
		m.noteRejected(err, actor, claimedActor, "update_route", fmt.Sprintf("vm=%s class=%s target=%s clear=%v", req.VirtualModel, req.ClassName, req.Target, req.ClearOverride), req.DryRun)
	}()
	if ctx == nil {
		ctx = context.Background()
	}
	if req.VirtualModel == "" {
		return StateSnapshot{}, fmt.Errorf("virtual_model is required")
	}

	var ttl time.Duration
	if req.TTL != "" {
		d, err := time.ParseDuration(req.TTL)
		if err != nil {
			return StateSnapshot{}, fmt.Errorf("invalid ttl %q: %w", req.TTL, err)
		}
		if d < 0 {
			return StateSnapshot{}, fmt.Errorf("ttl must not be negative (got %s)", d)
		}
		ttl = d
	} else if !req.ClearOverride && m.baseCfg.ControlPlane.DefaultOverrideTTL.Duration > 0 {
		ttl = m.baseCfg.ControlPlane.DefaultOverrideTTL.Duration
	}

	if !req.ClearOverride && req.Target == "" && req.Fallbacks == nil && req.LocalFallback == nil {
		return StateSnapshot{}, fmt.Errorf("at least one of target, fallbacks, local_fallback, or clear_override must be provided")
	}

	// check builds the next set from the current one and compiles it.
	check := func() (map[string]RouteOverride, string, *router.PreparedConfig, error) {
		next, key := m.computeNextOverridesLocked(req, ttl)
		prepared, err := m.prepare(next)
		return next, key, prepared, err
	}

	// Phase 1 (no upstream I/O): validate CAS, build candidate overrides & static DAG check.
	if err := m.begin(ctx, req.ExpectedVersion); err != nil {
		return StateSnapshot{}, err
	}
	next, key, prepared, err := check()
	m.end()
	if err != nil {
		return StateSnapshot{}, err
	}

	// Phase 2 (UNLOCKED): verify newly targeted real models against catalog / upstream /v1/models
	// honoring caller ctx cancellation so no other mutation ever blocks on slow upstreams!
	if !req.ClearOverride && m.catalog != nil {
		if err := m.verifyRouteTargets(ctx, prepared.Config(), next[key]); err != nil {
			return StateSnapshot{}, fmt.Errorf("catalog target verification failed: %w", err)
		}
	}

	// Phase 3: check again, since another write may have landed in the meantime, and commit.
	if err := m.begin(ctx, req.ExpectedVersion); err != nil {
		return StateSnapshot{}, err
	}
	defer m.end()
	next, _, prepared, err = check()
	if err != nil {
		return StateSnapshot{}, err
	}

	if req.DryRun {
		m.noteLocked(actor, claimedActor, "update_route", fmt.Sprintf("vm=%s class=%s target=%s clear=%v (dry-run valid)", req.VirtualModel, req.ClassName, req.Target, req.ClearOverride), true)
		return m.stateLocked(), nil
	}
	if err := m.commitLocked(ctx, change{
		actor: actor, claimedActor: claimedActor, action: "update_route",
		detail:    fmt.Sprintf("vm=%s class=%s target=%s fallbacks=%d clear=%v", req.VirtualModel, req.ClassName, req.Target, len(req.Fallbacks), req.ClearOverride),
		overrides: next, prepared: prepared,
	}); err != nil {
		return StateSnapshot{}, err
	}
	return m.stateLocked(), nil
}

func (m *Manager) computeNextOverridesLocked(req UpdateRouteRequest, ttl time.Duration) (map[string]RouteOverride, string) {
	nextOverrides := cloneOverrides(m.overrides.Load())
	key := req.VirtualModel + "#" + req.ClassName

	if req.ClearOverride {
		delete(nextOverrides, key)
		return nextOverrides, key
	}

	ov := nextOverrides[key]
	ov.VirtualModel = req.VirtualModel
	ov.ClassName = req.ClassName
	if req.Target != "" {
		ov.Target = req.Target
	}
	if req.Fallbacks != nil {
		ov.HasFallbacks = true
		ov.Fallbacks = append([]config.FallbackTarget(nil), req.Fallbacks...)
	}
	if req.LocalFallback != nil {
		v := *req.LocalFallback
		ov.LocalFallback = &v
	}
	now := m.now().UTC()
	ov.UpdatedAt = now
	if ttl > 0 {
		ov.ExpiresAt = now.Add(ttl)
	} else if req.TTL != "" {
		ov.ExpiresAt = time.Time{}
	}
	nextOverrides[key] = ov
	return nextOverrides, key
}

func (m *Manager) verifyRouteTargets(ctx context.Context, cfg *config.Config, ov RouteOverride) error {
	check := func(target string) error {
		if target == "" {
			return nil
		}
		ref, err := config.ParseModelRef(target)
		if err != nil {
			return err
		}
		if vp, isVP := cfg.VirtualProviders[ref.Provider]; isVP && vp != nil {
			if _, isVM := vp.Models[ref.Model]; isVM {
				return nil // virtual model already validated by config.Validate
			}
		}
		return m.catalog.VerifyOrDiscoverTarget(ctx, target)
	}
	if err := check(ov.Target); err != nil {
		return err
	}
	if ov.LocalFallback != nil {
		if err := check(*ov.LocalFallback); err != nil {
			return err
		}
	}
	for _, fb := range ov.Fallbacks {
		if err := check(fb.Target); err != nil {
			return err
		}
	}
	return nil
}

// RollbackRequest specifies an explicit rollback or startup-reset mutation with CAS & dry-run.
type RollbackRequest struct {
	ToVersion       uint64 `json:"to_version,omitempty"`
	ResetToStartup  bool   `json:"reset_to_startup,omitempty"`
	ClearDrains     bool   `json:"clear_drains,omitempty"`
	ExpectedVersion uint64 `json:"expected_version,omitempty"`
	DryRun          bool   `json:"dry_run,omitempty"`
}

// Rollback reverts live routing overrides to a prior version or explicitly resets to startup config.
func (m *Manager) Rollback(ctx context.Context, req RollbackRequest, actor, claimedActor string) (_ StateSnapshot, err error) {
	defer func() {
		m.noteRejected(err, actor, claimedActor, "rollback", fmt.Sprintf("to_version=%d reset=%v clear_drains=%v", req.ToVersion, req.ResetToStartup, req.ClearDrains), req.DryRun)
	}()
	if err := m.begin(ctx, req.ExpectedVersion); err != nil {
		return StateSnapshot{}, err
	}
	defer m.end()

	if req.ResetToStartup && req.ToVersion > 0 {
		return StateSnapshot{}, fmt.Errorf("specify either reset_to_startup=true or to_version>0, not both")
	}
	if !req.ResetToStartup && req.ToVersion == 0 {
		return StateSnapshot{}, fmt.Errorf("must specify to_version>0 or reset_to_startup=true")
	}

	var recorded map[string]RouteOverride
	if !req.ResetToStartup {
		found := false
		for _, h := range m.history {
			if h.Version == req.ToVersion {
				recorded = unexpired(h.Overrides, m.now())
				found = true
				break
			}
		}
		if !found {
			return StateSnapshot{}, fmt.Errorf("version %d not found in rollback history", req.ToVersion)
		}
	}

	// A version from before a restart may have overrides that do not fit today's config.
	targetOverrides, prepared, dropped, err := m.applicable(recorded)
	if err != nil {
		return StateSnapshot{}, fmt.Errorf("rollback: %w", err)
	}

	detail := fmt.Sprintf("to_version=%d reset=%v clear_drains=%v", req.ToVersion, req.ResetToStartup, req.ClearDrains)
	if len(dropped) > 0 {
		detail += " without " + describeDropped(dropped)
	}
	if req.DryRun {
		m.noteLocked(actor, claimedActor, "rollback", detail+" (dry-run valid)", true)
		return m.stateLocked(), nil
	}

	c := change{
		actor: actor, claimedActor: claimedActor, action: "rollback",
		detail:    fmt.Sprintf("%s -> new_version=%d", detail, m.version+1),
		overrides: targetOverrides, prepared: prepared,
	}
	if req.ClearDrains {
		for _, d := range m.router.Breaker().ListDrains() {
			c.drainRemove = append(c.drainRemove, d.Target)
		}
	}
	if err := m.commitLocked(ctx, c); err != nil {
		return StateSnapshot{}, err
	}
	return m.stateLocked(), nil
}

func (m *Manager) buildEffectiveConfig(overrides map[string]RouteOverride) (*config.Config, error) {
	cfg := m.baseCfg.Clone()

	for _, ov := range overrides {
		ref, err := config.ParseModelRef(ov.VirtualModel)
		if err != nil {
			return nil, err
		}
		vp, ok := cfg.VirtualProviders[ref.Provider]
		if !ok || vp == nil {
			return nil, fmt.Errorf("%w: virtual provider %q", ErrNotFound, ref.Provider)
		}
		vm, ok := vp.Models[ref.Model]
		if !ok || vm == nil {
			return nil, fmt.Errorf("%w: virtual model %q", ErrNotFound, ov.VirtualModel)
		}

		var targetRoute *config.RouteSpec
		switch {
		case vm.Type == "simple" && ov.ClassName == "":
			targetRoute = vm.Route
		case vm.Type == "complex" && ov.ClassName == "catch_all":
			targetRoute = vm.CatchAll
		case vm.Type == "complex" && ov.ClassName == "classifier":
			targetRoute = vm.Classifier
		case vm.Type == "complex":
			for i := range vm.Classes {
				if vm.Classes[i].Name == ov.ClassName {
					targetRoute = vm.Classes[i].Route
					break
				}
			}
		}
		if targetRoute == nil {
			return nil, fmt.Errorf("%w: %s (class=%q)", ErrNotFound, ov.VirtualModel, ov.ClassName)
		}
		if ov.Target != "" {
			targetRoute.Target = ov.Target
		}
		if ov.HasFallbacks {
			targetRoute.Fallbacks = append([]config.FallbackTarget(nil), ov.Fallbacks...)
		}
		if ov.LocalFallback != nil {
			targetRoute.LocalFallback = *ov.LocalFallback
		}
	}

	return cfg, nil
}

func (m *Manager) stateLocked() StateSnapshot {
	current := m.overrides.Load()
	ov := make([]RouteOverride, 0, len(current))
	now := m.now()
	for _, o := range current {
		if expired(o, now) && !m.expiryBlocked {
			continue // the timer is about to remove it
		}
		ov = append(ov, o)
	}
	sessions := 0
	if m.router.Sessions() != nil {
		sessions = m.router.Sessions().Approx()
	}
	return StateSnapshot{
		Version:        m.version,
		ActiveSessions: sessions,
		Drains:         m.router.Breaker().ListDrains(),
		Breakers:       m.router.Breaker().Snapshot(),
		Overrides:      ov,
	}
}
