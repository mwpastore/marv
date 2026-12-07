package control

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"time"

	"github.com/mwpastore/marv/internal/probe"
)

var (
	// ErrProbeBusy is returned while another capability probe is running.
	ErrProbeBusy = errors.New("a capability probe is already running")
	// ErrProbeFailed is returned, with the result, for a probe that ran but could
	// not finish: an unhealthy model, a failed baseline or an interrupted run.
	ErrProbeFailed = errors.New("capability probe failed")
)

// MaxProbeTimeout caps the per-request timeout a caller may ask for: one probe
// holds the only probe slot, and a stalled upstream would hold it that long per request.
const MaxProbeTimeout = 10 * time.Minute

// ParseProbeTimeout reads a caller's per-request timeout; empty means the default.
func ParseProbeTimeout(raw string) (time.Duration, error) {
	if raw == "" {
		return 0, nil
	}
	d, err := time.ParseDuration(raw)
	if err != nil || d <= 0 || d > MaxProbeTimeout {
		return 0, fmt.Errorf("invalid timeout %q: want a duration up to %s", raw, MaxProbeTimeout)
	}
	return d, nil
}

// ProbeResult is one model's probe report and the config fragment it suggests.
type ProbeResult struct {
	Report *probe.Report `json:"report"`
	// YAML is the providers: fragment to paste into the config; empty when the
	// probe suggests nothing.
	YAML string `json:"yaml,omitempty"`
}

// ProbeCapabilities sends capability probes to one model's server and reports the
// overrides they support. It changes nothing: the result is for the config. One
// probe runs at a time, because each takes server slots for minutes and spends
// tokens; a second gets ErrProbeBusy. A probe that ran but could not finish
// returns its result together with ErrProbeFailed.
func (m *Manager) ProbeCapabilities(ctx context.Context, model string, timeout time.Duration, actor, claimedActor string) (*ProbeResult, error) {
	if timeout < 0 || timeout > MaxProbeTimeout {
		return nil, fmt.Errorf("invalid timeout %s: want up to %s", timeout, MaxProbeTimeout)
	}
	if !m.probing.TryLock() {
		return nil, ErrProbeBusy
	}
	defer m.probing.Unlock()

	p := probe.New(m.baseCfg, m.catalog, timeout)
	defer p.Close()
	targets, err := p.Targets([]string{model})
	if err != nil {
		return nil, err
	}
	// Audited before it runs: it spends tokens whether or not it finishes.
	m.mu.Lock()
	m.appendAuditLocked(actor, claimedActor, "probe_capabilities", model, false)
	m.mu.Unlock()

	r := p.Probe(ctx, targets[0])
	var buf bytes.Buffer
	if err := probe.WriteYAML(&buf, []*probe.Report{r}, m.now()); err != nil {
		return nil, err
	}
	res := &ProbeResult{Report: r, YAML: buf.String()}
	if r.Error != "" {
		return res, fmt.Errorf("%w: %s", ErrProbeFailed, r.Error)
	}
	return res, nil
}
