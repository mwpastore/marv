package control

import (
	"bytes"
	"context"
	"errors"
	"time"

	"github.com/mwpastore/marv/internal/probe"
)

// ErrProbeBusy is returned while another capability probe is running.
var ErrProbeBusy = errors.New("a capability probe is already running")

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
// tokens; a second gets ErrProbeBusy.
func (m *Manager) ProbeCapabilities(ctx context.Context, model string, timeout time.Duration, actor, claimedActor string) (*ProbeResult, error) {
	if !m.probing.TryLock() {
		return nil, ErrProbeBusy
	}
	defer m.probing.Unlock()

	p := probe.New(m.baseCfg, m.catalog, timeout)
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
	return &ProbeResult{Report: r, YAML: buf.String()}, nil
}
