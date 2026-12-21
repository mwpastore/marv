package config

import "fmt"

// Context-management emulation modes (ContextManagementCfg.Mode), the
// per-route opt-in for marv's tool-result clearing emulation (WI-16).
//
// The recommended default is off everywhere, including providers with native
// support, where the feature is the client's to ask for: the original
// "default on for local routes, there is no cache to lose" reasoning is false
// (every engine caches) and a stateless re-clear banks no saving on a warm
// cache anywhere, so off is the safe value while the owner's call on the
// reopened default is pending (design section 10).
const (
	ContextManagementModeOff   = "off"
	ContextManagementModeAllow = "allow"
	ContextManagementModeOn    = "on"
)

// Context-management economics columns (ContextEmulateDefaults.Column). The
// two columns are ECONOMICS, not cache presence: every engine caches (llama.cpp
// cache_prompt on by default, vLLM prefix caching on by default since V1,
// Ollama returning prompt_eval_cached_count), so the axis is what a cache
// refill costs and who is billed — a managed refill is billed input tokens, a
// local one is GPU seconds nobody invoices. Do not "simplify" the table back
// to one column.
const (
	ContextColumnManaged = "managed"
	ContextColumnLocal   = "local"
)

// ContextManagementCfg is the per-route opt-in surface for tool-result
// clearing emulation, settable on a provider, a provider model override, a
// virtual model and a virtual-model class (most specific wins). Mode gates
// emulation only, never carry: a route at off still carries whatever the
// resolved context_editing capability names.
type ContextManagementCfg struct {
	// Mode is off | allow | on. Off (the default when unset) never emulates.
	// Allow emulates only when the client asked (its own context_management
	// field, or the `:clear-stale` modifier). On emulates even when the client
	// sent no context_management at all, as though a default clear_tool_uses
	// ask had been made.
	Mode     string                  `yaml:"mode"`
	Defaults *ContextEmulateDefaults `yaml:"defaults,omitempty"`
}

// ContextEmulateDefaults overrides the economics column per route. Every
// field is optional: unset fields take the column default from
// contextColumnDefaults. The thresholds came from a public measurement at a
// 128k budget with small run counts, so they ship as a starting point; the
// decision record's cleared_input_tokens and the engine cache counters
// (llama.cpp timings.cache_n, Ollama prompt_eval_cached_count, vLLM
// usage.prompt_tokens_details.cached_tokens) are what retunes them.
type ContextEmulateDefaults struct {
	// Column picks the economics column outright; empty derives it from the
	// provider's local flag (local routes get the local column). A cloud route
	// behind a fronting cache, or a local route running llama.cpp with
	// --cache-reuse, changes the arithmetic and overrides per route.
	Column string `yaml:"column,omitempty"`
	// KeepRecent is how many of the newest completed tool results survive a
	// sweep (Anthropic's default is roughly how much tool history an agent
	// re-reads; a route-tunable, not a truth).
	KeepRecent *int `yaml:"keep_recent,omitempty"`
	// TargetPct is the fraction of the context window a sweep clears down to.
	TargetPct *int `yaml:"target_pct,omitempty"`
	// GatePct is the managed column's firing gate: a sweep runs only when the
	// estimated context is at least this fraction of the window. Nil in the
	// local column, which has no gate.
	GatePct *int `yaml:"gate_pct,omitempty"`
	// FloorPct is the managed column's minimum gain per sweep, as a fraction
	// of the window: a sweep is skipped when it would free less.
	FloorPct *int `yaml:"floor_pct,omitempty"`
	// FloorTokens is the local column's minimum gain per sweep in tokens.
	FloorTokens *int `yaml:"floor_tokens,omitempty"`
}

// contextColumnDefaults is the design's two-column table (design section 6):
// managed routes gate on 85% of the window, clear down to ~35%, keep the
// newest 3 results and skip a sweep that frees < 12% of the window; local
// routes have no gate, clear down to ~40%, keep 3 and skip under 2,000
// freed tokens.
func contextColumnDefaults(column string) ContextEmulateDefaults {
	if column == ContextColumnLocal {
		return ContextEmulateDefaults{
			TargetPct:   intPtr(40),
			KeepRecent:  intPtr(3),
			FloorTokens: intPtr(2000),
		}
	}
	return ContextEmulateDefaults{
		TargetPct:  intPtr(35),
		KeepRecent: intPtr(3),
		GatePct:    intPtr(85),
		FloorPct:   intPtr(12),
	}
}

// MergeContextManagement returns a new ContextManagementCfg where non-nil
// fields in override take precedence over base; either side may be nil. Mode
// takes the override's value when the override states one (empty is not a
// statement); Defaults merge field by field.
func MergeContextManagement(base, override *ContextManagementCfg) *ContextManagementCfg {
	if base == nil {
		return cloneContextManagementCfg(override)
	}
	if override == nil {
		return cloneContextManagementCfg(base)
	}
	out := &ContextManagementCfg{Mode: base.Mode, Defaults: cloneContextEmulateDefaults(base.Defaults)}
	if override.Mode != "" {
		out.Mode = override.Mode
	}
	if override.Defaults != nil {
		if out.Defaults == nil {
			out.Defaults = cloneContextEmulateDefaults(override.Defaults)
		} else {
			d := override.Defaults
			if d.Column != "" {
				out.Defaults.Column = d.Column
			}
			if d.KeepRecent != nil {
				out.Defaults.KeepRecent = intPtr(*d.KeepRecent)
			}
			if d.TargetPct != nil {
				out.Defaults.TargetPct = intPtr(*d.TargetPct)
			}
			if d.GatePct != nil {
				out.Defaults.GatePct = intPtr(*d.GatePct)
			}
			if d.FloorPct != nil {
				out.Defaults.FloorPct = intPtr(*d.FloorPct)
			}
			if d.FloorTokens != nil {
				out.Defaults.FloorTokens = intPtr(*d.FloorTokens)
			}
		}
	}
	return out
}

func cloneContextManagementCfg(c *ContextManagementCfg) *ContextManagementCfg {
	if c == nil {
		return nil
	}
	out := &ContextManagementCfg{Mode: c.Mode}
	out.Defaults = cloneContextEmulateDefaults(c.Defaults)
	return out
}

func cloneContextEmulateDefaults(d *ContextEmulateDefaults) *ContextEmulateDefaults {
	if d == nil {
		return nil
	}
	out := *d
	if d.KeepRecent != nil {
		out.KeepRecent = intPtr(*d.KeepRecent)
	}
	if d.TargetPct != nil {
		out.TargetPct = intPtr(*d.TargetPct)
	}
	if d.GatePct != nil {
		out.GatePct = intPtr(*d.GatePct)
	}
	if d.FloorPct != nil {
		out.FloorPct = intPtr(*d.FloorPct)
	}
	if d.FloorTokens != nil {
		out.FloorTokens = intPtr(*d.FloorTokens)
	}
	return &out
}

func intPtr(n int) *int { return &n }

// ResolvedContextManagement is the fully resolved per-route emulation config:
// a normalized mode plus every economics field filled from the column
// defaults, with the client `:clear-stale` ratchet already applied.
type ResolvedContextManagement struct {
	Mode        string
	Column      string
	KeepRecent  int
	TargetPct   int
	GatePct     int // 0 means no gate (the local column)
	FloorPct    int
	FloorTokens int
}

// ResolveContextManagement resolves a merged route config against its
// provider's economics column and the client `:clear-stale` ratchet: the
// modifier may move allow → on and can never move off → on (the operator's
// route setting is always at least as strict as its clients; the shape is the
// one-way ratchet force_local_only uses, per key, at the request level). An
// unset or unknown mode resolves to off, the safe default.
func ResolveContextManagement(cfg *ContextManagementCfg, providerLocal bool, clearStale bool) ResolvedContextManagement {
	mode := ContextManagementModeOff
	var d *ContextEmulateDefaults
	if cfg != nil {
		switch cfg.Mode {
		case ContextManagementModeAllow, ContextManagementModeOn:
			mode = cfg.Mode
		}
		d = cfg.Defaults
	}
	if clearStale && mode == ContextManagementModeAllow {
		mode = ContextManagementModeOn
	}
	column := ContextColumnManaged
	if d != nil && d.Column != "" {
		column = d.Column
	} else if providerLocal {
		column = ContextColumnLocal
	}
	defaults := contextColumnDefaults(column)
	r := ResolvedContextManagement{
		Mode:       mode,
		Column:     column,
		KeepRecent: *defaults.KeepRecent,
		TargetPct:  *defaults.TargetPct,
	}
	if defaults.GatePct != nil {
		r.GatePct = *defaults.GatePct
	}
	if defaults.FloorPct != nil {
		r.FloorPct = *defaults.FloorPct
	}
	if defaults.FloorTokens != nil {
		r.FloorTokens = *defaults.FloorTokens
	}
	if d != nil {
		if d.KeepRecent != nil {
			r.KeepRecent = *d.KeepRecent
		}
		if d.TargetPct != nil {
			r.TargetPct = *d.TargetPct
		}
		if d.GatePct != nil {
			r.GatePct = *d.GatePct
		}
		if d.FloorPct != nil {
			r.FloorPct = *d.FloorPct
		}
		if d.FloorTokens != nil {
			r.FloorTokens = *d.FloorTokens
		}
	}
	return r
}

// EmulationPermitted reports whether the resolved mode permits emulation for
// this request: on always, allow only when the client asked (the caller
// decides that from the body and the modifier; the router resolves the
// modifier into the mode via the ratchet, so allow-with-ask arrives here as
// either mode).
func (r ResolvedContextManagement) EmulationPermitted(clientAsked bool) bool {
	switch r.Mode {
	case ContextManagementModeOn:
		return true
	case ContextManagementModeAllow:
		return clientAsked
	default:
		return false
	}
}

// ValidateContextManagement checks a route's context_management section: the
// mode is one of off | allow | on and the economics overrides are in range.
func ValidateContextManagement(path string, c *ContextManagementCfg) []error {
	if c == nil {
		return nil
	}
	var errs []error
	if c.Mode != "" && c.Mode != ContextManagementModeOff && c.Mode != ContextManagementModeAllow && c.Mode != ContextManagementModeOn {
		errs = append(errs, fmt.Errorf("%s: context_management.mode must be off, allow or on, got %q", path, c.Mode))
	}
	d := c.Defaults
	if d == nil {
		return errs
	}
	if d.Column != "" && d.Column != ContextColumnManaged && d.Column != ContextColumnLocal {
		errs = append(errs, fmt.Errorf("%s: context_management.defaults.column must be managed or local, got %q", path, d.Column))
	}
	pct := func(name string, v *int) {
		if v != nil && (*v < 0 || *v > 100) {
			errs = append(errs, fmt.Errorf("%s: context_management.defaults.%s must be 0-100, got %d", path, name, *v))
		}
	}
	pct("target_pct", d.TargetPct)
	pct("gate_pct", d.GatePct)
	pct("floor_pct", d.FloorPct)
	if d.KeepRecent != nil && *d.KeepRecent < 0 {
		errs = append(errs, fmt.Errorf("%s: context_management.defaults.keep_recent must not be negative, got %d", path, *d.KeepRecent))
	}
	if d.FloorTokens != nil && *d.FloorTokens < 0 {
		errs = append(errs, fmt.Errorf("%s: context_management.defaults.floor_tokens must not be negative, got %d", path, *d.FloorTokens))
	}
	return errs
}
