package config

import (
	"bytes"
	"errors"
	"fmt"
	"io"
	"net/url"
	"os"
	"regexp"
	"slices"
	"strings"
	"time"

	"go.yaml.in/yaml/v4"
)

// envVarPattern matches `${env.NAME}`, and `$${env.NAME}`: the doubled dollar is the
// escape, which yields the literal text `${env.NAME}` without looking NAME up (for prose
// that mentions the syntax, such as a classifier example).
var envVarPattern = regexp.MustCompile(`\$?\$\{env\.([A-Za-z_][A-Za-z0-9_]*)\}`)

// LoadOptions customizes config loading (primarily for tests & dry-run linting).
type LoadOptions struct {
	LookupEnv       func(string) (string, bool)
	AllowMissingEnv bool
}

// LoadFile reads, expands `${env.VAR}` (`$${env.VAR}` escapes it), decodes, applies defaults, and validates a YAML config file.
func LoadFile(path string, opts LoadOptions) (*Config, error) {
	return LoadFiles([]string{path}, opts)
}

// LoadFiles loads one config made of several YAML files merged in order; see
// mergeSources for the rules. One path behaves exactly like LoadFile.
func LoadFiles(paths []string, opts LoadOptions) (*Config, error) {
	if len(paths) == 0 {
		return nil, errors.New("no config file given")
	}
	srcs := make([]source, 0, len(paths))
	for _, path := range paths {
		data, err := os.ReadFile(path)
		if err != nil {
			return nil, fmt.Errorf("read config %q: %w", path, err)
		}
		srcs = append(srcs, source{name: path, data: data})
	}
	return load(srcs, opts)
}

// Load parses YAML bytes, expands `${env.VAR}` in scalar nodes, applies defaults, and validates.
func Load(data []byte, opts LoadOptions) (*Config, error) {
	return load([]source{{data: data}}, opts)
}

// source is one config file: its name (empty for bytes given directly) and contents.
type source struct {
	name string
	data []byte
}

// errorf prefixes an error with the file it came from, when there is a name to give.
func (s source) errorf(err error) error {
	if s.name == "" {
		return err
	}
	return fmt.Errorf("config %q: %w", s.name, err)
}

func load(srcs []source, opts LoadOptions) (*Config, error) {
	lookup := opts.LookupEnv
	if lookup == nil {
		lookup = os.LookupEnv
	}

	usedPlaceholder := false
	docs := make([]*yaml.Node, len(srcs))
	for i, src := range srcs {
		doc, err := parseSource(src.data, lookup, opts.AllowMissingEnv, &usedPlaceholder)
		if err != nil {
			return nil, src.errorf(err)
		}
		docs[i] = doc
	}

	var cfg Config
	if len(srcs) == 1 {
		if err := decodeStrict(docs[0], &cfg); err != nil {
			return nil, srcs[0].errorf(err)
		}
	} else {
		merged, err := mergeSources(srcs, docs)
		if err != nil {
			return nil, err
		}
		if err := decodeStrict(merged, &cfg); err != nil {
			return nil, fmt.Errorf("merged config: %w", err)
		}
	}
	cfg.HasPlaceholderEnv = usedPlaceholder

	applyDefaults(&cfg)

	if err := Validate(&cfg); err != nil {
		return nil, err
	}

	return &cfg, nil
}

// parseSource parses one file and expands its `${env.NAME}` references.
func parseSource(data []byte, lookup func(string) (string, bool), allowMissing bool, usedPlaceholder *bool) (*yaml.Node, error) {
	var doc yaml.Node
	if err := yaml.Unmarshal(data, &doc); err != nil {
		return nil, fmt.Errorf("parse yaml: %w", err)
	}
	if err := expandEnvNodes(&doc, lookup, allowMissing, usedPlaceholder); err != nil {
		return nil, err
	}
	return &doc, nil
}

// decodeStrict decodes a node tree into cfg, rejecting unknown fields. An empty
// document leaves cfg unchanged.
func decodeStrict(doc *yaml.Node, cfg *Config) error {
	if doc == nil || doc.Kind == 0 {
		return nil
	}
	var buf bytes.Buffer
	enc := yaml.NewEncoder(&buf)
	if err := enc.Encode(doc); err != nil {
		return fmt.Errorf("re-encode expanded yaml: %w", err)
	}
	if err := enc.Close(); err != nil {
		return fmt.Errorf("close yaml encoder: %w", err)
	}
	dec := yaml.NewDecoder(&buf)
	dec.KnownFields(true)
	if err := dec.Decode(cfg); err != nil && !errors.Is(err, io.EOF) {
		return fmt.Errorf("decode config: %w", err)
	}
	return nil
}

func expandEnvNodes(node *yaml.Node, lookup func(string) (string, bool), allowMissing bool, usedPlaceholder *bool) error {
	if node == nil {
		return nil
	}
	if node.Kind == yaml.ScalarNode && strings.Contains(node.Value, "${env.") {
		var missing []string
		expanded := envVarPattern.ReplaceAllStringFunc(node.Value, func(match string) string {
			if strings.HasPrefix(match, "$$") {
				return match[1:] // escaped: keep the literal `${env.NAME}`
			}
			sub := envVarPattern.FindStringSubmatch(match)
			name := sub[1]
			val, ok := lookup(name)
			if !ok || val == "" {
				if allowMissing {
					*usedPlaceholder = true
					return "placeholder-" + name
				}
				missing = append(missing, name)
				return match
			}
			return val
		})
		if len(missing) > 0 {
			return fmt.Errorf("line %d: missing or empty required environment variable(s): %s", node.Line, strings.Join(missing, ", "))
		}
		node.Value = expanded
	}
	for _, child := range node.Content {
		if err := expandEnvNodes(child, lookup, allowMissing, usedPlaceholder); err != nil {
			return err
		}
	}
	return nil
}

func applyDefaults(cfg *Config) {
	if cfg.Server.Listen == "" {
		cfg.Server.Listen = ":8080"
	}
	if cfg.Server.AdminListen == "" {
		cfg.Server.AdminListen = "127.0.0.1:9090"
	}
	if cfg.Server.MaxNestingDepth == 0 {
		cfg.Server.MaxNestingDepth = 3
	}
	if cfg.Server.ResponseModelMode == "" {
		cfg.Server.ResponseModelMode = "requested"
	}
	if cfg.Server.Timeouts.Dial.Duration == 0 {
		cfg.Server.Timeouts.Dial.Duration = 5 * time.Second
	}
	if cfg.Server.Timeouts.TTFT.Duration == 0 {
		cfg.Server.Timeouts.TTFT.Duration = 30 * time.Second
	}
	if cfg.Server.Timeouts.TTFTPer1kTokens.Duration == 0 {
		cfg.Server.Timeouts.TTFTPer1kTokens.Duration = 500 * time.Millisecond
	}
	if cfg.Server.Timeouts.NonStream.Duration == 0 {
		cfg.Server.Timeouts.NonStream.Duration = 10 * time.Minute
	}
	if cfg.Server.Timeouts.StreamIdle.Duration == 0 {
		cfg.Server.Timeouts.StreamIdle.Duration = 60 * time.Second
	}
	if cfg.Server.Timeouts.Classifier.Duration == 0 {
		cfg.Server.Timeouts.Classifier.Duration = 2 * time.Second
	}
	if cfg.Server.Timeouts.HealthCheck.Duration == 0 {
		cfg.Server.Timeouts.HealthCheck.Duration = 3 * time.Second
	}

	if cfg.Telemetry.LogLevel == "" {
		cfg.Telemetry.LogLevel = "info"
	}
	if cfg.Telemetry.RingBufferMaxBytes == 0 {
		cfg.Telemetry.RingBufferMaxBytes = 64 * 1024 * 1024 // 64 MiB
	}
	if cfg.Telemetry.DebugBodyMaxBytes == 0 {
		cfg.Telemetry.DebugBodyMaxBytes = 64 * 1024 // 64 KiB
	}
	if cfg.Telemetry.Prometheus.Path == "" {
		cfg.Telemetry.Prometheus.Path = "/metrics"
	}
	if cfg.Telemetry.OTLP.ServiceName == "" {
		cfg.Telemetry.OTLP.ServiceName = "marv"
	}

	if cfg.Dashboard.SessionTTL.Duration == 0 {
		cfg.Dashboard.SessionTTL.Duration = 12 * time.Hour
	}

	if cfg.Sessions.TTL.Duration == 0 {
		cfg.Sessions.TTL.Duration = 45 * time.Minute
	}
	if cfg.Sessions.MaxEntries == 0 {
		cfg.Sessions.MaxEntries = 10000
	}
	if cfg.ResponsesState.TTL.Duration == 0 {
		cfg.ResponsesState.TTL.Duration = 30 * 24 * time.Hour
	}
	if cfg.ResponsesState.MaxEntries == 0 {
		cfg.ResponsesState.MaxEntries = 50000
	}
	if cfg.Sessions.EscalationPolicy == "" {
		cfg.Sessions.EscalationPolicy = "high_water_mark"
	}

	for id, p := range cfg.Providers {
		if p == nil {
			continue
		}
		// Canonicalise endpoint engine and dialect declarations so later comparisons are exact:
		// names are trimmed and lower-cased, and per-dialect URLs get the same normalisation as base_url.
		p.Endpoint.Engine = normalizeDialectName(p.Endpoint.Engine)
		// Legacy engine spelling: "llamacpp" is accepted for backwards compatibility
		// but canonicalizes to "llama.cpp" so every later comparison sees one value.
		if p.Endpoint.Engine == EngineLlamaCppLegacy {
			p.Endpoint.Engine = EngineLlamaCpp
		}
		for i, d := range p.Endpoint.Dialects {
			p.Endpoint.Dialects[i] = normalizeDialectName(d)
		}
		p.Endpoint.DialectBaseURLs = normalizeDialectMap(p.Endpoint.DialectBaseURLs, NormalizeBaseURL)
		p.Endpoint.DialectAuth = normalizeDialectMap(p.Endpoint.DialectAuth, normalizeDialectName)
		def := providerDefaults[id]
		if p.Endpoint.Dialects == nil {
			switch {
			case len(def.dialects) > 0:
				p.Endpoint.Dialects = append([]string(nil), def.dialects...)
			case p.Endpoint.Engine == EngineOllaya:
				p.Endpoint.Dialects = []string{DialectTypeSafe}
			default:
				p.Endpoint.Dialects = []string{"openai"}
			}
		}
		if p.Endpoint.BaseURL == "" {
			p.Endpoint.BaseURL = def.baseURL
		}
		p.Endpoint.BaseURL = NormalizeBaseURL(p.Endpoint.BaseURL)
		// Name-defaulted per-dialect bases (DeepSeek's /anthropic prefix). Injection happens
		// only while the provider is still at the cloud endpoint the name describes: an
		// operator entry for the dialect wins, the dialect must be in the effective dialects
		// list, and the effective normalized base_url must equal the name's default — an
		// operator who points base_url at their own gateway keeps every dialect on that
		// gateway. This runs after dialect and base_url normalization so all comparisons
		// see canonical values; the default itself is normalized here too, so a table
		// entry written with a trailing /v1 cannot silently disable the injection.
		if def.dialectBaseURLs != nil && p.Endpoint.BaseURL == NormalizeBaseURL(def.baseURL) {
			for dialect, u := range def.dialectBaseURLs {
				if _, ok := p.Endpoint.DialectBaseURLs[dialect]; ok {
					continue // operator value wins
				}
				if !p.Speaks(dialect) {
					continue // operator narrowed dialects; do not inject
				}
				if p.Endpoint.DialectBaseURLs == nil {
					p.Endpoint.DialectBaseURLs = make(map[string]string, len(def.dialectBaseURLs))
				}
				p.Endpoint.DialectBaseURLs[dialect] = NormalizeBaseURL(u)
			}
		}
		// The Gemini API needs engine-specific handling under any provider name, so the
		// engine follows the host unless one is declared.
		if p.Endpoint.Engine == "" {
			if u, err := url.Parse(p.Endpoint.BaseURL); err == nil && strings.EqualFold(u.Hostname(), GeminiAPIHost) {
				p.Endpoint.Engine = EngineGemini
			}
		}
		if p.DiscoverInterval.Duration == 0 {
			p.DiscoverInterval.Duration = 30 * time.Second
		}
		// Name-defaulted context_editing (issue #152): the provider named
		// anthropic serves all three strategies natively. Injected only while
		// the operator left context_editing unstated — a stated value, including
		// a stated-empty list (a gateway that strips compact, say), wins — and
		// runtime discovery and per-model config still outrank it. The clone
		// keeps the injected slice from aliasing the shared providerDefaults
		// table.
		if def.defaultContextEditing != nil && (p.DefaultCapabilities == nil || p.DefaultCapabilities.ContextEditing == nil) {
			if p.DefaultCapabilities == nil {
				p.DefaultCapabilities = &Capabilities{}
			}
			v := slices.Clone(def.defaultContextEditing)
			p.DefaultCapabilities.ContextEditing = &v
		}
	}

	for i := range cfg.Routing.Rules {
		if !cfg.Routing.Rules[i].Scope.explicit && len(cfg.Routing.Rules[i].Scope.Keys) == 0 {
			cfg.Routing.Rules[i].Scope.All = true
		}
	}
}

func normalizeDialectName(s string) string {
	return strings.ToLower(strings.TrimSpace(s))
}

// normalizeDialectMap canonicalises the keys of a per-dialect map and applies
// normValue to each value. A nil map stays nil.
func normalizeDialectMap(in map[string]string, normValue func(string) string) map[string]string {
	if in == nil {
		return nil
	}
	out := make(map[string]string, len(in))
	for k, v := range in {
		out[normalizeDialectName(k)] = normValue(v)
	}
	return out
}

// NormalizeBaseURL trims trailing slashes and a single trailing "/v1" segment so
// both "https://api.openai.com" and "https://api.openai.com/v1" (or
// "https://openrouter.ai/api/v1") append "/v1/..." without producing "/v1/v1/...".
// Only the path is examined; a URL that fails to parse is left otherwise
// untouched apart from trailing-slash trimming (validation reports the
// malformed URL separately).
func NormalizeBaseURL(raw string) string {
	u := strings.TrimRight(strings.TrimSpace(raw), "/")
	if u == "" {
		return u
	}
	parsed, err := url.Parse(u)
	if err != nil {
		return u
	}
	p := parsed.Path
	if !strings.HasSuffix(p, "/v1") {
		return strings.TrimRight(parsed.String(), "/")
	}
	segs := strings.Split(strings.Trim(p, "/"), "/")
	// Trim only when something remains before the "/v1"; a base that is just
	// "https://host/v1" collapses to the host, since marv appends "/v1/..."
	// itself. "https://api.groq.com/openai/v1" therefore normalizes to
	// "https://api.groq.com/openai", which is where Groq's OpenAI-compatible
	// API lives (/openai/v1/...).
	if len(segs) >= 2 {
		segs = segs[:len(segs)-1]
	} else {
		segs = nil
	}
	// Keep the path rooted explicitly rather than relying on URL.String()
	// re-inserting the leading slash for hosts (it does not for hostless URLs,
	// which validation rejects anyway; the rooted form only changes the value
	// echoed in that rejection). An empty segment list stays an empty path: a
	// rooted "/" would render as "https://host/?x=1" when a query follows,
	// which TrimRight cannot fix.
	if len(segs) > 0 {
		parsed.Path = "/" + strings.Join(segs, "/")
	} else {
		parsed.Path = ""
	}
	return strings.TrimRight(parsed.String(), "/")
}

// UnimplementedWarnings reports configured sections that are parsed by the v2
// schema but not yet active in this build, so operators are warned at startup.
// Nothing qualifies at present: OTLP export and sessions.escalation_policy
// 'reclassify_on_trigger' are both implemented. The hook stays for the next one.
func (c *Config) UnimplementedWarnings() []string {
	var warnings []string
	return warnings
}
