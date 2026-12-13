package catalog

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/url"
	"strings"

	"github.com/mwpastore/marv/internal/config"
)

// Cerebras public model-metadata merge (issue #114).
//
// Cerebras publishes an UNAUTHENTICATED model-metadata endpoint at
// /public/v1/models on its API host (live-probed 2026-12-13) that states
// per-model capability booleans and token limits, while the authenticated
// /v1/models list is bare ({id, object, created, owned_by}). When a
// provider's normalized base_url is on config.CerebrasAPIHost, marv reads
// the public endpoint after the main list succeeds and fills whatever the
// main list leaves unstated. A Cerebras reached through a gateway does not
// get the merge: the gateway does not serve the public path.
//
// Two rules govern the request itself: it is HOST-keyed (name-independent,
// no engine value, no config knob), and it NEVER carries the provider key
// or any auth header — the endpoint is public, and forwarding a key would
// leak it to a surface that does not need it.

// cerebrasPublicModelsPath is the fixed path of the public metadata endpoint,
// appended to the scheme+host of the provider's base_url.
const cerebrasPublicModelsPath = "/public/v1/models"

// cerebrasPublicModelsURL derives the public endpoint URL from a base URL
// whose host is config.CerebrasAPIHost, or returns ok=false for any other
// host (or an unparseable base URL). The path of the base URL is ignored:
// the public endpoint lives at the host root.
func cerebrasPublicModelsURL(baseURL string) (string, bool) {
	u, err := url.Parse(baseURL)
	if err != nil || u.Scheme == "" || !strings.EqualFold(u.Hostname(), config.CerebrasAPIHost) {
		return "", false
	}
	return u.Scheme + "://" + u.Host + cerebrasPublicModelsPath, true
}

// cerebrasPublicEntry is one entry of the public model list, limited to the
// fields marv maps. Members stay raw so a malformed one degrades that field
// only, never the entry. Deliberately UNREAD (issue #114): streaming,
// tool_choice, parallel_tool_calls, response_format (no marv capability
// field), json_mode (spec.md deliberately does not treat OpenAI JSON mode as
// a structured-output signal — it guarantees valid JSON, not schema
// adherence — and Cerebras's meaning for the flag is unverified, so a stated
// true must not authoritatively permit strict-schema requests; unmapped is
// fail-open-neutral), supported_parameters (Cerebras publishes it as a
// boolean OBJECT, a different shape from OpenRouter's array, and
// presence-only semantics would under-state), deprecated and preview (could
// later map to status annotations; possible follow-up, out of scope),
// quantization (not a marv concept), pricing, and
// limits.requests_per_minute / limits.tokens_per_minute (rate limits: no
// marv capability field, and folding them in would conflict with health
// handling).
type cerebrasPublicEntry struct {
	ID           string          `json:"id"`
	Capabilities json.RawMessage `json:"capabilities"`
	Limits       json.RawMessage `json:"limits"`
}

// cerebrasCapabilitiesWire mirrors the subset of Cerebras's capabilities
// object marv maps: PLAIN stated booleans (both directions map, like
// Mistral's — a stated false is vendor knowledge), decoded through their own
// wire so no other vendor's capabilities shape can cross-map.
type cerebrasCapabilitiesWire struct {
	Vision            json.RawMessage `json:"vision"`
	FunctionCalling   json.RawMessage `json:"function_calling"`
	Tools             json.RawMessage `json:"tools"`
	StructuredOutputs json.RawMessage `json:"structured_outputs"`
	Reasoning         json.RawMessage `json:"reasoning"`
}

// cerebrasLimitsWire mirrors the subset of Cerebras's limits object marv
// maps. The limit fields are lenientInt: an out-of-range or wrong-typed
// value reads as unstated and degrades that one limit.
type cerebrasLimitsWire struct {
	MaxContextLength    lenientInt `json:"max_context_length"`
	MaxCompletionTokens lenientInt `json:"max_completion_tokens"`
}

// firstStatedPublicBool returns the first boolean that leniently decodes
// from the given raw fields, in argument order (Cerebras's one synonym pair,
// function_calling before tools: several vendor synonyms for one concept
// share a single precedence slot, like firstStatedLimit).
func firstStatedPublicBool(raws ...json.RawMessage) (*bool, bool) {
	for _, raw := range raws {
		if v, ok := statedBool(raw); ok {
			return &v, true
		}
	}
	return nil, false
}

// capabilities maps one public entry's stated metadata, leaving every field
// nil unless positively stated. max_context_length maps to ContextWindow
// ONLY — the lowest window tier's window-only semantics: a vendor-advertised
// context figure must never derive MaxInputTokens (only a served window is an
// input maximum, and the window pair always comes from one stated source;
// the output cap is its own concept and maps independently).
func (e cerebrasPublicEntry) capabilities() *config.Capabilities {
	caps := &config.Capabilities{}
	stated := false
	if len(e.Capabilities) > 0 {
		var wire cerebrasCapabilitiesWire
		if tryDecodeLenient(e.Capabilities, &wire) {
			if v, ok := statedBool(wire.Vision); ok {
				caps.Vision = &v
				stated = true
			}
			if v, ok := firstStatedPublicBool(wire.FunctionCalling, wire.Tools); ok {
				caps.Tools = v
				stated = true
			}
			if v, ok := statedBool(wire.StructuredOutputs); ok {
				caps.StructuredOutputs = &v
				stated = true
			}
			if v, ok := statedBool(wire.Reasoning); ok {
				caps.Reasoning = &v
				stated = true
			}
		}
	}
	if len(e.Limits) > 0 {
		var limits cerebrasLimitsWire
		if tryDecodeLenient(e.Limits, &limits) {
			if limits.MaxContextLength > 0 {
				n := int(limits.MaxContextLength)
				caps.ContextWindow = &n
				stated = true
			}
			if limits.MaxCompletionTokens > 0 {
				n := int(limits.MaxCompletionTokens)
				caps.MaxOutputTokens = &n
				stated = true
			}
		}
	}
	if !stated {
		return nil
	}
	return caps
}

// fillUnstated returns a copy of base with every field fill states set ONLY
// where base has not stated a value: the main list is authoritative and each
// field keeps exactly one source (issue #114 decision — the repo never mixes
// two sources into one field).
func fillUnstated(base, fill *config.Capabilities) *config.Capabilities {
	if base == nil {
		base = &config.Capabilities{}
	}
	out := *base
	if fill.Vision != nil && out.Vision == nil {
		v := *fill.Vision
		out.Vision = &v
	}
	if fill.Tools != nil && out.Tools == nil {
		v := *fill.Tools
		out.Tools = &v
	}
	if fill.StructuredOutputs != nil && out.StructuredOutputs == nil {
		v := *fill.StructuredOutputs
		out.StructuredOutputs = &v
	}
	if fill.Reasoning != nil && out.Reasoning == nil {
		v := *fill.Reasoning
		out.Reasoning = &v
	}
	if fill.ContextWindow != nil && out.ContextWindow == nil {
		v := *fill.ContextWindow
		out.ContextWindow = &v
	}
	if fill.MaxOutputTokens != nil && out.MaxOutputTokens == nil {
		v := *fill.MaxOutputTokens
		out.MaxOutputTokens = &v
	}
	return &out
}

// mergeCerebrasPublicModels fills what the public metadata endpoint states
// into the models the main list already discovered. It is optional metadata:
// ANY failure (network error, non-2xx, malformed body) leaves the discovered
// models as they are, never fails discovery and never marks the provider
// unhealthy. Only exact-ID matches merge; public-only IDs are not added,
// since the main list is authoritative for what the provider serves.
func (c *Catalog) mergeCerebrasPublicModels(ctx context.Context, pr *providerRuntime, discovered map[string]*discoveredModel) {
	publicURL, ok := cerebrasPublicModelsURL(pr.cfg.Endpoint.BaseURL)
	if !ok || len(discovered) == 0 {
		return
	}
	// No auth header of any kind: the endpoint is public and the request
	// must not leak the provider key to a surface that does not need it.
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, publicURL, nil)
	if err != nil {
		return
	}
	resp, err := c.client.Do(req)
	if err != nil {
		c.logger.Debug("cerebras public model list unavailable", "provider", pr.id, "error", err.Error())
		return
	}
	if resp.StatusCode != http.StatusOK {
		resp.Body.Close()
		c.logger.Debug("cerebras public model list unavailable", "provider", pr.id, "status", resp.StatusCode)
		return
	}
	var payload struct {
		Data []json.RawMessage `json:"data"`
	}
	err = json.NewDecoder(io.LimitReader(resp.Body, 8*1024*1024)).Decode(&payload)
	resp.Body.Close()
	if err != nil {
		c.logger.Debug("cerebras public model list unreadable", "provider", pr.id, "error", err.Error())
		return
	}
	// Per-entry decode (the #108 rule): one member that is not an object
	// degrades that entry only, never the merge for every model. A wholly
	// malformed BODY still degrades to no metadata (decision 3, above).
	for _, raw := range payload.Data {
		var e cerebrasPublicEntry
		if json.Unmarshal(raw, &e) != nil {
			continue
		}
		dm, ok := discovered[e.ID]
		if !ok {
			continue
		}
		if caps := e.capabilities(); caps != nil {
			dm.capabilities = fillUnstated(dm.capabilities, caps)
		}
	}
}
