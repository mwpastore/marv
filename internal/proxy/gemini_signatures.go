package proxy

import (
	"bytes"
	"encoding/json"

	"github.com/mwpastore/marv/internal/config"
	"github.com/mwpastore/marv/internal/dialect"
	"github.com/mwpastore/marv/internal/router"
	"github.com/mwpastore/marv/internal/store"
)

// Issue #105: Gemini requires the first tool call of each assistant turn to
// carry the thought signature it issued for that call
// (tool_calls[0].extra_content.google.thought_signature), and the signature
// rides on the FIRST tool call of a turn only. The proxy therefore remembers
// every signature a gemini-engine upstream returns with its tool calls — on
// non-streaming bodies and on SSE chunks, passthrough and translated — keyed by
// (provider, virtual key, tool-call ID), and dialect.EnsureGeminiThoughtSignatures
// restores the real signature on a later turn instead of the placeholder. Each
// stored signature carries a fingerprint of its call's function name and
// arguments, so a client that reuses a tool-call ID within the TTL for a
// different call gets a miss (the placeholder) rather than a stale signature.
//
// Recording is strictly best-effort: a payload that does not parse or a chunk
// shaped differently contributes nothing and never fails or delays the response.
// A lookup miss falls back to the placeholder exactly as before.

// geminiSigCall is the part of an OpenAI Chat Completions tool call that can
// carry a Gemini thought signature. Function carries the call's name and
// arguments; on a stream the arguments arrive in pieces across deltas and are
// accumulated here.
type geminiSigCall struct {
	ID string `json:"id"`
	// Index is the tool call's position in the delta's tool_calls array, which
	// a provider uses to interleave parallel streamed calls (this repo's own
	// dialect stream fixtures use that shape). A delta without an index is a
	// single call, bucketed at index 0 — the measured Gemini shape.
	Index    *int `json:"index"`
	Function *struct {
		Name      string `json:"name"`
		Arguments string `json:"arguments"`
	} `json:"function"`
	Extra *struct {
		Google *struct {
			ThoughtSignature string `json:"thought_signature"`
		} `json:"google"`
	} `json:"extra_content"`
}

// geminiSignatureRecorder records the thought signatures a gemini-engine
// upstream returns with its tool calls and looks them up for a later turn. A
// nil recorder is safe on every method: it records and answers nothing.
//
// The recorder is per-attempt and driven only from the request goroutine, so
// the per-stream pending state below needs no locks. Gemini may split a tool
// call's ID, function and signature across deltas (measured Gemini puts the ID
// and signature on the same first delta, but the split must not lose the
// signature), so a delta that carries neither is paired with the pending call
// at its own index, and the entry is stored once the stream reports its
// finish_reason (or ends with [DONE]) and the arguments have accumulated.
//
// Pending state is keyed by the tool call's index in the delta, so a provider
// that streams several tool calls interleaved (routing each delta by index —
// the shape internal/dialect's stream fixtures use) never pairs one call's
// deltas, arguments or signature with another call's.
type geminiSignatureRecorder struct {
	store        store.ThoughtSignatureStore
	providerID   string
	virtualKeyID string

	// pending holds the in-flight tool calls of the current stream, keyed by
	// the call's index in the delta (0 when the delta carries no index).
	pending map[int]*geminiPending
}

// geminiPending is one streaming tool call's recorded state: the last-seen ID,
// the function name and the arguments accumulated from its deltas, and its
// signature.
type geminiPending struct {
	id   string
	name string
	args string
	sig  string
}

// newGeminiSignatureRecorder returns a recorder for cand, or nil unless cand is
// a gemini-engine target on the OpenAI Chat Completions path: signatures must
// only be recorded for, and restored on, the engine that issued them, scoped to
// the provider and the virtual key that saw them. On a multi-key provider the
// scope is the provider, not the individual upstream key; whether Gemini binds
// a signature to the issuing key is unverified.
func (s *Server) newGeminiSignatureRecorder(cand router.ResolvedTarget, upstreamPath, virtualKeyID string) *geminiSignatureRecorder {
	if cand.ProviderCfg == nil || cand.ProviderCfg.Endpoint.Engine != config.EngineGemini ||
		upstreamPath != dialect.EndpointPath(dialect.OpenAI) {
		return nil
	}
	st := s.router.ThoughtSignatures()
	if st == nil {
		return nil
	}
	return &geminiSignatureRecorder{store: st, providerID: cand.ProviderID, virtualKeyID: virtualKeyID}
}

// lookup returns the signature recorded for a tool-call ID of this provider and
// virtual key, for dialect.EnsureGeminiThoughtSignatures. fingerprint is the
// fingerprint of the restoring call's function name and arguments
// (dialect.GeminiToolCallFingerprint); a stored signature whose fingerprint
// differs belongs to a different call that reused the ID, so it is a miss.
func (r *geminiSignatureRecorder) lookup(toolCallID, fingerprint string) (string, bool) {
	if r == nil {
		return "", false
	}
	val, ok := r.store.Get(store.ThoughtSignatureKey{
		ProviderID:   r.providerID,
		VirtualKeyID: r.virtualKeyID,
		ToolCallID:   toolCallID,
	})
	if !ok || val.Fingerprint != fingerprint {
		return "", false
	}
	return val.Signature, true
}

// body records signatures from a non-streaming OpenAI Chat Completions body
// (choices[].message.tool_calls), whose tool calls are complete as sent.
func (r *geminiSignatureRecorder) body(b []byte) {
	if r == nil {
		return
	}
	// Hot path: a body without extra_content carries no thought signature, so
	// there is nothing to record. The pending state is always empty here: every
	// body() that recorded flushed at its end.
	if !bytes.Contains(b, []byte("extra_content")) {
		return
	}
	var resp struct {
		Choices []struct {
			Message struct {
				ToolCalls []geminiSigCall `json:"tool_calls"`
			} `json:"message"`
		} `json:"choices"`
	}
	if json.Unmarshal(b, &resp) != nil {
		return
	}
	for _, ch := range resp.Choices {
		r.record(ch.Message.ToolCalls)
	}
	r.flushPending()
}

// sseData records signatures from one upstream SSE event's joined `data:`
// payload (an OpenAI Chat Completions chunk with delta.tool_calls). The
// pending tool calls are stored when the chunk carries a finish_reason or the
// event is [DONE]: by then the arguments have all arrived.
func (r *geminiSignatureRecorder) sseData(data []byte) {
	if r == nil {
		return
	}
	payload := bytes.TrimSpace(data)
	if len(payload) == 0 {
		return
	}
	if bytes.Equal(payload, []byte("[DONE]")) {
		r.flushPending()
		return
	}
	// Hot path: a chunk without tool_calls and without a finish_reason carries
	// nothing to pair and completes no pending call, so skip the full parse.
	// The flush on finish_reason needs the chunk parsed, hence its
	// contains-check as well.
	if !bytes.Contains(payload, []byte("tool_calls")) && !bytes.Contains(payload, []byte("finish_reason")) {
		return
	}
	var chunk struct {
		Choices []struct {
			Delta struct {
				ToolCalls []geminiSigCall `json:"tool_calls"`
			} `json:"delta"`
			FinishReason *string `json:"finish_reason"`
		} `json:"choices"`
	}
	if json.Unmarshal(payload, &chunk) != nil {
		return
	}
	for _, ch := range chunk.Choices {
		r.record(ch.Delta.ToolCalls)
		if ch.FinishReason != nil && *ch.FinishReason != "" {
			r.flushPending()
		}
	}
}

// sseLine records signatures from one raw upstream SSE line, including its
// trailing newline: only `data:` lines carry a chunk. Each line is parsed as a
// complete single-line JSON chunk on its own (OpenAI-compat upstreams emit
// single-line chunks), unlike the translated path, which joins multi-line
// `data:` fields via dialect.SSEReader.
func (r *geminiSignatureRecorder) sseLine(line []byte) {
	if r == nil {
		return
	}
	trimmed := bytes.TrimSpace(line)
	if !bytes.HasPrefix(trimmed, []byte("data:")) {
		return
	}
	r.sseData(bytes.TrimPrefix(trimmed, []byte("data:")))
}

// record folds one chunk's tool-call deltas into the pending calls, keyed by
// each delta's tool-call index: a new ID at an index starts a new pending call
// there (storing the previous one, if that entry already had an ID), a delta
// without an ID continues the pending call at its own index, and a signature
// is kept until the stream ends. A pending entry that received a signature
// before its ID keeps it: the later ID belongs to the same call.
func (r *geminiSignatureRecorder) record(calls []geminiSigCall) {
	for _, c := range calls {
		idx := 0
		if c.Index != nil {
			idx = *c.Index
		}
		if r.pending == nil {
			r.pending = map[int]*geminiPending{}
		}
		p := r.pending[idx]
		if p == nil {
			p = &geminiPending{}
			r.pending[idx] = p
		}
		if c.ID != "" && c.ID != p.id {
			if p.id != "" {
				r.storePending(p)
				*p = geminiPending{id: c.ID}
			} else {
				p.id = c.ID
			}
		}
		if c.Function != nil {
			// The name is set once per call: a later delta that repeats it must
			// not concatenate onto the fingerprint's name.
			if p.name == "" {
				p.name = c.Function.Name
			}
			p.args += c.Function.Arguments
		}
		if c.Extra != nil && c.Extra.Google != nil {
			if sig := c.Extra.Google.ThoughtSignature; sig != "" {
				p.sig = sig
			}
		}
	}
}

// flushPending stores every pending tool call of the current stream and resets
// the pending state. It runs when the stream reports its finish_reason or ends
// with [DONE]: by then each call's arguments have all arrived.
func (r *geminiSignatureRecorder) flushPending() {
	for _, p := range r.pending {
		r.storePending(p)
	}
	r.pending = nil
}

// storePending stores one pending tool call's signature, fingerprinted by the
// function name and arguments its deltas accumulated. A pending call without
// an ID or signature stores nothing.
func (r *geminiSignatureRecorder) storePending(p *geminiPending) {
	if p.id == "" || p.sig == "" {
		return
	}
	r.store.Set(store.ThoughtSignatureKey{
		ProviderID:   r.providerID,
		VirtualKeyID: r.virtualKeyID,
		ToolCallID:   p.id,
	}, store.ThoughtSignatureValue{
		Signature:   p.sig,
		Fingerprint: dialect.GeminiToolCallFingerprint(p.name, p.args),
	})
}
