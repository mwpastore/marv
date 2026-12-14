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
	ID       string `json:"id"`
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
// signature), so a delta that carries neither is paired with the last-seen
// tool-call ID of this stream, and the entry is stored once the stream reports
// its finish_reason (or ends with [DONE]) and the arguments have accumulated.
type geminiSignatureRecorder struct {
	store        store.ThoughtSignatureStore
	providerID   string
	virtualKeyID string

	// Pending tool call of the current stream: the last-seen ID, the function
	// name and arguments accumulated from its deltas, and its signature.
	pendID   string
	pendName string
	pendArgs string
	pendSig  string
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
// pending tool call is stored when the chunk carries a finish_reason or the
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

// record folds one chunk's tool-call deltas into the pending tool call: a new
// ID starts a new pending call (storing the previous one, if it had a
// signature), a delta without an ID continues the last-seen one, and a
// signature is kept until the stream ends.
func (r *geminiSignatureRecorder) record(calls []geminiSigCall) {
	for _, c := range calls {
		if c.ID != "" && c.ID != r.pendID {
			r.flushPending()
			r.pendID = c.ID
		}
		if c.Function != nil {
			r.pendName += c.Function.Name
			r.pendArgs += c.Function.Arguments
		}
		if c.Extra != nil && c.Extra.Google != nil {
			if sig := c.Extra.Google.ThoughtSignature; sig != "" {
				r.pendSig = sig
			}
		}
	}
}

// flushPending stores the pending tool call's signature, fingerprinted by the
// function name and arguments its deltas accumulated, and resets the pending
// state. A pending call without an ID or signature stores nothing.
func (r *geminiSignatureRecorder) flushPending() {
	if r.pendID != "" && r.pendSig != "" {
		r.store.Set(store.ThoughtSignatureKey{
			ProviderID:   r.providerID,
			VirtualKeyID: r.virtualKeyID,
			ToolCallID:   r.pendID,
		}, store.ThoughtSignatureValue{
			Signature:   r.pendSig,
			Fingerprint: dialect.GeminiToolCallFingerprint(r.pendName, r.pendArgs),
		})
	}
	r.pendID, r.pendName, r.pendArgs, r.pendSig = "", "", "", ""
}
