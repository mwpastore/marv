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
// restores the real signature on a later turn instead of the placeholder.
//
// Recording is strictly best-effort: a payload that does not parse or a chunk
// shaped differently contributes nothing and never fails or delays the response.
// A lookup miss falls back to the placeholder exactly as before.

// geminiSigCall is the part of an OpenAI Chat Completions tool call that can
// carry a Gemini thought signature.
type geminiSigCall struct {
	ID    string `json:"id"`
	Extra *struct {
		Google *struct {
			ThoughtSignature string `json:"thought_signature"`
		} `json:"google"`
	} `json:"extra_content"`
}

// geminiSignatureRecorder records the thought signatures a gemini-engine
// upstream returns with its tool calls and looks them up for a later turn. A
// nil recorder is safe on every method: it records and answers nothing.
type geminiSignatureRecorder struct {
	store        store.ThoughtSignatureStore
	providerID   string
	virtualKeyID string
}

// newGeminiSignatureRecorder returns a recorder for cand, or nil unless cand is
// a gemini-engine target on the OpenAI Chat Completions path: signatures must
// only be recorded for, and restored on, the engine that issued them, scoped to
// the provider and the virtual key that saw them.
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
// virtual key, for dialect.EnsureGeminiThoughtSignatures.
func (r *geminiSignatureRecorder) lookup(toolCallID string) (string, bool) {
	if r == nil {
		return "", false
	}
	return r.store.Get(store.ThoughtSignatureKey{
		ProviderID:   r.providerID,
		VirtualKeyID: r.virtualKeyID,
		ToolCallID:   toolCallID,
	})
}

// body records signatures from a non-streaming OpenAI Chat Completions body
// (choices[].message.tool_calls).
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
}

// sseData records signatures from one upstream SSE event's joined `data:`
// payload (an OpenAI Chat Completions chunk with delta.tool_calls).
func (r *geminiSignatureRecorder) sseData(data []byte) {
	if r == nil {
		return
	}
	payload := bytes.TrimSpace(data)
	if len(payload) == 0 || bytes.Equal(payload, []byte("[DONE]")) {
		return
	}
	var chunk struct {
		Choices []struct {
			Delta struct {
				ToolCalls []geminiSigCall `json:"tool_calls"`
			} `json:"delta"`
		} `json:"choices"`
	}
	if json.Unmarshal(payload, &chunk) != nil {
		return
	}
	for _, ch := range chunk.Choices {
		r.record(ch.Delta.ToolCalls)
	}
}

// sseLine records signatures from one raw upstream SSE line, including its
// trailing newline: only `data:` lines carry a chunk.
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

func (r *geminiSignatureRecorder) record(calls []geminiSigCall) {
	for _, c := range calls {
		if c.ID == "" || c.Extra == nil || c.Extra.Google == nil {
			continue
		}
		if sig := c.Extra.Google.ThoughtSignature; sig != "" {
			r.store.Set(store.ThoughtSignatureKey{
				ProviderID:   r.providerID,
				VirtualKeyID: r.virtualKeyID,
				ToolCallID:   c.ID,
			}, sig)
		}
	}
}
