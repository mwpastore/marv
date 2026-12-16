package proxy

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"

	"github.com/mwpastore/marv/internal/dialect"
	"github.com/mwpastore/marv/internal/store"
)

// newReasoningCarrier says how the encrypted reasoning of a Responses API upstream travels
// to a client's next turn (see dialect.ReasoningCarrier): in thinking blocks for a Messages
// client, and through marv's memory, scoped by provider and virtual key, for a Chat
// Completions client. A /v1/systemone request has no next turn, so it gets none.
//
// forget drops what the carrier looked up for this request from that memory, so that
// reasoning the upstream refused is not offered again on every later turn. (A Messages
// client keeps it in its own history, where marv cannot.)
func (s *Server) newReasoningCarrier(clientDialect, providerID, virtualKeyID string) (carrier *dialect.ReasoningCarrier, forget func()) {
	forget = func() {}
	switch clientDialect {
	case dialect.Anthropic:
		// The client sees the tag, so it identifies the provider without naming it.
		sum := sha256.Sum256([]byte(providerID))
		return &dialect.ReasoningCarrier{Tag: hex.EncodeToString(sum[:6])}, forget
	case dialect.OpenAI:
		st := s.router.EncryptedReasoning()
		if st == nil {
			return nil, forget
		}
		var used []store.ThoughtSignatureKey
		forget = func() {
			for _, k := range used {
				st.Delete(k)
			}
		}
		key := func(callID string) store.ThoughtSignatureKey {
			return store.ThoughtSignatureKey{ProviderID: providerID, VirtualKeyID: virtualKeyID, ToolCallID: callID}
		}
		return &dialect.ReasoningCarrier{
			Record: func(callID, fingerprint string, reasoning []string) {
				if b, err := json.Marshal(reasoning); err == nil {
					st.Set(key(callID), store.ThoughtSignatureValue{Signature: string(b), Fingerprint: fingerprint})
				}
			},
			Lookup: func(callID, fingerprint string) []string {
				val, ok := st.Get(key(callID))
				if !ok || val.Fingerprint != fingerprint {
					return nil
				}
				used = append(used, key(callID))
				var reasoning []string
				_ = json.Unmarshal([]byte(val.Signature), &reasoning)
				return reasoning
			},
		}, forget
	}
	return nil, forget
}
