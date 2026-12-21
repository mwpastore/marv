package telemetry

import (
	"strings"
	"testing"

	"github.com/mwpastore/marv/internal/config"
)

// Capability rejections count toward a record's ring-buffer size.
func TestRingBufferAccountsForCapabilityRejections(t *testing.T) {
	base := DecisionRecord{RequestID: "req"}
	with := base
	with.CapabilityRejections = []CapabilityRejection{{
		Target: "oai/m", Field: "max_output_tokens", Detail: "requested max_tokens (2) exceed max_output_tokens (1)",
		Source: &config.CapabilitySource{Kind: config.SourceEmbeddedTable, Rule: "m", URL: "https://example.test/" + strings.Repeat("x", 200)},
	}}
	if estimateRecordBytes(with) <= estimateRecordBytes(base)+200 {
		t.Fatalf("capability rejections not counted: %d vs %d", estimateRecordBytes(with), estimateRecordBytes(base))
	}
}

// The ring-buffer byte estimate must count a provenance source's Via field
// (the known_as hint), not just Kind/Rule/URL: two otherwise-identical
// rejections differing only in Via must size differently.
func TestRingBufferCountsCapabilitySourceVia(t *testing.T) {
	base := DecisionRecord{RequestID: "req"}
	rejection := func(via string) CapabilityRejection {
		return CapabilityRejection{
			Target: "oai/m", Field: "vision", Detail: "d",
			Source: &config.CapabilitySource{Kind: config.SourceEmbeddedTable, Rule: "m", Via: via},
		}
	}
	noVia := base
	noVia.CapabilityRejections = []CapabilityRejection{rejection("")}
	withVia := base
	withVia.CapabilityRejections = []CapabilityRejection{rejection(strings.Repeat("v", 100))}
	if estimateRecordBytes(withVia) <= estimateRecordBytes(noVia) {
		t.Fatalf("Via not counted in size estimate: %d vs %d", estimateRecordBytes(withVia), estimateRecordBytes(noVia))
	}
}

// The ring-buffer byte estimate must count the ContextSource field, not just
// ContextManagement: two otherwise-identical records differing only in
// ContextSource must size differently.
func TestRingBufferCountsContextSource(t *testing.T) {
	base := DecisionRecord{RequestID: "req"}
	noSource := base
	withSource := base
	withSource.ContextSource = strings.Repeat("e", 100)
	if estimateRecordBytes(withSource) <= estimateRecordBytes(noSource) {
		t.Fatalf("ContextSource not counted in size estimate: %d vs %d", estimateRecordBytes(withSource), estimateRecordBytes(noSource))
	}
}
