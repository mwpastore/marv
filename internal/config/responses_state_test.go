package config

import (
	"strings"
	"testing"
	"time"
)

func TestResponsesStateConfig(t *testing.T) {
	const base = "version: 2\nserver: { allow_anonymous: true }\nproviders:\n  p:\n    endpoint: { base_url: http://127.0.0.1:1 }\n    keys: [k]\n    passthrough: [m]\n"
	for _, tc := range []struct {
		section string
		ttl     time.Duration
		entries int
		errHas  string
	}{
		{"", 720 * time.Hour, 50000, ""},
		{"responses_state: { ttl: 24h }\n", 24 * time.Hour, 50000, ""},
		{"responses_state: { max_entries: 10 }\n", 720 * time.Hour, 10, ""},
		{"responses_state: { ttl: -1h }\n", 0, 0, "responses_state.ttl"},
		{"responses_state: { max_entries: -1 }\n", 0, 0, "responses_state.max_entries"},
	} {
		cfg, err := Load([]byte(base+tc.section), LoadOptions{})
		if tc.errHas != "" {
			if err == nil || !strings.Contains(err.Error(), tc.errHas) {
				t.Errorf("%q: got %v, want an error naming %s", tc.section, err, tc.errHas)
			}
			continue
		}
		if err != nil {
			t.Errorf("%q: %v", tc.section, err)
			continue
		}
		if got := cfg.ResponsesState; got.TTL.Duration != tc.ttl || got.MaxEntries != tc.entries {
			t.Errorf("%q: got %+v, want %s and %d", tc.section, got, tc.ttl, tc.entries)
		}
	}
}
