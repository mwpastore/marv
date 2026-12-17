package store

import (
	"testing"
	"time"
)

// The defaults the design and the metrics' documentation state.
func TestAdapterOptionDefaults(t *testing.T) {
	want := AdapterOptions{ReadTimeout: 50 * time.Millisecond, WriteTimeout: 2 * time.Second, LoadTimeout: 10 * time.Second, QueueSize: 1024, FailureLimit: 5, Cooldown: 10 * time.Second}
	if got := (AdapterOptions{}).withDefaults(); got != want {
		t.Errorf("defaults %+v, want %+v", got, want)
	}
	set := AdapterOptions{ReadTimeout: 1, WriteTimeout: 2, LoadTimeout: 6, QueueSize: 3, FailureLimit: 4, Cooldown: 5}
	if got := set.withDefaults(); got != set {
		t.Errorf("%+v became %+v", set, got)
	}
}
