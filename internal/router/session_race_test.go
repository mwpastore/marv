package router

import (
	"context"
	"sync"
	"testing"

	"github.com/mwpastore/marv/internal/catalog"
	"github.com/mwpastore/marv/internal/config"
)

// overlappingTurns routes one turn per wanted class from the same starting pin, as requests
// that are in flight together do, without committing any.
func overlappingTurns(t *testing.T, rt *Router, req Request, wants *[]string, classes ...string) []*Decision {
	t.Helper()
	var out []*Decision
	for _, class := range classes {
		*wants = []string{class}
		dec, err := rt.Route(context.Background(), req)
		if err != nil {
			t.Fatal(err)
		}
		if dec.ClassifierChoice != class {
			t.Fatalf("turn chose %q, want %q", dec.ClassifierChoice, class)
		}
		out = append(out, dec)
	}
	return out
}

func commit(rt *Router, dec *Decision) {
	rt.CommitSessionPin(context.Background(), dec, dec.Candidates[0].CanonicalID)
}

func policyRequest(key, model string) Request {
	return Request{VirtualKeySecret: key, RequestedModel: model, SessionID: "sess", Capabilities: catalog.RequestCapabilities{EstimatedInputTokens: 500}}
}

// Whichever of two overlapping turns is served last, the session keeps the higher of the
// classes they reached, and no later turn goes below it.
func TestOverlappingTurnsKeepTheHigherFloor(t *testing.T) {
	for name, order := range map[string][]string{"higher commits first": {"big", "lite"}, "higher commits last": {"lite", "big"}} {
		t.Run(name, func(t *testing.T) {
			wants := []string{}
			rt, _, key := newPolicyRouter(t, "high_water_mark", preferFirst(&wants))
			req := policyRequest(key, policyLabVM)
			for _, dec := range overlappingTurns(t, rt, req, &wants, order...) {
				commit(rt, dec)
			}
			wants = []string{"lite", "mid", "big"} // the classifier still prefers the smallest
			for turn := range 3 {
				dec := routeAndCommit(t, rt, req)
				if dec.ClassifierChoice != "big" || dec.Candidates[0].CanonicalID != "cloud/big" {
					t.Fatalf("turn %d after the overlap: class %q on %s, want big", turn, dec.ClassifierChoice, dec.Candidates[0].CanonicalID)
				}
				if turn > 0 && !dec.SessionHit {
					t.Errorf("turn %d: the session did not settle on its pin again", turn)
				}
			}
		})
	}
}

// Overlapping turns in two virtual models each leave their floor.
func TestOverlappingTurnsKeepFloorsOfBothModels(t *testing.T) {
	const a, b = "virtual/escalation-lab", "virtual/inner-lab"
	for name, reverse := range map[string]bool{"in order": false, "in reverse": true} {
		t.Run(name, func(t *testing.T) {
			wants := []string{}
			rt, _, key := newPolicyRouter(t, "high_water_mark", preferFirst(&wants))
			decs := []*Decision{
				overlappingTurns(t, rt, policyRequest(key, a), &wants, "mid")[0],
				overlappingTurns(t, rt, policyRequest(key, b), &wants, "inner-big")[0],
			}
			// One session key, as when a routing rule or nesting leads to both.
			decs[1].sessionKey = decs[0].sessionKey
			if reverse {
				decs[0], decs[1] = decs[1], decs[0]
			}
			for _, dec := range decs {
				commit(rt, dec)
			}
			pin, _ := rt.Sessions().Get(context.Background(), decs[0].sessionKey)
			if len(pin.Floors) != 2 || pin.Floors[a] != "mid" || pin.Floors[b] != "inner-big" {
				t.Errorf("floors %v, want one for each model", pin.Floors)
			}
		})
	}
}

// The turn that commits last decides the target, and a pin left below the floor is reported
// as the reason for classifying again.
func TestOverlappingTurnsLastTargetWins(t *testing.T) {
	wants := []string{}
	rt, _, key := newPolicyRouter(t, "high_water_mark", preferFirst(&wants))
	req := policyRequest(key, policyLabVM)
	decs := overlappingTurns(t, rt, req, &wants, "mid", "lite")
	commit(rt, decs[0])
	commit(rt, decs[1])
	pin, _ := rt.Sessions().Get(context.Background(), decs[0].sessionKey)
	if pin.TargetID != "local/lite-vision-64k" || pin.ClassName != "lite" || pin.Floors[policyLabVM] != "mid" {
		t.Fatalf("pin %+v, want lite's target with mid's floor", pin)
	}
	wants = []string{"mid"}
	dec := routeAndCommit(t, rt, req)
	if dec.SessionHit || dec.EscalationReason != "below_high_water_mark" || dec.ClassifierChoice != "mid" {
		t.Errorf("next turn: hit %v, reason %q, class %q", dec.SessionHit, dec.EscalationReason, dec.ClassifierChoice)
	}
}

// Without floors to keep, the last turn's word stands, even when it is a lower class.
func TestOverlappingTurnsReclassifyOnTrigger(t *testing.T) {
	wants := []string{}
	rt, _, key := newPolicyRouter(t, "reclassify_on_trigger", preferFirst(&wants))
	req := policyRequest(key, policyLabVM)
	for _, dec := range overlappingTurns(t, rt, req, &wants, "big", "lite") {
		commit(rt, dec)
	}
	dec := routeAndCommit(t, rt, req)
	if !dec.SessionHit || dec.ClassifierChoice != "lite" {
		t.Errorf("next turn: hit %v, class %q, want the pin on lite followed", dec.SessionHit, dec.ClassifierChoice)
	}
	if pin, _ := rt.Sessions().Get(context.Background(), dec.sessionKey); pin.Floors[policyLabVM] != "lite" {
		t.Errorf("floors %v, want the class last reached", pin.Floors)
	}
}

func TestMergeFloors(t *testing.T) {
	rt, _, _ := newPolicyRouter(t, "high_water_mark", nil)
	s, vm := rt.Snapshot(), policyLabVM
	for _, tc := range []struct {
		name         string
		stored, turn map[string]string
		want         string
	}{
		{"turn higher", map[string]string{vm: "lite"}, map[string]string{vm: "big"}, "big"},
		{"stored higher", map[string]string{vm: "big"}, map[string]string{vm: "lite"}, "big"},
		{"nothing stored", nil, map[string]string{vm: "lite"}, "lite"},
		{"turn reached no class", map[string]string{vm: "mid"}, nil, "mid"},
		{"stored class was removed", map[string]string{vm: "gone"}, map[string]string{vm: "lite"}, "lite"},
		{"turn's class was removed", map[string]string{vm: "lite"}, map[string]string{vm: "gone"}, "lite"},
	} {
		stored, turn := len(tc.stored), len(tc.turn)
		before := tc.stored[vm]
		if got := s.mergeFloors(tc.stored, tc.turn); got[vm] != tc.want {
			t.Errorf("%s: %q, want %q", tc.name, got[vm], tc.want)
		}
		if len(tc.stored) != stored || len(tc.turn) != turn || tc.stored[vm] != before {
			t.Errorf("%s: an argument was modified; pins share their floors", tc.name)
		}
	}
	if got := s.mergeFloors(map[string]string{"virtual/removed": "x"}, map[string]string{"virtual/removed": "y"}); got["virtual/removed"] != "y" {
		t.Errorf("a removed model: %v, want the later class", got)
	}
}

// Many turns at once, under -race: the highest class any reached is the floor. Each turn
// commits once, so that a floor lost on the way is not put back by the next commit.
func TestOverlappingTurnsConcurrentCommits(t *testing.T) {
	for range 50 {
		wants := []string{}
		rt, _, key := newPolicyRouter(t, "high_water_mark", preferFirst(&wants))
		decs := overlappingTurns(t, rt, policyRequest(key, policyLabVM), &wants, "lite", "mid", "lite", "big", "mid", "lite", "lite", "mid")
		start := make(chan struct{})
		var wg sync.WaitGroup
		for _, dec := range decs {
			wg.Add(1)
			go func() {
				defer wg.Done()
				<-start
				commit(rt, dec)
			}()
		}
		close(start)
		wg.Wait()
		if pin, _ := rt.Sessions().Get(context.Background(), decs[0].sessionKey); pin.Floors[policyLabVM] != "big" {
			t.Fatalf("floors %v, want big", pin.Floors)
		}
	}
}

// A config change can make a pin's floor meaningless: the pin is then followed, or given up
// for what is really wrong with it.
func TestPinBelowFloorAfterConfigChange(t *testing.T) {
	for _, tc := range []struct {
		name   string
		change func(*config.Config)
		hit    bool
	}{
		{"policy without floors", func(c *config.Config) { c.Sessions.EscalationPolicy = "reclassify_on_trigger" }, true},
		{"pinned class removed", func(c *config.Config) {
			vm := c.VirtualProviders["virtual"].Models["escalation-lab"]
			vm.Classes = vm.Classes[1:] // lite
		}, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			wants := []string{}
			rt, _, key := newPolicyRouter(t, "high_water_mark", preferFirst(&wants))
			req := policyRequest(key, policyLabVM)
			for _, dec := range overlappingTurns(t, rt, req, &wants, "mid", "lite") {
				commit(rt, dec)
			}
			cfg := rt.Snapshot().Cfg.Clone()
			tc.change(cfg)
			if err := rt.SwapConfig(cfg); err != nil {
				t.Fatal(err)
			}
			wants = []string{"big"}
			dec, err := rt.Route(context.Background(), req)
			if err != nil {
				t.Fatal(err)
			}
			if dec.SessionHit != tc.hit || dec.SessionEscalated {
				t.Errorf("hit %v, escalated %v (%q), want hit %v and no escalation", dec.SessionHit, dec.SessionEscalated, dec.EscalationReason, tc.hit)
			}
		})
	}
}
