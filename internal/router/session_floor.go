package router

import (
	"maps"

	"github.com/mwpastore/marv/internal/config"
)

// recordClassFloor notes that this decision classified the session into class
// in complex virtual model vmID, so CommitSessionPin carries it into the pin's
// Floors. The map is replaced rather than mutated: it may be shared with the
// pin it was read from, which other requests can read concurrently.
func (d *Decision) recordClassFloor(vmID, class string) {
	if !d.sessionsActive || d.sessionFloors[vmID] == class {
		return
	}
	next := make(map[string]string, len(d.sessionFloors)+1)
	maps.Copy(next, d.sessionFloors)
	next[vmID] = class
	d.sessionFloors = next
}

// classFloorIndex returns the current declaration index of the floor class in
// vm, or -1 for no floor. The floor is remembered by name, so a config swap that
// reorders classes moves the floor with its class; a class that no longer
// exists imposes no floor.
func classFloorIndex(vm *config.VirtualModel, class string) int {
	if class == "" {
		return -1
	}
	for i, cls := range vm.Classes {
		if cls.Name == class {
			return i
		}
	}
	return -1
}

// classBelowFloor reports whether class is declared before the floor class in vm, under a
// policy that has floors.
func classBelowFloor(cfg *config.Config, vm *config.VirtualModel, class, floor string) bool {
	if vm == nil || cfg.Sessions.EscalationPolicy == "reclassify_on_trigger" {
		return false
	}
	i := classFloorIndex(vm, class)
	return i >= 0 && i < classFloorIndex(vm, floor)
}

// mergeFloors combines the floors of a pin with those of a turn that was routed before the
// pin was written. Under high_water_mark each virtual model keeps the higher of its two
// classes, by their current order; a class the config no longer has loses to one it has.
// Under reclassify_on_trigger a floor is only the class last reached, so the turn's stand.
// Neither map is modified.
func (s *Snapshot) mergeFloors(stored, turn map[string]string) map[string]string {
	if len(stored) == 0 || s.Cfg.Sessions.EscalationPolicy == "reclassify_on_trigger" {
		return turn
	}
	out := maps.Clone(stored)
	for vmID, class := range turn {
		vm := s.VirtualModels[vmID]
		if prev, ok := out[vmID]; !ok || vm == nil || classFloorIndex(vm, class) >= classFloorIndex(vm, prev) {
			out[vmID] = class
		}
	}
	return out
}
