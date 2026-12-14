package catalog

// DiscoverableCapFields returns the observed capability-field union for a
// provider: every field named by at least one entry of the provider's LAST
// SUCCESSFUL model-list sweep (issue #74). The union is derived on read from
// pr.discovered — there is no stored union state — so it survives failed
// refreshes (markProbeError never touches pr.discovered) and disappears with
// the wipe-and-replace of each successful sweep.
//
// ok is false for an unknown provider or a provider with no discovered
// entries (never successfully swept, or the last successful sweep returned no
// models): callers treat that as "everything manual". The returned map is a
// fresh copy; pr.discovered is never mutated (it is replaced wholesale on
// every successful refresh — writing to it here would be erased by the next
// sweep).
func (c *Catalog) DiscoverableCapFields(providerID string) (map[string]bool, bool) {
	pr, ok := c.providers[providerID]
	if !ok {
		return nil, false
	}
	pr.mu.RLock()
	defer pr.mu.RUnlock()
	if len(pr.discovered) == 0 {
		return nil, false
	}
	out := make(map[string]bool)
	for _, dm := range pr.discovered {
		if dm == nil {
			continue
		}
		for _, name := range dm.capabilities.SetFields() {
			out[name] = true
		}
	}
	return out, true
}
