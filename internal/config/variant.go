package config

import "strings"

// SplitVariantSuffix splits uid at the last ':' inside its final path segment,
// reporting the candidate base. It returns ok=false when there is no such colon
// (org-style slashes are never split, and bare model tags like "llama3:8b" without
// a discovered base are ordinary IDs) or when the suffix is ":local-only": marv
// reserves that token as a downstream request modifier stripped before catalog
// lookup, so an upstream literally listing "<base>:local-only" must not become a
// routable variant identity.
func SplitVariantSuffix(uid string) (base string, ok bool) {
	slash := strings.LastIndexByte(uid, '/')
	colon := strings.LastIndexByte(uid, ':')
	if colon <= slash || colon == len(uid)-1 {
		return "", false
	}
	base = uid[:colon]
	if base == "" || base+":local-only" == uid {
		return "", false
	}
	return base, true
}
