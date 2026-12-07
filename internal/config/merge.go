package config

import (
	"errors"
	"fmt"

	"go.yaml.in/yaml/v4"
)

// mergeSources merges several parsed config files into one document, left to right:
//
//   - Mappings merge key by key, recursively.
//   - Anything else in a later file (a scalar, a list, or null) replaces the earlier
//     value whole. Lists are not appended, and an explicit false, 0 or "" overrides.
//   - A mapping and a non-mapping at the same path: the later one replaces the earlier.
//
// Each file is checked on its own first, so its errors name it: unknown fields and type
// errors (by a strict decode), and anchors, aliases and `<<` merge keys are resolved
// within the file, so nothing can refer across files. `version` must be set in the first
// file; a later file may repeat it only with the same value. An empty file adds nothing.
func mergeSources(srcs []source, docs []*yaml.Node) (*yaml.Node, error) {
	var merged *yaml.Node
	var version int
	for i, src := range srcs {
		root := documentRoot(docs[i])
		if root == nil {
			if i == 0 {
				return nil, src.errorf(errors.New("version must be set in the first config file"))
			}
			continue
		}
		if root.Kind != yaml.MappingNode {
			return nil, src.errorf(fmt.Errorf("line %d: a config file must be a mapping", root.Line))
		}
		// Read before the decode below, whose re-encode may rewrite a null node's tag.
		v := mappingValue(root, "version")
		vNull := v != nil && isNull(v)
		var probe Config
		if err := decodeStrict(docs[i], &probe); err != nil {
			return nil, src.errorf(err)
		}

		// Compare decoded versions, not their spelling: `0x2` and `2` are the same version.
		switch {
		case i == 0 && (v == nil || vNull):
			return nil, src.errorf(errors.New("version must be set in the first config file"))
		case vNull:
			return nil, src.errorf(fmt.Errorf("line %d: version is empty; leave it out, or set it to the first config file's %d", v.Line, version))
		case i == 0:
			version = probe.Version
		case v != nil && probe.Version != version:
			return nil, src.errorf(fmt.Errorf("line %d: version %d differs from the first config file's %d", v.Line, probe.Version, version))
		}

		budget := aliasBudget + countNodes(root)
		resolved, err := resolveAliases(root, 0, &budget)
		if err != nil {
			return nil, src.errorf(err)
		}
		merged = mergeNodes(merged, resolved)
	}
	return &yaml.Node{Kind: yaml.DocumentNode, Content: []*yaml.Node{merged}}, nil
}

func isNull(n *yaml.Node) bool {
	return n.Kind == yaml.ScalarNode && n.ShortTag() == "!!null"
}

// documentRoot returns the top node of a parsed file, or nil when the file is empty
// (no document, or a document holding only null).
func documentRoot(doc *yaml.Node) *yaml.Node {
	if doc == nil || doc.Kind != yaml.DocumentNode || len(doc.Content) == 0 {
		return nil
	}
	root := doc.Content[0]
	if root.Kind == yaml.ScalarNode && root.ShortTag() == "!!null" {
		return nil
	}
	return root
}

// mappingValue returns the value under key in a mapping node, or nil.
func mappingValue(m *yaml.Node, key string) *yaml.Node {
	if m.Kind != yaml.MappingNode {
		return nil
	}
	for i := 0; i+1 < len(m.Content); i += 2 {
		if m.Content[i].Value == key {
			return m.Content[i+1]
		}
	}
	return nil
}

// mergeNodes merges src over dst (see mergeSources) and returns the result. It may
// reuse and modify dst's nodes; src's nodes become part of the result.
func mergeNodes(dst, src *yaml.Node) *yaml.Node {
	if dst == nil || dst.Kind != yaml.MappingNode || src.Kind != yaml.MappingNode {
		return src
	}
	for i := 0; i+1 < len(src.Content); i += 2 {
		k, v := src.Content[i], src.Content[i+1]
		found := false
		for j := 0; j+1 < len(dst.Content); j += 2 {
			if dst.Content[j].Value == k.Value {
				dst.Content[j+1] = mergeNodes(dst.Content[j+1], v)
				found = true
				break
			}
		}
		if !found {
			dst.Content = append(dst.Content, k, v)
		}
	}
	return dst
}

// aliasBudget is how many nodes alias expansion may add to a file beyond the nodes the
// file itself holds, so copying a file whose aliases expand far beyond its size fails
// instead of exhausting memory. The strict decode that runs on each file first does not
// cover this: go-yaml's own alias-expansion guard counts only the nodes its decoder
// visits, and a field with its own UnmarshalYAML (Scope) takes its node whole, so, for
// example, a thousand rules each saying `scope: *keys` over a thousand-key list pass the
// decode yet copy a million nodes here. The figure is go-yaml's own: it lets ~400,000
// decodes come from alias expansion. Files without aliases never come near it.
const aliasBudget = 400_000

// maxAliasDepth bounds the recursion of resolveAliases. The parser refuses an alias
// cycle, and the strict decode bounds nesting by Config's fixed shape; this is a backstop.
const maxAliasDepth = 64

// countNodes returns how many nodes n's tree holds, not following aliases.
func countNodes(n *yaml.Node) int {
	c := 1
	for _, child := range n.Content {
		c += countNodes(child)
	}
	return c
}

// resolveAliases returns a deep copy of n with every alias replaced by a copy of the node
// it names, anchors dropped, and `<<` merge keys expanded into plain keys, so the tree
// can be merged with another file's without referring outside itself. Each node copied
// spends one from budget; running out is an error.
func resolveAliases(n *yaml.Node, depth int, budget *int) (*yaml.Node, error) {
	if depth > maxAliasDepth {
		return nil, fmt.Errorf("line %d: aliases nested too deeply", n.Line)
	}
	if n.Kind == yaml.AliasNode {
		if n.Alias == nil {
			return nil, fmt.Errorf("line %d: unknown alias %q", n.Line, n.Value)
		}
		return resolveAliases(n.Alias, depth+1, budget)
	}
	if *budget--; *budget < 0 {
		return nil, fmt.Errorf("line %d: aliases expand to too many nodes", n.Line)
	}
	out := *n
	out.Anchor = ""
	out.Content = nil
	if n.Kind != yaml.MappingNode {
		for _, c := range n.Content {
			rc, err := resolveAliases(c, depth+1, budget)
			if err != nil {
				return nil, err
			}
			out.Content = append(out.Content, rc)
		}
		return &out, nil
	}

	// A mapping: its own keys win over merged ones, and among several merged mappings
	// (`<<: [*a, *b]`) the earlier wins, as YAML's merge key specifies.
	var merges []*yaml.Node
	seen := map[string]bool{}
	for i := 0; i+1 < len(n.Content); i += 2 {
		k, v := n.Content[i], n.Content[i+1]
		if k.Kind == yaml.ScalarNode && k.ShortTag() == "!!merge" {
			rv, err := resolveAliases(v, depth+1, budget)
			if err != nil {
				return nil, err
			}
			switch rv.Kind {
			case yaml.MappingNode:
				merges = append(merges, rv)
			case yaml.SequenceNode:
				for _, m := range rv.Content {
					if m.Kind != yaml.MappingNode {
						return nil, fmt.Errorf("line %d: a << merge list must hold only mappings", v.Line)
					}
					merges = append(merges, m)
				}
			default:
				return nil, fmt.Errorf("line %d: << must merge a mapping or a list of mappings", v.Line)
			}
			continue
		}
		rk, err := resolveAliases(k, depth+1, budget)
		if err != nil {
			return nil, err
		}
		rv, err := resolveAliases(v, depth+1, budget)
		if err != nil {
			return nil, err
		}
		seen[rk.Value] = true
		out.Content = append(out.Content, rk, rv)
	}
	for _, m := range merges {
		for i := 0; i+1 < len(m.Content); i += 2 {
			if seen[m.Content[i].Value] {
				continue
			}
			seen[m.Content[i].Value] = true
			out.Content = append(out.Content, m.Content[i], m.Content[i+1])
		}
	}
	return &out, nil
}
