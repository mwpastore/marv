package probe

import (
	"fmt"
	"io"
	"regexp"
	"strconv"
	"strings"
	"time"

	"go.yaml.in/yaml/v4"
)

// WriteText writes each report as the checks it ran, then the changes it would
// make and what they newly prune.
func WriteText(w io.Writer, reports []*Report) {
	for i, r := range reports {
		if i > 0 {
			fmt.Fprintln(w)
		}
		fmt.Fprintf(w, "%s  upstream=%s\n", r.Model, r.UpstreamID)
		if r.Error != "" {
			fmt.Fprintf(w, "    not probed: %s\n", r.Error)
		}
		for _, c := range r.Checks {
			v := show(c.Value)
			if c.Unknown {
				v = "unknown"
			}
			fmt.Fprintf(w, "    %-19s %-16s %s\n", c.Field, v, c.Observed)
		}
		for _, n := range r.Notes {
			fmt.Fprintf(w, "    note: %s\n", n)
		}
		if r.Error != "" {
			continue
		}
		if len(r.Changes) == 0 {
			fmt.Fprintln(w, "    no changes: the probe agrees with what marv already knows")
			continue
		}
		for _, c := range r.Changes {
			from := "unknown"
			if c.Current != nil {
				from = fmt.Sprintf("%s [%s]", show(c.Current), c.Source)
			}
			fmt.Fprintf(w, "    set %s: %s -> %s\n", c.Field, from, show(c.Value))
			if c.Prunes != "" {
				fmt.Fprintf(w, "        newly prunes %s\n", c.Prunes)
			}
		}
	}
}

// WriteYAML writes the suggested overrides as a providers: fragment of marv's
// config, each block headed by where its values came from and what the probe
// left unknown.
func WriteYAML(w io.Writer, reports []*Report, now time.Time) error {
	byProvider := map[string][]*Report{}
	var order []string
	for _, r := range reports {
		if r.Suggested == nil {
			continue
		}
		if _, ok := byProvider[r.Provider]; !ok {
			order = append(order, r.Provider)
		}
		byProvider[r.Provider] = append(byProvider[r.Provider], r)
	}
	if len(order) == 0 {
		return nil
	}
	fmt.Fprintln(w, "providers:")
	for _, p := range order {
		fmt.Fprintf(w, "  %s:\n    models:\n", key(p))
		for _, r := range byProvider[p] {
			body, err := flowLists(r.Suggested)
			if err != nil {
				return err
			}
			fmt.Fprintf(w, "      %s:\n", key(r.Name))
			fmt.Fprintf(w, "        # Probed %s with marv probe.%s\n", now.Format("2006-01-02"), unknowns(r))
			fmt.Fprintln(w, "        capabilities:")
			for _, line := range strings.Split(strings.TrimRight(string(body), "\n"), "\n") {
				fmt.Fprintf(w, "          %s\n", line)
			}
		}
	}
	return nil
}

func unknowns(r *Report) string {
	var u []string
	for _, c := range r.Checks {
		if c.Unknown {
			u = append(u, c.Field)
		}
	}
	if len(u) == 0 {
		return ""
	}
	return " Left unknown: " + strings.Join(u, ", ") + "."
}

// flowLists marshals v with its lists inline, as hand-written configs spell them.
func flowLists(v any) ([]byte, error) {
	var n yaml.Node
	if err := n.Encode(v); err != nil {
		return nil, err
	}
	var walk func(*yaml.Node)
	walk = func(n *yaml.Node) {
		if n.Kind == yaml.SequenceNode {
			n.Style = yaml.FlowStyle
		}
		for _, c := range n.Content {
			walk(c)
		}
	}
	walk(&n)
	return yaml.Marshal(&n)
}

// key renders a map key, quoted unless it is a plain name that every YAML reader
// takes as a string: provider names carry brackets, and a bare true, no, ~ or 8
// is not a string to a YAML 1.1 reader.
func key(s string) string {
	if !plainKey.MatchString(s) || yaml11Keyword[strings.ToLower(s)] {
		return strconv.Quote(s)
	}
	return s
}

var (
	plainKey      = regexp.MustCompile(`^[A-Za-z_][A-Za-z0-9_./-]*$`)
	yaml11Keyword = map[string]bool{
		"true": true, "false": true, "yes": true, "no": true, "on": true, "off": true,
		"y": true, "n": true, "null": true,
	}
)

func show(v any) string {
	switch t := v.(type) {
	case nil:
		return "-"
	case []string:
		if len(t) == 0 {
			return "none"
		}
		return strings.Join(t, ",")
	}
	return fmt.Sprint(v)
}
