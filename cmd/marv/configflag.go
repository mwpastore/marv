package main

import (
	"flag"
	"strings"
)

// configPathsUsage is the -config flag's help, shared by marv and marv probe.
const configPathsUsage = "path to a marv YAML configuration file; repeat to merge several, later files winning (default marv.yaml)"

// configPaths is a repeatable -config flag. With none given, Paths is marv.yaml.
type configPaths []string

func (c *configPaths) String() string { return strings.Join(*c, ",") }

func (c *configPaths) Set(v string) error {
	*c = append(*c, v)
	return nil
}

// Paths returns the files in the order given, or the default.
func (c configPaths) Paths() []string {
	if len(c) == 0 {
		return []string{"marv.yaml"}
	}
	return c
}

func addConfigFlag(fs *flag.FlagSet) *configPaths {
	var c configPaths
	fs.Var(&c, "config", configPathsUsage)
	return &c
}
