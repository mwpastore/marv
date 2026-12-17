package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"time"

	"github.com/mwpastore/marv/internal/catalog"
	"github.com/mwpastore/marv/internal/config"
	"github.com/mwpastore/marv/internal/probe"
)

const probeUsage = `usage: marv probe [-config path]... [-timeout d] [-json] [<provider>/<model>...]

Sends a few small real requests to each model's server to find the capabilities
discovery cannot read, and prints the per-model overrides they support as a
providers: fragment of the config. With no model named, probes every model on a
llama.cpp or vLLM provider; a named model may be on any provider whose primary
dialect is openai or anthropic (a provider whose primary dialect is Anthropic
is probed on the Anthropic wire, observing the thinking-form and sampling-
parameter rules). Discovery runs first, as at startup. With several -config
files, probes the merged config, so the fragment leaves out what they already say.
`

func runProbe(ctx context.Context, args []string, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("marv probe", flag.ContinueOnError)
	fs.SetOutput(stderr)
	fs.Usage = func() {
		fmt.Fprint(stderr, probeUsage)
		fs.PrintDefaults()
	}
	var (
		configPaths = addConfigFlag(fs)
		timeout     = fs.Duration("timeout", probe.DefaultTimeout, "limit on each probe request")
		asJSON      = fs.Bool("json", false, "print the full reports as JSON instead")
	)
	if err := fs.Parse(args); err != nil {
		return err
	}

	cfg, err := config.LoadFiles(configPaths.Paths(), config.LoadOptions{})
	if err != nil {
		return fmt.Errorf("config error: %w", err)
	}
	// Discovery logs go to stderr so stdout stays the report.
	logger := newLogger("warn", stderr)
	cat, err := catalog.New(cfg, logger)
	if err != nil {
		return fmt.Errorf("initialize catalog: %w", err)
	}
	initCtx, cancel := context.WithTimeout(ctx, 30*time.Second)
	cat.RefreshAll(initCtx)
	cancel()

	p := probe.New(cfg, cat, *timeout)
	defer p.Close()
	targets, err := p.Targets(fs.Args())
	if err != nil {
		return err
	}
	if len(targets) == 0 {
		return fmt.Errorf("no models to probe: no llama.cpp or vLLM provider lists any (name one as <provider>/<model>)")
	}

	reports := make([]*probe.Report, 0, len(targets))
	failed := 0
	// One model at a time: the probes share the servers' slots with real traffic.
	for _, t := range targets {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		fmt.Fprintf(stderr, "probing %s\n", t.ID)
		r := p.Probe(ctx, t)
		if r.Error != "" {
			failed++
		}
		reports = append(reports, r)
	}

	if *asJSON {
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		if err := enc.Encode(map[string]any{"reports": reports}); err != nil {
			return err
		}
	} else {
		probe.WriteText(stdout, reports)
		fmt.Fprintln(stdout)
		if err := probe.WriteYAML(stdout, reports, time.Now()); err != nil {
			return err
		}
	}
	if failed > 0 {
		return fmt.Errorf("%d of %d models not probed", failed, len(reports))
	}
	return nil
}
