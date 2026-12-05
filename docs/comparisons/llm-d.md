# marv vs llm-d

llm-d is a Kubernetes-native distributed inference serving stack: an LLM-aware router (an endpoint picker, EPP) plus KV-cache management, prefill/decode disaggregation, flow control and autoscaling, all for running open models such as vLLM and SGLang on a GPU cluster. marv is a privacy-aware router in front of heterogeneous providers (local servers and cloud APIs). They mostly operate at different layers: llm-d schedules requests across replicas of one model on hardware you run; marv chooses which provider or model should answer at all. For large self-hosted GPU fleets llm-d is in a different league and marv has no equivalent; the two compose rather than compete.

> As of 2026-12-05; llm-d v1.1.0 (latest tag, commit 0682f61, 2026-12-04; `main` read at d394c72); marv e0e4d18.

Scope: the gateway, routing and scheduling layer only. llm-d's model-server images, KV offloading, wide expert parallelism, batch gateway and benchmarking tooling are mentioned only where they bear on routing. The Gateway API Inference Extension from the Envoy side is covered in [envoy.md](envoy.md); this page does not repeat it.

## What llm-d does that marv doesn't

- **Prefix/KV-cache-aware routing across replicas.** The EPP scores replicas with a `prefix-cache-scorer`, approximate by default, or "precise" using KV events from the model servers ([router configuration](https://github.com/llm-d/llm-d/blob/main/docs/architecture/router/configuration.md), [precise-prefix-cache-routing guide](https://github.com/llm-d/llm-d/tree/main/guides/precise-prefix-cache-routing)). Its README reports 3x output throughput and 2x faster TTFT versus round-robin on one Llama 3.1 70B setup (vendor-reported, not reproduced). marv's sticky sessions pin a conversation to one target for locality ([resilience.md](../resilience.md)); it has no view of any KV cache.
- **Load-aware scoring over a pool, plus predicted latency.** Filter, Score, Pick plugin pipeline using queue depth, KV utilization and an online-trained latency predictor for TTFT/TPOT-aware scheduling and admission ([scheduling.md](https://github.com/llm-d/llm-d/blob/main/docs/architecture/router/scheduling.md), [latency-predictor.md](https://github.com/llm-d/llm-d/blob/main/docs/architecture/router/latency-predictor.md)). marv polls llama.cpp slot occupancy and vLLM queue depth per configured provider and opens a breaker; it does not pick among replicas by score.
- **Prefill/decode disaggregation.** Separate prefill and decode instances, with the EPP and a routing sidecar coordinating, KV blocks moved over RDMA via NIXL ([disaggregation docs](https://github.com/llm-d/llm-d/blob/main/docs/architecture/disaggregation/README.md)). Also wide expert parallelism for large MoE models. marv: none.
- **LoRA/adapter awareness.** A `lora-affinity-scorer` prefers replicas with the adapter active or loadable; `InferenceModelRewrite` handles adapter rollouts ([scheduling.md](https://github.com/llm-d/llm-d/blob/main/docs/architecture/router/scheduling.md), [guides](https://github.com/llm-d/llm-d/blob/main/guides/README.md)). marv has no adapter concept.
- **Flow control with priority and fairness.** Per-tenant, per-priority in-memory queues at the router, saturation backpressure, and optional in-flight eviction of negative-priority work ([flow-control.md](https://github.com/llm-d/llm-d/blob/main/docs/architecture/router/flow-control.md)). Queues are not persisted. marv has no queueing; it spills over or fails.
- **Autoscaling integration.** EPP metrics (queue depth, saturation, token backlog, predicted latency) drive KEDA scaling of model-server replicas, including scale-to-zero ([autoscaling docs](https://github.com/llm-d/llm-d/blob/main/docs/architecture/autoscaling/README.md)). marv does not manage capacity.
- **Router HA.** EPP active-passive leader election via a Kubernetes Lease; the docs say switchover takes 10 to 30 seconds, with an optional fail-open to direct backend routing ([router operations](https://github.com/llm-d/llm-d/blob/main/docs/operations/components/router.md)). marv is a single replica.
- **Fleet operations.** Model-server orchestration (LeaderWorkerSet, DisaggregatedSet), blue-green and LoRA rollouts, fast model actuation, pod snapshots, a batch API, multimodal and omni serving, and an experimental stateful Responses API ([guides index](https://github.com/llm-d/llm-d/blob/main/guides/README.md)). None of this exists in marv.
- **Hardware breadth.** NVIDIA, AMD, Intel XPU, Google TPU, x86 CPU and several other vendors are listed as supported ([accelerators.md](https://github.com/llm-d/llm-d/blob/main/docs/getting-started/accelerators.md)); marv only talks HTTP to whatever serves the model.

## At a glance

| Feature | marv | llm-d | Notes/tier |
|---|---|---|---|
| Routing signals: load | Partial: llama.cpp slots, vLLM queue depth, own in-flight count, TTFT, per provider | Yes: queue depth, KV utilization, predicted latency across a pool | llm-d OSS; predicted-latency listed GA in v0.7 news, per-plugin stability unverified |
| Routing signals: KV/prefix cache | No (sticky sessions only) | Yes: approximate and precise (KV-event) prefix scoring | OSS |
| Routing signals: adapters | No | Yes: LoRA affinity scorer | OSS |
| Prefill/decode disaggregation | No | Yes | OSS; needs RDMA-class networking for best results |
| Fallbacks/retries | Yes: pre-first-byte fallbacks, breakers, key rotation ([resilience.md](../resilience.md)) | No router-level retry found; evicted or rejected callers own retry; fail-open on EPP loss | Retries would sit in the proxy; unverified per proxy |
| Flow control/priority | No | Yes: priority bands, fairness, eviction | OSS, feature-gated in EPP config |
| Autoscaling integration | No | Yes: KEDA on EPP metrics | OSS; needs KEDA |
| Multi-provider/cloud routing | Yes: local and cloud targets | No: replicas of self-hosted models only | llm-d does not route to cloud providers (none found in docs) |
| API translation | Yes: Chat, Responses, Messages, streaming, tools ([dialects.md](../dialects.md)) | No: OpenAI-compatible parsing only; no Anthropic translation found | Parser lists `/chat/completions`, `/completions`, `/responses`, `/embeddings`, `/conversations` |
| Endpoints | Chat, Responses, Messages, `count_tokens`, models, `systemone` | OpenAI-style set above; Batch API via batch gateway | OSS |
| Classifier routing | Yes: LLM classifier, virtual models ([virtual-models.md](../virtual-models.md)) | Partial: pool-level model-name routing via IPP; `llm-d-semantic-classifier` is an ecosystem component, features unverified | OSS |
| Capability pruning | Yes: vision, context window, fail-open ([capabilities.md](../capabilities.md)) | No: filters are health, SLO headroom, cache and adapter affinity | OSS |
| Auth/keys | Partial: static keys with `allowed_models`; GitHub SSO for dashboard | Not in the router; delegated to the proxy/gateway (Istio, agentgateway, etc.) | Unverified per proxy |
| Rate limits/budgets | No | No in the router; tenant fairness and priority instead; cost attribution via OpenCost | Not token or dollar budgets |
| Caching | No | No response cache found; KV/prefix caching is a different thing | OSS |
| Guardrails | No | Hook only: IPP can host guardrail/filter plugins; none shipped found | Unverified |
| Local-only/data-locality | Yes: fail-closed `:local-only` ([privacy.md](../privacy.md)) | N/A: all traffic stays in your cluster by construction; no policy engine | Different problem |
| Observability | Prometheus, OTLP traces, decision logs | Prometheus metrics, Grafana dashboards, OpenTelemetry tracing, alert rules | OSS |
| Admin UI | Read-only dashboard | None found; Grafana dashboards only | OSS |
| Control plane | In-memory drains and route overrides (REST, MCP) | Kubernetes CRDs (`InferencePool`, `InferenceObjective`, `InferenceModelRewrite`) | CRD-driven |
| HA | No | Active-passive EPP with leader election | OSS; 10 to 30 s switchover |
| State/storage | None; in-memory | In-memory queues; Kubernetes API for discovery; optional Postgres for the stateful Responses guide | OSS |
| Hardware/platform | Any host; one static binary | Kubernetes plus GPUs/accelerators by default; a no-Kubernetes path exists with gaps | See Licensing and limits |
| Config format | YAML at startup | `llm-d.ai/v1` EPP config YAML, Kubernetes manifests, Helm/Kustomize | v1 alpha deprecated |

## Where marv differs

- **Multi-provider and hybrid routing.** marv picks between local servers and cloud APIs per request; llm-d's scheduling domain is replicas of models you host ([README](https://github.com/llm-d/llm-d/blob/main/README.md)). I found no cloud-provider backend in the docs I read.
- **Dialect translation.** marv translates among OpenAI Chat, Responses and Anthropic Messages ([dialects.md](../dialects.md)) so Claude Code and OpenAI clients can reach the same targets. llm-d's EPP parser is OpenAI-shaped.
- **Privacy enforcement.** `:local-only` and `force_local_only` prune non-local targets and add a hard transport guard that fails closed ([privacy.md](../privacy.md)). llm-d has no equivalent; it assumes everything is already in your cluster.
- **Virtual models and classifier routing**, with capability and health pruning before classification ([virtual-models.md](../virtual-models.md)).
- **Runs without Kubernetes or GPUs.** A single Go binary on a laptop or one box. llm-d does have a no-Kubernetes path (Envoy, EPP and a YAML endpoints file), but it targets vLLM on NVIDIA GPUs in its guide and drops `InferenceObjective` flow control and `InferenceModelRewrite` ([no-kubernetes-deployment.md](https://github.com/llm-d/llm-d/blob/main/docs/infrastructure/no-kubernetes-deployment.md)).
- **Complementary placement.** marv can treat an llm-d gateway as one OpenAI-compatible provider, with `gpu_pool`-style breakers around it. marv's own slot/queue polling would add little in front of an llm-d pool, which already does that better; whether marv's vLLM queue polling works through an llm-d gateway (it would not see per-replica metrics) is unverified.

## Licensing and limits

- **License.** Apache-2.0 (`LICENSE` in the repo; README states it). marv is also Apache-2.0 with no tiers. No paid feature tier exists in the llm-d repository that I found.
- **Governance and backing.** CNCF Sandbox project (accepted March 2026 per the README and a CNCF blog link, not fetched), founded by Red Hat, Google Cloud, IBM Research, CoreWeave and NVIDIA. `MAINTAINERS.md` lists project leads from Google, IBM and Red Hat. Sandbox is the CNCF's earliest stage; it implies no maturity guarantee.
- **Stated maturity.** The README says v1.0 (October 2026) graduates the configuration API to `v1` and calls the stack production-validated on NVIDIA, AMD, Intel GPUs and Google TPUs via vLLM and SGLang. The same docs mark several pieces experimental (predicted-latency "experimental" in the README, P2P KV sharing, the stateful Responses guide), and the router config doc describes feature gates for experimental features and a deprecating `v1alpha1`. Performance numbers in the README are vendor- or partner-reported; I did not reproduce them.
- **Component stability.** `COMPONENTS.md` splits core from ecosystem components; incubation work lives in a separate org with no stability promise. The EPP itself now lives in `llm-d/llm-d-router`, which I did not clone, so plugin-level stability is unverified.
- **Vendor distributions (not llm-d itself).** Red Hat ships llm-d in Red Hat AI on OpenShift, and Google integrates it into GKE (both per the README; vendor pages not fetched). What those packages gate, or add as paid support, is unverified.
- **Backend dependency.** Value depends on model servers (vLLM, SGLang) exposing metrics and KV events; those have their own licenses and release cadence.
- **marv limits.** No KV-aware routing, no disaggregation, no adapter awareness, no flow control, no autoscaling, single replica ([spec.md](../spec.md)).

## Operating footprint

| | marv | llm-d |
|---|---|---|
| Language/runtime | Go, static binary, distroless image | Go EPP, plus a proxy (Istio, Envoy, agentgateway and others), model servers (vLLM/SGLang) and sidecars |
| Required services | None | Kubernetes (reference path), a Gateway API or standalone proxy, an accelerator fleet; KEDA for autoscaling; Prometheus/Grafana for the documented observability |
| HA story | None: single replica, in-memory state | EPP leader election; queued requests lost on crash; 10 to 30 s switchover |
| Config model | `version: 2` YAML, validated at startup, restart to apply | EPP plugin config YAML plus CRDs and Helm/Kustomize guides |
| Admin surface | Loopback listener: metrics, control plane, read-only dashboard | `kubectl`, Grafana, CRDs |
| Startup time / image size | Not documented | Not documented here; model loading dominates, the project has a startup guide |

## Choose llm-d if…

- You run vLLM or SGLang on many GPU replicas and care about TTFT, throughput and cost per token.
- You need prefix/KV-cache-aware routing, prefill/decode disaggregation, LoRA-aware placement or wide expert parallelism.
- You have multiple tenants with priorities and need queueing, fairness and SLO-aware admission at the router.
- You want autoscaling driven by inference signals, on Kubernetes (or a vendor distribution of it).
- You are comfortable operating a CNCF Sandbox project at v1.x with several experimental components.

## Choose marv if…

- Your models are a mix of a few local servers and cloud APIs, and you want one front door.
- Keeping prompts local is a hard rule enforced fail-closed per request or key.
- You need dialect translation (Claude Code, OpenAI-compatible clients) and classifier-based model-tier selection.
- You want one binary on one machine with no Kubernetes, accepting no HA, budgets, rate limits, caching or guardrails.
- You may use both: marv in front for privacy and provider choice, with an llm-d pool as the self-hosted target.

## Sources

Accessed 2026-12-05. Read from a shallow clone of https://github.com/llm-d/llm-d (`main` at d394c72; `v1.1.0` tag resolves to 0682f61, 2026-12-04). Vendor, CNCF, llm-d.ai and blog sites were not fetched, so claims citing them are as stated in the repo README only. The `llm-d-router` repo was not cloned.

- https://github.com/llm-d/llm-d: `README.md`, `LICENSE`, `COMPONENTS.md`, `PROJECT.md`, `MAINTAINERS.md`, `docs/architecture/router/*.md`, `docs/architecture/disaggregation/README.md`, `docs/architecture/autoscaling/README.md`, `docs/operations/components/router.md`, `docs/infrastructure/no-kubernetes-deployment.md`, `docs/getting-started/accelerators.md`, `guides/README.md`, `guides/flow-control/README.md`, `guides/multi-model-routing/README.md`.
- marv: `docs/*.md`, `docs/research/market-survey.md`, `docs/comparisons/envoy.md` at commit e0e4d18.

Unverified: each plugin's stability tier; the semantic-classifier component's capabilities; router-level retries; guardrails or auth in the proxies llm-d recommends; what Red Hat AI and GKE packaging gate; CNCF acceptance date; benchmark numbers; marv's queue polling through an llm-d gateway; LICENSE of the `llm-d-router` repo.
