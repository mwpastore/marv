# Comparisons with other gateways

How marv stacks up against other self-hostable AI/LLM gateways, **gateway features only**. These pages lead with what the other product does that marv does not, and say which of those features are open source and which sit behind a paid license, a hosted control plane or a database requirement.

They were researched from public sources on 2026-12-05. Each page lists its sources and marks anything it could not confirm as *unverified*; several vendor sites were unreachable from the research environment, so read the "Sources" section before relying on a specific claim, and check the product's current docs before deciding.

| Product | License of the core | Short version |
|---|---|---|
| [LiteLLM](litellm.md) | MIT; `enterprise/` code needs a paid license | Far broader: about 170 providers, budgets, rate limits, caching, guardrails, HA, a read/write UI. Needs Postgres for keys, spend and the UI. |
| [Bifrost](bifrost.md) | Apache-2.0; Enterprise edition is closed | Broader: more endpoints, budgets, rate limits, semantic cache, MCP gateway. Clustering/HA, guardrails, RBAC/SSO are Enterprise. |
| [Portkey](portkey.md) | MIT gateway; hosted control plane and paid tiers | Broader, but budgets, rate limits, semantic cache, logs and RBAC need the hosted control plane or paid plans. "Self-hosted" is a hybrid that calls out to Portkey. |
| [Envoy AI Gateway](envoy.md) | Apache-2.0 throughout | The stronger choice for a shared, multi-tenant, HA gateway on Kubernetes: token rate limits, mTLS/JWT/OIDC, retries, circuit breaking. Not an LLM router in marv's sense. |

## What the pages agree on

- **marv does not do** spend or budget tracking, per-key rate limits, response caching, content guardrails or PII filtering, endpoints beyond chat/Responses/Messages/`count_tokens`/`systemone`, multi-replica HA (it is a single replica with in-memory state), or a write-capable UI.
- **marv is built for** fail-closed `:local-only` routing, LLM-classifier routing with capability pruning, awareness of local servers' slots and queues, sticky sessions with escalation, and running as one static binary with no database.
- For most general-purpose, multi-tenant or HA needs, each page recommends the other product. marv fits when a hard local-only guarantee and local/cloud routing matter more than the missing features, and it can sit beside or behind any of them.

Other candidates not yet covered: TensorZero, Kong AI Gateway, vLLM Semantic Router, llm-d, Helicone. OpenRouter is hosted only and so out of scope.
