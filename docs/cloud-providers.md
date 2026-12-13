# Cloud providers and models

How marv talks to hosted APIs (Anthropic, OpenAI, Google Gemini, OpenRouter, xAI, Groq, Mistral, DeepSeek, Cerebras, Together, Fireworks, anything OpenAI-compatible) and how their models appear to clients. For self-hosted servers see [local-providers.md](local-providers.md).

## Configuration schema

The keys this page covers, with defaults. `<angle brackets>` are placeholders; this is a map of the schema, not a loadable config.

```yaml
providers:
  <name>:                          # see the provider-name table below; any other ID also works
    endpoint:
      base_url: <url>              # default from the name for the providers in the table below;
                                   # required otherwise; a trailing / or /v1 is dropped
      engine: gemini               # default for name google and for any base_url on
                                   # generativelanguage.googleapis.com; see Google Gemini below
      dialects: [<dialect>, ...]   # openai | anthropic | typesafe, primary first, no duplicates
                                   # default [openai]; name anthropic -> [anthropic];
                                   # name typesafe or engine ollaya -> [typesafe];
                                   # names deepseek and fireworks -> [openai, anthropic];
                                   # typesafe cannot be combined with another dialect
      dialect_base_urls:           # default none (name deepseek injects its anthropic base);
                                   # an entry you write always wins
        <non-primary dialect>: <url>
      dialect_auth:                # bearer | x-api-key | both; default inferred per dialect:
        <dialect>: <style>         # openai -> bearer; anthropic -> x-api-key, or both when
                                   # the primary dialect is not anthropic
    local: false                   # default false (cloud)
    keys: [<secret>, ...]          # default none (keyless); several rotate; ${env.VAR} expands
    discover_interval: 30s         # default 30s: how often the model list and health are polled
    passthrough: [<glob>, ...]     # default none: no upstream model is exposed to clients
    aliases:                       # default none; ordered, first match wins
      - {match: <glob>, as: <name>}
    default_capabilities: {...}    # for every model of the provider; see capabilities.md
    models:
      <upstream-id or alias>:
        capabilities: {...}        # per-model overrides; see capabilities.md
    embedded_capabilities: true    # default true; false disables the built-in capability table
```

## Providers

A provider is a named upstream under `providers:`. Wire settings live under `endpoint`; defaults follow the **provider name**:

| Provider name | `endpoint.dialects` | `endpoint.base_url` |
|---|---|---|
| `anthropic` | `[anthropic]` | `https://api.anthropic.com` |
| `openai` | `[openai]` | `https://api.openai.com` |
| `google` | `[openai]` | `https://generativelanguage.googleapis.com/v1beta/openai` (see [Google Gemini](#google-gemini)) |
| `openrouter` | `[openai]` | `https://openrouter.ai/api` |
| `typesafe` | `[typesafe]` | `https://api.typesafe.ai` (see [typesafe.md](typesafe.md)) |
| `xai` | `[openai]` | `https://api.x.ai` |
| `groq` | `[openai]` | `https://api.groq.com/openai` |
| `mistral` | `[openai]` | `https://api.mistral.ai` |
| `deepseek` | `[openai, anthropic]` | `https://api.deepseek.com` (anthropic: `https://api.deepseek.com/anthropic`) |
| `cerebras` | `[openai]` | `https://api.cerebras.ai` |
| `together` | `[openai]` | `https://api.together.xyz` |
| `fireworks` | `[openai, anthropic]` | `https://api.fireworks.ai/inference` |
| anything else | `[openai]` | required |

```yaml
providers:
  anthropic:
    keys: ["${env.ANTHROPIC_API_KEY}"]
    passthrough: ["claude-*-5-5"]
  google:
    keys: ["${env.GOOGLE_API_KEY}"]
    passthrough: ["gemini-4-neon"]
  openrouter:
    keys: ["${env.OPENROUTER_API_KEY}"]
    passthrough: ["qwen/qwen3.8-27b"]
  groq:                           # a named OpenAI-compatible host needs only a key
    keys: ["${env.GROQ_API_KEY}"]
  my-gateway:                     # any other OpenAI-compatible host
    endpoint: {base_url: https://llm.internal.example.com}
    keys: ["${env.GATEWAY_API_KEY}"]
```

The other OpenAI-compatible names above default to `endpoint.dialects: [openai]` and bearer auth (DeepSeek and Fireworks are the exception: `[openai, anthropic]`, see [Anthropic Messages endpoints](#anthropic-messages-endpoints-deepseek-fireworks)). Two serve the OpenAI-compatible API under a path prefix, which the base-URL default already accounts for: Groq under `/openai` and Fireworks under `/inference`. A trailing `/v1` on any `base_url` is trimmed, so `https://api.groq.com/openai/v1` and `https://api.groq.com/openai` are the same provider.

A Cerebras provider whose `base_url` host is `api.cerebras.ai` additionally gets the vendor's public model-metadata endpoint (`GET /public/v1/models`, unauthenticated — the provider key is never sent there) merged into discovery: it fills capability flags and token limits the bare authenticated list does not state, values the main list stated win, and any failure of it is ignored. A Cerebras reached through a gateway does not get the merge (see [capabilities.md](capabilities.md)).

`local` defaults to `false`: a provider is non-local unless it says otherwise, which is what makes [`:local-only`](privacy.md) fail closed. A provider named after a cloud endpoint (any row in the table above) must not also say `local: true` without stating its own `endpoint.base_url`: the name would silently resolve to the public cloud URL while the privacy machinery treats it as on-prem, so startup rejects it.

## Google Gemini

marv talks to the Gemini API through its OpenAI-compatibility layer. A provider named `google` needs only a key; any other provider name whose `base_url` is on `generativelanguage.googleapis.com` behaves the same, because `endpoint.engine` defaults to `gemini` for that host. Set `endpoint.engine: gemini` yourself when the API is reached through another host, such as a gateway.

```yaml
providers:
  google:
    keys: ["${env.GOOGLE_API_KEY}"]
    passthrough: ["gemini-4-neon", "gemini-3.8-flash"]
```

What the engine does:

- **Bare model IDs.** Gemini lists every model as `models/<id>`; marv drops the prefix, so `passthrough`, aliases and route targets name `gemini-4-neon` and clients call `google/gemini-4-neon`.
- **Limits from the native model list.** The compatibility list states nothing but the ID, so marv also reads `GET /v1beta/models` on the same host (derived from a `base_url` ending in `/openai`, sent with `x-goog-api-key`) for `inputTokenLimit`, `outputTokenLimit` and `thinking`. It is optional: if it fails, discovery carries on without it.
- **Thought signatures on tool calls.** Gemini 3 and later answer `400` ("Function call is missing a thought_signature") when the first tool call of an assistant turn comes back without the signature Gemini issued for it. The signature rides in `tool_calls[].extra_content.google.thought_signature`, which the Anthropic and Responses wire formats cannot carry and many OpenAI clients drop, and a conversation that started on another model never had one. For each such turn marv sends the placeholder Gemini documents for this case, `skip_thought_signature_validator`. A signature the client does send is passed through untouched. This is one of the two places where a same-dialect request body is changed beyond `model` (the other is the rejected-field scrub below). Google notes that skipping validation may reduce answer quality across tool steps, so an OpenAI-dialect client that echoes `extra_content` back gets the best results.
- **Rejected request fields are dropped.** The compat layer answers `400` ("Invalid JSON payload received. Unknown name ...") on top-level request fields it does not know, and ten OpenAI Chat Completions fields were confirmed to trip it by a live authenticated probe: `store`, `logprobs`, `top_logprobs`, `seed`, `frequency_penalty`, `logit_bias`, `prediction`, `functions`, `function_call` and `prompt_cache_key`. The engine drops them from every Gemini-bound chat-completions body (field audit 2026-12-13, issue #112; the audit supersedes community-reported 400s, two of which — `presence_penalty` and `parallel_tool_calls` — the layer now accepts). Every drop is logged at debug level naming the request and the fields. Since issue #115, marv's own Responses API translator also omits `prompt_cache_key` when translating a request for a Gemini target, so the scrub only ever sees that field in client-forwarded bodies. Note the semantic consequence for legacy fields: a client that sends OpenAI's legacy `functions`/`function_call` loses tool calling on a Gemini provider — the request proceeds with a prose answer instead of the vendor's 400 — and `logit_bias` is silently ignored; use `tools`/`tool_choice` for Gemini-bound models. Fields the probe confirmed **known** are never dropped, even when a model gates them: `presence_penalty` and `n` answer a model-capability 400 ("... is not enabled for this model"), and `parallel_tool_calls`, `stop`, `user`, `modalities`, `audio`, `stream_options`, `service_tier`, `temperature`, `top_p` and both `max_tokens` spellings are accepted — a vendor error on those surfaces rather than being silently scrubbed.

The engine requires `openai` as the primary dialect. Gemini does not serve the Responses API; `/v1/responses` requests are translated to Chat Completions as for any such provider ([responses-api.md](responses-api.md)), and declaring `default_capabilities: {responses_api: false}` skips the occasional probe. `reasoning_effort` is passed through as sent, and the accepted values differ by model (`gemini-4-neon` takes `none`, `low`, `medium`, `high` and `xhigh`); declare `thinking_levels` per model if translated requests should be mapped onto them ([capabilities.md](capabilities.md)).

## Anthropic Messages endpoints (DeepSeek, Fireworks)

DeepSeek and Fireworks serve the Anthropic Messages API natively (probe-verified 2026-12-13), so a provider named after either defaults `dialects: [openai, anthropic]` with no extra configuration:

- **DeepSeek** serves it at `https://api.deepseek.com/anthropic`; the name default injects `endpoint.dialect_base_urls: {anthropic: https://api.deepseek.com/anthropic}` (an explicit `base_url` other than the cloud default, or a `dialects` list without `anthropic`, suppresses the injection). The native `deepseek-*` model IDs are first-class; `claude-*` aliases map server-side. Thinking is on by default and can be disabled per request, and `count_tokens` returns real counts. An anthropic-first DeepSeek provider (`dialects: [anthropic, ...]`) must state `endpoint.base_url: https://api.deepseek.com/anthropic` itself: without it the injected entry would target the primary dialect and startup rejects it. Stating the anthropic URL suppresses the injection (the base no longer equals the cloud default), and a provider that also serves the OpenAI dialect adds `dialect_base_urls: {openai: https://api.deepseek.com}` to put that dialect back on the OpenAI base.
- **Fireworks** serves it at `https://api.fireworks.ai/inference/v1/messages`, the same base as its OpenAI endpoint, so no dialect base override exists. Models must be Fireworks resource names (`accounts/fireworks/models/...`), `max_tokens` is required, thinking is on by default with a documented thinking-budget-to-effort mapping, and `count_tokens` 404s — marv falls back to its own estimate.

Declaring the dialect moves Anthropic-dialect traffic from marv-translated to native passthrough: marv-side thinking-level mapping and error normalization do not apply on that path. Both vendors map effort/thinking server-side and return Anthropic-shaped error envelopes, so both losses are mitigated. Both accept `x-api-key` and bearer auth, so no `dialect_auth` entry is needed. (xAI is excluded: its endpoint is undocumented and its error envelopes are not Anthropic-shaped.)

## Addressing

Every model marv exposes, whether real, aliased, passed through or [virtual](virtual-models.md), has a mandatory `<provider>/` prefix: `anthropic/claude-opus-5-5`, `openrouter/qwen/qwen3.8-27b`, `virtual/coder`. The provider is parsed at the **first `/`** only, so multi-slash upstream IDs (OpenRouter's `qwen/qwen3.8-27b`, HuggingFace-style IDs) survive intact. Provider IDs may contain alphanumerics and `-`, `_`, `.`, `[`, `]`.

## Keys

- List zero or more upstream `keys` per provider; `${env.VAR}` is expanded in any scalar, and an unset or empty variable fails startup (write `$${env.VAR}` for the literal text).
- With several keys marv rotates them, puts a key that gets a `429` into a cooldown (honouring `Retry-After` / `retry-after-ms`), and quarantines one that gets `401`/`402`.
- A provider with no `keys` is keyless (typical for local servers). The client's virtual-key header is always stripped before forwarding.

## Passthrough

Nothing from a cloud provider is exposed to clients unless you ask. `passthrough` lists glob patterns of upstream model IDs that clients may then call directly under `<provider>/<upstream_id>`:

```yaml
anthropic:
  passthrough: ["claude-*-5-5"]
```

A model that is not passed through but is referenced in a route, fallback, classifier or catch-all is still health-checked, it just is not listed to clients (for example `openrouter/moonshotai/kimi-k3.1-pro` used only as a fallback).

### Serving-tier variants (`base:tier`)

Aggregators, notably OpenRouter, list *variants* as separate IDs (`vendor/model:free`, `vendor/model:nitro`, ...) that select a different serving tier of the same model. marv treats a discovered `<model>:<suffix>` whose base is itself discovered on the same provider as a variant of it (stacked suffixes like `a:free:online` resolve transitively; the reserved modifier token `:local-only` is never a variant identity).

- **Exposure is glob-scoped.** Only a *wildcard* passthrough glob naming the base exposes its variants. An exact `passthrough:` entry stays a precise enumeration and never drags in every `:suffix` sibling upstream publishes (paid add-ons, fail-open tiers, different parameter sizes).
- Exposed variants carry `marv_variant_of` in [`GET /v1/models`](model-list.md), linking them to their exposed base model (never to an unexposed base, never for an aliased model whose upstream ID stays hidden, and suppressed for keys whose `allowed_models` cannot see the base).
- A variant routes as a plain passthrough to the raw upstream ID, may be used verbatim as a route, classifier or fallback target or in `allowed_models`, and inherits any capabilities override configured on its base.
- Capability *detection* is unchanged: known aggregator routing tags (`:free`, `:nitro`, ...) are stripped for the embedded-table lookup, and other suffixes stay capability-neutral (fail open).
- **`:batch` is not a variant.** IDs tagged `:batch` (`vendor/model:batch`, also stacked as in `model:batch:free`) are for the upstream's separate batch endpoint and do not answer the inference routes marv serves. Discovery drops them: no passthrough wildcard exposes them, they are absent from `GET /v1/models`, and a route, classifier or fallback target naming one fails verification as not listed by the provider.

## Aliasing

Ordered, first-match-wins glob aliases per provider (a list, so there is no map-ordering nondeterminism):

```yaml
"strata[yoshi]":
  aliases:
    - match: "qwen3.8-flash-next*"
      as: "qwen3.8-flash-next"
```

If several live upstream models on one provider collide onto the same alias, marv surfaces a warning and an ambiguity status instead of silently flipping targets. An aliased model's real upstream ID is never shown to clients.

## Health and rate limits

Hosted providers are health-checked without spending tokens (reachability and `/v1/models` presence; marv never sends a synthetic completion). Live traffic feeds passive health: `401`/`402`/`403` quarantine a key, `429` backs off per `Retry-After`, `5xx`/`529` count against the model. Unhealthy models stay listed with a status annotation, see [model-list.md](model-list.md). Breakers and spillover: [resilience.md](resilience.md).

## Capabilities of cloud models

marv ships an offline table of well-known hosted models (vision, tools, structured outputs, reasoning, token limits) and also reads vendor model lists (Anthropic's `/v1/models`, OpenRouter's, Gemini's native list, Cerebras's public list) when it can. It also reads Fireworks' undocumented `/inference/v1/models` (per-entry `context_length`, `supports_image_input`, `supports_tools`) on the OpenAI wire; see [capabilities.md](capabilities.md) for the mapping, for why its `routers/...` entries are kept on that wire, and for the one operational consequence of what it does *not* map: `supports_chat` is unread, so a non-chat entry stays listed and fails open. Anything it gets wrong can be overridden per provider or model.

## Cross-dialect use

A client speaking the OpenAI dialect can use an Anthropic-only provider and vice versa; marv translates. See [dialects.md](dialects.md). OpenRouter also documents an Anthropic Messages endpoint under the same base URL; `configs/real-world.yaml` keeps `endpoint.dialects: [openai, anthropic]` for it commented out, because it has not been tested against non-Anthropic models.
