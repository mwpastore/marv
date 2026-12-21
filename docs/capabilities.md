# Capability discovery, gaps and overrides

marv knows what each model can do (vision, tools, structured outputs, reasoning, token limits) and uses it to **prune** targets that cannot serve a request before sending anything. Where it learns this, how you correct it, and how to find what is still unknown are all here.

## Configuration schema

The keys this page covers, with defaults. `<angle brackets>` are placeholders; this is a map of the schema, not a loadable config.

```yaml
# Declared at provider or model level; every field is optional (unset = unknown = fail open)
providers:
  <name>:
    embedded_capabilities: true    # default true; false disables the built-in table for this provider
    default_capabilities: &caps
      vision: <bool>
      tools: <bool>
      structured_outputs: <bool>
      reasoning: <bool>            # "supports thinking at all"; false drops reasoning from cross-dialect translated requests
      thinking_levels: [<none|minimal|low|medium|high|xhigh|max>, ...]
                                   # [] (or [none]) = stated: the model accepts no levels;
                                   # unset = unknown. Translation assumes low, medium, high
                                   # for both stated-empty and unknown
      context_window: <tokens>
      max_input_tokens: <tokens>
      max_output_tokens: <tokens>
      # request forms: shape translated requests only, never reject; unset: model-name rule
      thinking_form: adaptive | manual | none
      sampling_params: <bool>
      output_limit_field: max_tokens | max_completion_tokens
      # OpenAI APIs the model is served on
      chat_completions: <bool>     # false: requests marv would send to the model's
                                   # /v1/chat/completions go to /v1/responses instead,
                                   # translated; unset or true: they do not
      responses_api: <bool>        # false: never sent /v1/responses; unset: marv tries the route
      hosted_tools: [<tool type>, ...]   # any type but function and custom; [] = none,
                                         # unset = unknown (upstream decides)
      context_editing: [<strategy>, ...]  # clear_tool_uses | clear_thinking | compact;
                                         # [] = none, unset = unknown. The provider
                                         # named anthropic defaults to all three;
                                         # discovery reads Anthropic's context_management
                                         # states object; never probed
    models:
      <id or alias>:
        capabilities: *caps        # wins over everything else
        known_as: <real model id>  # identity hint: deployments whose upstream ID
                                   # carries no model name (Azure deployment, gateway
                                   # alias, private fine-tune) declare the model they
                                   # really are; drives the embedded-table lookup and
                                   # the dialect name rules, never sent to clients

virtual_providers:
  <ns>:
    models:
      <name>:
        capabilities_from: <ref>   # simple: <provider>/<model>, default route.target
                                   # complex: <class> | catch_all | <provider>/<model>,
                                   # default none
        capabilities: *caps
```

## Fail open

**Capability checks fail open.** A target is rejected only when a capability or limit is *known* (discovered, declared or taken from the embedded table) to be insufficient. A new or opaque model with unknown metadata is never blocked; if the upstream rejects the request at runtime, marv falls back or relays the upstream error. A virtual model's `catch_all` is never capability-checked at all, with one exception: a `/v1/responses` request is never sent to a `catch_all` target that cannot serve the Responses API ([responses-api.md](responses-api.md)). This is the opposite of `:local-only`, which fails closed ([privacy.md](privacy.md)).

Checks, applied to each concrete candidate:

- an image attachment never goes to a model without vision;
- schema-constrained output never goes to a model declared `structured_outputs: false`. A request *needs* it, in either dialect, when it carries a JSON-schema output format (OpenAI `response_format.type: "json_schema"`; Anthropic `output_config.format.type: "json_schema"` or the deprecated beta `output_format`) or any tool with `strict: true`. Forced tool use is a `tools` requirement only, and OpenAI JSON mode (`json_object`) is not a signal, so models that call tools well are not over-pruned;
- a prompt whose `estimated_input_tokens + effective_max_output_tokens` exceeds the model's context window never goes to it (estimated with `github.com/infinigence/tokenestimate`, plus image token budgets and a safety margin).

## The capability schema

Declared per model under `providers.<p>.models.<id>.capabilities`, or for the whole provider under `default_capabilities`:

| Field | Meaning |
|---|---|
| `vision`, `tools`, `structured_outputs`, `reasoning` | Booleans |
| `thinking_levels` | Ordered subset of `none < minimal < low < medium < high < xhigh < max` that the model accepts on the wire it speaks; `[]` (or `[none]`) states the model accepts no thinking levels |
| `context_window`, `max_input_tokens`, `max_output_tokens` | Token limits |
| `thinking_form` | `adaptive`, `manual` or `none`: how translated requests ask an Anthropic upstream to think |
| `sampling_params` | `false` drops `temperature` and `top_p` from translated requests |
| `output_limit_field` | `max_tokens` or `max_completion_tokens` for OpenAI upstreams |
| `chat_completions` | `false` sends requests for the model's Chat Completions route to `/v1/responses` instead, see [responses-api.md](responses-api.md#models-that-need-the-responses-api). Config only: never discovered, probed or in the built-in table |
| `responses_api`, `hosted_tools` | Responses API support, see [responses-api.md](responses-api.md) |
| `context_editing` | The context-management strategies the model serves natively, over the closed set `clear_tool_uses`, `clear_thinking`, `compact`; `[]` states the model serves none. It never prunes a target — an unknown value routes the carry/emulate/refuse decision, it does not reject a route (see [design/context-management.md](design/context-management.md)) |

```yaml
providers:
  "vllm[yoshi]":
    default_capabilities: {tools: true}
    models:
      qwen3.8-27b:
        capabilities:
          vision: false
          thinking_levels: [low, medium, xhigh]
          max_output_tokens: 147456
```

`reasoning: true` is the "supports thinking at all" gate; `thinking_levels` is never a routing reject signal, only a translation input. An explicit `[]` (or a `none`-only set, which normalizes onto it) states the model accepts no thinking levels; like an unset set, translation then falls back to its per-direction defaults. `reasoning: false` states the upstream accepts no reasoning at all: cross-dialect translation then drops it from the request (`reasoning_effort` toward an OpenAI upstream; `thinking` and `output_config.effort` toward an Anthropic one), silently and without a `thinking_mapping` record.

## Where values come from

## Discovery and the embedded table

Polls `/v1/models` (plus `llama.cpp` `/props` & `/slots`, `vLLM` `max_model_len` + `/metrics` `vllm:num_requests_waiting`, Anthropic, OpenRouter, Mistral, DeepSeek, xAI, Fireworks, Gemini and Cerebras public-endpoint model-list limits & capability flags — decoded leniently per entry so a foreign field shape can never fail discovery; only a list body that decodes to no entries is treated as a non-answer — and `Ollaya` `/metrics` `ollaya_requests_queued`), merges an offline embedded capability table for well-known models (never querying external APIs; matched on the upstream model ID, never an alias name; overridden by provider defaults, runtime discovery, and per-model config, and its token limits are dropped for `local: true` providers or when any of those sets a limit; `embedded_capabilities: false` on a provider turns it off; its values count as *known*, so they can reject a request). marv records where each capability value came from (`embedded_table`, `provider_default`, `discovery` or `model_config`; for the table, the matched rule and its `source` URL): a capability rejection's error text says when the value is from marv's built-in table and how to override it (per-model `capabilities` or `embedded_capabilities: false`) without naming the provider, upstream model or rule, the decision record's `capability_rejections` lists each rejected target with the field, the check's message and that source, and the dashboard shows it per value. It also supports ordered glob aliasing and wildcard passthrough, handles `429` `Retry-After` backoff gracefully, never spends tokens on health probes, and keeps unhealthy models listed with status annotations.

Precedence, lowest to highest: **embedded table < provider `default_capabilities` < runtime discovery < per-model config.** Each resolved value keeps its provenance (`embedded_table` with the matched rule and `source` URL — plus the `known_as` hint it was looked up under, when one replaced the deployment ID — `provider_default`, `discovery`, `model_config`). Provenance never changes which requests are rejected.

What each source can supply:

- **llama.cpp:** `/props` for runtime `n_ctx`, vision modalities and `total_slots`.
- **vLLM:** `max_model_len` from `/v1/models`.
- **Anthropic:** `max_input_tokens` and `max_tokens` from `/v1/models` (cursor pagination followed), plus its `capabilities` object: `image_input`, `structured_outputs`, `thinking` and the thinking `types` it accepts, `effort` levels (`effort.supported` stated false states the model accepts no thinking levels, recorded as a stated-empty set), and `context_management` → `context_editing` per strategy (a states object keyed by the exact wire strings `clear_tool_uses_20250919`, `clear_thinking_20251015`, `compact_20260112`; a stated per-strategy `false` is stated unsupported, not unknown, and the mapped set outranks the provider default). `thinking_form` is derived from those types (`adaptive` when accepted, otherwise `manual` when `enabled` is accepted, `none` when both are stated unsupported).
- **OpenRouter:** the model-wide `context_length` (deliberately not `top_provider.max_completion_tokens`, which is endpoint-scoped and often synthesized), input modalities, supported parameters and `reasoning.supported_efforts`.
- **Mistral:** serves its model list as a bare JSON array (no `data` envelope); `max_context_length` maps to the context window, and its `capabilities` object's plain stated booleans `vision`, `function_calling` and `reasoning` map to Vision / Tools / Reasoning (a stated `false` is vendor knowledge and maps, like any exhaustive enumeration; Mistral publishes no structured_outputs capability marv maps, so that stays unknown). The list's envelope shape is sniffed per response; field interpretation still happens per entry.
- **DeepSeek:** `context_window` and `max_output_tokens` from `/v1/models`, plus its top-level `input_modalities` (contains `image` → Vision, enumerated without it → Vision false, the same exhaustive-enumeration rule as OpenRouter) and `effort.supported_levels` → thinking levels via the canonical scale (`effort.default_level` is not a marv concept).
- **xAI:** `capabilities.reasoning_effort` (the accepted reasoning-effort values) → thinking levels via the canonical scale; `context_length` is already covered by the OpenRouter-shaped field above. `capabilities.default_reasoning_effort` is a default, not a stated set, and stays unmapped.
- **Fireworks:** the undocumented-but-real `GET /inference/v1/models` (authenticated; 401 without a key) carries per-entry `context_length` (already the OpenRouter-shaped window field above), plus top-level plain stated booleans `supports_image_input` and `supports_tools` → Vision / Tools, both directions (a stated `false` is vendor knowledge and maps, like Mistral's). `supports_chat` stays unmapped — no marv capability field exists for chat-gating. Interpretation is shape-keyed, not URL-keyed: any entry carrying these keys is read as stated booleans regardless of host. On the OpenAI wire the list mixes `accounts/fireworks/models/...` and `accounts/fireworks/routers/...` entries and both are kept: routers are invocable invocation recipes and client exposure is already gated by passthrough globs, so filtering discovery would remove callable IDs without a safety gain. (The Anthropic Messages wire is a separate claim: its probe covered `accounts/fireworks/models/...` IDs only, so router IDs there are unverified.) Since `supports_chat` is unread, a non-chat entry stays listed and fails open like any unknown capability.
- **Google Gemini** (`endpoint.engine: gemini`): `inputTokenLimit`, `outputTokenLimit` and `thinking` (mapped to `reasoning` only when stated true) from the native `GET /v1beta/models` on the same host, since the OpenAI-compatibility list states only the ID.
- **Cerebras** (any provider whose `base_url` host is `api.cerebras.ai`; gateway-fronted Cerebras does not get it): the public, unauthenticated `GET /public/v1/models` on the same host is read after the main list succeeds — the provider key is NEVER sent to it. Its stated capability booleans map to Vision (`vision`), Tools (`function_calling`, then `tools`), StructuredOutputs (`structured_outputs` ONLY — `json_mode` is deliberately not a structured-output signal, the same guardrail the spec applies to OpenAI JSON mode) and Reasoning (`reasoning`), both boolean directions; `limits.max_context_length` maps to the context window ONLY (window-only, it never derives an input maximum) and `limits.max_completion_tokens` to the output cap. The main list stays authoritative: only exact-ID matches merge, public-only IDs are not added, a value the main list stated wins, and the public endpoint fills unstated fields only. It is optional metadata: any failure (network error, non-2xx, malformed body) leaves discovery on main-list data alone.
- **The embedded table:** exact model IDs and dated snapshots (no open-ended family wildcards), each citing a vendor source; token limits only for hosted vendor APIs. It is looked up by the *upstream* model ID, never an alias, and never queries an external API with your private model names — unless the model's config entry declares a `known_as` hint, which then replaces the lookup ID (a table miss on the hint is not retried under the deployment name). Its token limits are dropped as a set for `local: true` providers and whenever a higher layer sets any token limit, so limits from different sources never mix. On `local: true` a `known_as` hint never supplies token limits either — the limits are dropped as a set regardless of which ID the lookup ran under, by design, because the served window is a deployment choice.
- Optional vendor fields are decoded leniently, one entry at a time: a foreign value under a key degrades that field only and can never fail a provider's discovery. A list body that is not empty but whose entries cannot be decoded at all (a bare array of strings, non-object members) is treated as a non-answer (discovery error), not an empty catalog; entries that decode but carry no `id` are skipped like any other id-less entry, and a genuinely empty list is fine.

## Overriding

- **Per model or provider:** set the field in config (above). Per-model config wins over everything.
- **`known_as: <real model id>`** on a model entry names the model a deployment really is, for upstream IDs that carry no model name (an Azure deployment, a gateway alias, a privately named fine-tune). Both identity-based mechanisms then recognize the model: the embedded capability table is looked up under the hint (no fallback to the deployment ID on a table miss; a hint matching no rule logs a deduplicated warning, when the embedded table is enabled for the provider), and the three dialect name rules (adaptive thinking, dropped sampling params, `max_completion_tokens`) run against the hinted identity. The hint never replaces the outgoing `model` field and is never serialized to clients. Explicit declarations still win: `capabilities` (and `default_capabilities`) outrank the table, and the declared request forms (`thinking_form`, `sampling_params`, `output_limit_field`) outrank the name rules. On `local: true` a hint never supplies token limits (they are dropped as a set, by design).
- **`embedded_capabilities: false`** on a provider turns the table off for it, the right move for fine-tunes served under their base model's name.
- **Virtual models** may carry a `capabilities` block and `capabilities_from` (a simple model inherits from `route.target` unless it names another `<provider>/<model>`; a complex model inherits only when it names a class, `catch_all` or a `<provider>/<model>`). See [virtual-models.md](virtual-models.md#capabilities-of-a-virtual-model). Setting any token limit there drops inherited table token limits as a set, narrowing `context_window` below an inherited `max_input_tokens` drops the stale `max_input_tokens`, and an override that exceeds an inherited limit logs a deduplicated warning.
- **Request forms** (`thinking_form`, `sampling_params`, `output_limit_field`) only shape *translated* requests: they never reject one and never touch same-dialect passthrough. Unset keeps the name-based rule (adaptive thinking on Claude 4.6 and later, Fable and Mythos; `temperature`/`top_p` dropped for Claude Opus 4.7 and later and every Claude 5 model; `max_completion_tokens` for `o`-series and `gpt-5`), which a deployment name, gateway alias or private fine-tune would not match — declare those request forms explicitly, or set a `known_as` hint (above) so the name rules run against the model the deployment really is.

## Thinking levels

Cross-dialect translation maps a requested thinking level the target does not accept to the **nearest supported level, ties rounded up** (`high` on a model supporting `{medium, xhigh}` becomes `xhigh`; `xhigh` on an undeclared model still becomes `high`). `none` is never a mapping source or target. With no declared set (or a stated-empty set), `low`/`medium`/`high` are the guaranteed defaults in both directions. Every mapping is recorded as `thinking_mapping` (`requested->effective`) on the routing decision and in the debug log. Details in [dialects.md](dialects.md#cross-dialect-translation).

## Seeing why something was rejected

- The client-facing error says when a value came from marv's built-in table and how to override it (per-model `capabilities` or `embedded_capabilities: false`), without naming the provider, upstream model or table rule, since for an aliased model the rule would reveal the upstream ID.
- The routing decision's `capability_rejections` lists each rejected target with the field, the check's message and the source (including rule and URL).
- A table value looked up under a `known_as` hint is recorded with the hint as its provenance `via`, and the dashboard badges it "<attribute> from table via known_as" (hover shows the embedded table rule and the hint).
- The [dashboard](admin.md#capability-gaps) shows the source of every value.

## Gaps

A **gap** is a capability attribute that is still unknown for a model. The dashboard's capability-gaps view classifies them by what the provider's own discovery says: **auto-discoverable** (`auto*`) when the field appeared in the provider's **last successful** discovery sweep's union — at least one entry stated it — but this model's own entry did not state it. The union's sources: the vendor model-list metadata (Anthropic, OpenRouter, Mistral, DeepSeek, xAI, Fireworks), the Gemini native list, Cerebras public metadata, vLLM `max_model_len`, and llama.cpp `/props`. **manual-config-only** when the field is not stated by the last successful sweep's union, or the model is not listed at all, so discovery can never fill it. A model counts as listed when the provider's list names it, or an alias resolves to exactly one model for it, or an ambiguous alias spans several listed models (a collided alias's capabilities resolve from its first hit every sweep); the not-listed cases are routing-tracked rows (`ensureTracked`) and 0-hit aliases. The union is REPLACED wholesale on each successful sweep, so a field stated in an earlier sweep but absent from the last one is manual again; it survives a failed refresh (it keeps the last successful sweep's answer) and spans every discovered entry of the provider, including hidden ones. An optional-metadata probe failure (llama.cpp `/props`, the Gemini native list, Cerebras public metadata) during an otherwise-successful sweep narrows the union to what the model list itself states until that probe recovers. Values filled by the embedded table count as known (they can reject requests), so they are listed separately as **from table**, with the matched rule and a link to its source. The request forms, the Responses API fields and `context_editing` are never listed as gaps: the first fall back to a name rule, the second matter only to providers that serve `/v1/responses`, and `context_editing` never prunes a target.

Because unknown means "fail open", gaps cost you pruning accuracy, not correctness. Fill the ones that matter for models you route to through classifiers.

One measured gap is worth recording on its own: **cache telemetry for local routes**. No local engine sends a prompt-cache header, so on the *headers* side local routes report nothing about what a request read from cache — but the absence is false of *bodies*: all three engines state the counter in the response body (llama.cpp `timings.cache_n`, Ollama `prompt_eval_cached_count`, vLLM `usage.prompt_tokens_details.cached_tokens`), and marv records it on the decision record (`cache_read_tokens`) beside `cleared_input_tokens` when it emulates tool-result clearing — **non-streaming answers only**; extracting the counter from a stream is a deliberate follow-up, not shipped — so the sweep economics get retuned per route from evidence instead of assumption ([design/context-management.md](design/context-management.md), WI-16).

## Probing for overrides

`marv probe` fills the manual-config-only gaps by asking the servers. It loads the config, runs one discovery sweep, then sends a few small real requests to each model, straight to its server on the provider's primary wire — OpenAI chat completions, or the Anthropic Messages API for a provider whose primary dialect is Anthropic (no routing) — and prints what each check saw, the changes it would make with what each newly prunes, and a `providers:` fragment to paste into the config.

```bash
marv probe -config marv.yaml                         # every model on a llama.cpp or vllm provider
marv probe -config marv.yaml 'vllm[yoshi]/qwen3.8-27b'   # named models, on any provider whose primary dialect is openai or anthropic
marv probe -config marv.yaml -json                   # the full reports
kubectl -n marv exec deploy/marv -- marv probe -config /etc/marv/marv.yaml   # in the pod, with its keys
```

Given several `-config` files, it probes the config they merge to, so the fragment leaves out whatever any of them already says. To keep a fragment as a file of its own that is replaced whole on each probe (`-config base.yaml -config probed.yaml`), probe the base file alone, so the fragment is complete.

It spends tokens and takes server slots while it runs, so it runs only when you ask for it, one model at a time, and never on its own. Hosted providers publish their own model lists, so they are probed only when named.

A value is suggested only from evidence that cannot mislead: a capability shown working, or a request refused for the capability under test after a baseline request to the same model succeeded. A 200 without a completion, as some gateways send for an error, is not an answer. Anything else stays unknown, since a wrong `false` prunes a target and unknown fails open:

| Field | Set when | Left unknown when |
|---|---|---|
| `tools` | a tool is called (`true`); a request with tools is refused (`false`) | it answers without calling the tool |
| `structured_outputs` | the answer conforms to a strict schema (`true`); it does not, or is refused (`false`) | the answer is cut off |
| `vision` | it answers with the word for a test image's colour (`true`); an image is refused (`false`). Not probed where discovery reads it | any other answer |
| `reasoning` | a reasoning field or a reasoning-token count comes back (`true`); neither does, by default or at effort `high` (`false`, as served) | a `<think>` or `</think>` tag comes back in the content |
| `thinking_levels` | the levels accepted, where a made-up level is refused | a made-up level is accepted (nothing is validated), or any level fails other than by refusal, or every level is refused (the probe never suggests a stated-empty set) |
| `thinking_form` | on the Anthropic wire: exactly one thinking form is accepted and the other is refused, and it is not the one the name rule picks or the one declared | the endpoint takes both forms, refuses both, the name rule cannot be read, or a request fails other than by refusal |
| `output_limit_field` | only one field caps a one-token answer, and it is not the one the name rule picks or the one declared | neither does |
| `sampling_params` | `temperature` and `top_p` are refused (`false`), or accepted where `false` is declared (`true`); on the Anthropic wire, also where the name rule would drop them and the server accepts (`true`), or would send them and the server refuses (`false`) | a request fails other than by refusal |
| `responses_api` | `/v1/responses` answers (`true`) or is 404/405 (`false`) | |
| `hosted_tools` | never: the list is closed, so one tool tested says nothing about the others it would admit or prune | always; what `web_search` did is reported |
| `context_editing` | never: discovery from the Models API is exact and free, and no probe beats it — a refusal probe cannot tell *accepted* from *ignored* (failing in the direction that wrongly suppresses emulation), a report probe's negative is ambiguous (`applied_edits` is absent both when unsupported and when the trigger never fired), and a compaction probe costs ≥50,000 input tokens. A wrong capability only picks carry, emulate or refuse; it never prunes | always |
| `max_output_tokens` | the largest output budget accepted, when it is below the context window less the prompt | the server accepts or clamps any value, or accepts the context window less the prompt (no cap); or the context window is unknown |

The baseline also settles the output-limit field every request carries (`max_completion_tokens` where `max_tokens` is refused), and the output cap is found next, so that no check asks for more than the server takes. The cap search streams and hangs up once a request is accepted, so it costs no generation.

A provider whose primary dialect is Anthropic is probed on the Anthropic wire instead: small `/v1/messages` requests, with marv's own Anthropic conventions, observe the two Anthropic-dialect name rules — the thinking form (an adaptive block vs. a manual budget, `thinking_form`) and whether non-default `temperature` and `top_p` are taken (`sampling_params`) — and a disagreement with the name rule is reported the same way, as above. Nothing else is probed there, and the on-demand-only rule is unchanged: the Anthropic-wire probe runs only when you ask for it, never automatically and never in CI.

A suggestion never covers a discovered value, which discovery re-reads on every poll: where the probe disagrees, it says so in a note. A value the probe agrees with is left out. A `max_output_tokens` on a model whose other limits come from the embedded table restates them, because the table's limits are dropped as a set. The fragment is keyed by the name marv exposes (the alias, where one applies), and each block is headed by a comment naming what was left unknown.

The exit status is non-zero when any model could not be probed (unhealthy, not on a probed wire, its baseline request failed, or the probe was interrupted); the others are still reported.
