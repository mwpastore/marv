# OpenAI Responses API

`POST /v1/responses` is served alongside Chat Completions, as a relay only. Because it is the one endpoint where the *upstream* can hold state (stored responses, conversations, built-in tools), it has more rules than the others. The rule behind them: **marv records where upstream state lives, never what it contains; `/v1/responses` is never translated.**

## Configuration schema

The keys this page covers, with defaults. `<angle brackets>` are placeholders; this is a map of the schema, not a loadable config.

```yaml
providers:
  <name>:
    default_capabilities:          # or models.<id>.capabilities
      responses_api: true | false  # false: never sent /v1/responses; unset (default): asked
      hosted_tools: [web_search, ...]   # built-in tool types (web_search also covers
                                        # web_search_preview, ...); [] means none;
                                        # unset (default) means unknown
    keys: [<secret>, ...]          # follow-ups to stored state are pinned to the key that created it

server:
  response_model_mode: requested   # requested (default) | upstream; also applies to the
                                   # "model" inside response.* events
  allow_anonymous: false           # default false; anonymous callers share one state memory

responses_state:                   # read at startup
  ttl: 720h                        # default 720h (30 days, as long as OpenAI keeps a stored response)
  max_entries: 50000               # default 50000; an entry is a few hundred bytes
```

## Overview

A request is passed through unchanged, with the model rewritten, to a provider that speaks the `openai` dialect, at that provider's own `/v1/responses` route. It is never translated to Chat Completions or Anthropic Messages, so nothing a Responses API server does (stored responses, conversations, built-in tools, `store`) is ever approximated or dropped. Routing for this endpoint considers only:

- providers that speak `openai` (`endpoint.dialects` includes it); others are pruned, as for any request that needs a native dialect, and
- models whose `responses_api` capability is `true` or unset; `responses_api: false` prunes the model for every `/v1/responses` request.

A request that names a model that cannot serve it directly gets a `400` saying that `/v1/responses` requests are relayed only to upstreams that serve the OpenAI Responses API and are not translated, and that `/v1/chat/completions` or `/v1/messages` serve that model. Behind a virtual model such a target is skipped and the next candidate is tried; if no target of the virtual model could ever serve the request (none serves the Responses API, or none that does supports the built-in tools it uses) the answer is a `400` saying so, and if one could but is unavailable it is `503`, as for any request. An unknown model that the top-level `routing.catch_all` would send to a model that does not speak `openai` gets `404`, as an unknown model on any endpoint the catch_all cannot serve does. Request inspection reads `input` (a string or items, including images, tool calls and tool outputs), `instructions`, `max_output_tokens`, a `text.format` of type `json_schema` and `strict: true` tools, so virtual-model routing, capability pruning, `:local-only` and sticky sessions work as for Chat Completions. Before the request leaves marv a last check refuses to send it anywhere but an `openai` provider's `/v1/responses` URL.

## Finding out whether the route is served

Speaking `openai` does not imply it: many OpenAI-compatible servers serve only Chat Completions. Declare `responses_api: false` in the provider's `default_capabilities` (or a model's `capabilities`) and marv never sends that model a `/v1/responses` request; `responses_api: true` records that the route is served. Left unset, marv asks: a `404`/`405` from `/v1/responses` does not count against the model's or the provider's health, logs a one-time `responses_endpoint_unsupported` warning per provider, and moves the request on to the next candidate unchanged. With no other candidate the upstream's `404`/`405` is relayed. marv does not remember the answer: the next request asks the route again, so an upgraded server is noticed at once and a declaration in config is the only way to stop asking.

## Only `POST /v1/responses` is served

`GET /v1/responses/{id}`, cancel and the input-items endpoints are not, so `background: true` is refused with `400`.

## Server-held state goes back to where it was created

`previous_response_id`, `conversation` and `item_reference` refer to state the upstream holds under the account of the key that created it. marv remembers, per virtual key, which target and provider key served each stored response and conversation it relays, and sends a request that continues one back there:

- **Same key.** On a provider with several `keys`, the follow-up uses the key that created the state, even while that key is cooling down, and no other key is tried. The state belongs to the key, not the model, so a follow-up that names another model of the same provider is pinned too.
- **Virtual models.** A follow-up that asks for a virtual model (or that a rule or `routing.catch_all` sends to one) goes straight to the target that holds its state: no classification, no fallbacks, and the sticky session is neither read nor written. This happens only when that virtual model is configured to route to the target (as a primary, fallback or local fallback of its route, `catch_all` or classes, or of a virtual model those name). State therefore never reaches a target the requested model could not, so removing a model from a key's `allowed_models` also ends follow-ups to its targets through other models, and switching mid-conversation to a virtual model without that target gets the `400` below instead of being sent back. `allowed_models`, `:local-only`, and the capability checks on the target still apply.
- **No other target can serve it.** When that target is unhealthy or its key is rate limited, the client gets that failure rather than another target's answer. A `:local-only` follow-up to state held by a non-local target is refused with `403`. These errors do not name the target.
- **What marv does not know.** The memory is in process, bounded by `responses_state`, and lost on restart. It is learned only from answers marv relayed (a response's ID, unless the response was not stored or failed; its conversation; and a `previous_response_id` or `conversation` an upstream accepted), and never from an `item_reference`. A request that continues state marv does not know is handled as it always was: on a virtual model it is refused with `400` (as is state whose target the virtual model does not route to), and on a concrete model it goes out with the provider's keys in rotation, so keys of a provider used that way should belong to one upstream account/project.
- **Anonymous access.** With `allow_anonymous: true` every unauthenticated caller is the same virtual key, so they share one memory: any of them that knows a response ID is routed by it.
- **First-token deadline.** marv's token estimate cannot see the stored history. When the upstream reported the size of the state being continued, that size is added to the visible estimate. Otherwise the deadline assumes the target's input window when that is known, capped at 128k tokens (at most 64s more at the default `ttft_per_1k_tokens`, so a stalled model still falls back), or the visible estimate if that is larger.

An entry's `responses_state.ttl` restarts each time it is written. At `max_entries` the least recently used entry is dropped, and a follow-up to that state is then state marv does not know; `marv_response_state_evictions_total` counts these. `0` means the default for either setting.

Clients that send `item_reference` (the Vercel AI SDK does by default) work through a virtual model only if they resend the items themselves: set `store: false`, for that SDK as `providerOptions.openai.store`.

## Streaming

OpenAI opens a stream with `response.created`/`response.in_progress` before generating. marv keeps holding its response through those, so the first-token deadline and pre-commit fallback still apply to a model that stalls after them. A `response.failed` (or `error`) event before any output falls back like any other model error; one after output has been relayed is recorded as a failure, not a success. A non-streaming `2xx` whose body has `status: "failed"` falls back the same way and is relayed only if nothing else succeeds. Content TTFT is measured on the first non-empty `.delta` event.

## Hosted tools

`web_search*` and `mcp` tools make the upstream itself contact the network, so `:local-only` requests that carry them are refused with `403`. Outside `:local-only`, `capabilities.hosted_tools` lists the built-in tool types a model supports on its provider (every tool `type` other than `function` and `custom`, which the client runs itself), and a `/v1/responses` request using a type outside the list is pruned from that model. An entry also covers the spellings that extend it with an underscore, so `web_search` covers `web_search_preview` and `web_search_2025_08_26`. `hosted_tools: []` means none are supported; leaving it unset means unknown, and the upstream's own error is relayed. Hosted tools also count as plain tool use for the `tools` capability.

## Response model

Also rewrites the `model` nested in `response.*` SSE events.

## Audit

Decision records carry `endpoint`, so Responses and Chat Completions traffic (both `client_dialect=openai`) can be told apart. A request steered by server-held state carries `state_pin`: `key`, `target` or `target+key`. One refused because marv cannot route to its state carries `state_refusal`: `unknown`, `not_routed` (marv knows the target, but the virtual model does not route to it) or `item_reference`. Both are also counted ([observability.md](observability.md)).
