# OpenAI Responses API

`POST /v1/responses` is served alongside Chat Completions, as a relay only. Because it is the one endpoint where the *upstream* can hold state (stored responses, conversations, built-in tools), it has more rules than the others. The rule behind them: **marv records where upstream state lives, never what it contains; `/v1/responses` is never translated.**

## Configuration schema

The keys this page covers, with defaults. `<angle brackets>` are placeholders; this is a map of the schema, not a loadable config.

```yaml
providers:
  <name>:
    default_capabilities:          # or models.<id>.capabilities
      chat_completions: true | false  # false: requests marv would send to the model's
                                      # /v1/chat/completions go to /v1/responses instead;
                                      # unset (default) or true: they do not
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

## Models that need the Responses API

Some OpenAI models cannot do everything on Chat Completions. Since GPT-5.4 that endpoint rejects function tools combined with a reasoning effort; from GPT-5.6 it also rejects tools with no effort set; some models (GPT-6 Astra, GPT-6.1 Sol and later Astra and Sol models) cannot turn reasoning off, so tools never work there; and the Pro and Codex models are not on it at all. `chat_completions: false` lets Chat Completions, Messages and `/v1/systemone` clients use them:

```yaml
providers:
  openai:
    models:
      gpt-6.2-sol:
        capabilities:
          chat_completions: false   # or in default_capabilities, for every model
```

- **One route.** Every request marv would send to the model's `/v1/chat/completions` goes to `/v1/responses` instead, whether or not it uses tools, so a conversation never changes route. (A Messages client is still passed through to a provider that also speaks `anthropic`.) marv acts only on the declaration: it does not try one route and then the other. `/v1/responses` clients are relayed as before.
- **Stateless.** marv always sends `store: false`, whatever the client asked, and refuses to send a translated request without it. The state memory below never learns anything from these requests.
- **Refused.** `n` above 1, `stop` (and Anthropic `stop_sequences`), audio input and output, `logprobs`, `web_search_options`, tools, tool choices and response formats of other types than functions, text and JSON, and the legacy `functions` fields and `function` role have no equivalent, and leaving one out would change what the client gets back. Like any request that cannot be translated, it moves on to the next candidate and gets `400` if none can take it.
- **Dropped.** `seed`, `presence_penalty`, `frequency_penalty`, `logit_bias` and `prediction` only tune an answer. They are left out, with a debug log line.
- **Adjusted.** An output limit below 16 is raised to 16, the API's minimum. `temperature` and `top_p` are left out at their default of 1, which some models reject; other values are sent unless `sampling_params: false`. `strict` is sent as `false` where a tool or schema leaves it unset, as Chat Completions means it. A `user` or tool-call ID over 64 characters is replaced by a hash.
- **Reasoning is carried between turns.** OpenAI returns it encrypted, for the client to send back with tool results, and marv does that for clients that do not know the format. It goes back only to the provider it came from; OpenAI ignores reasoning made by a different model.
  - *Messages clients* get it as the `signature` of a `thinking` block, which they return unmodified. The block's text is empty unless the request asks for `thinking.display: "summarized"`, which makes marv request a reasoning summary. marv removes these blocks (their signatures start with `marv.reasoning.`) from any request it sends to an Anthropic upstream, `count_tokens` included, so a conversation can move to a Claude model. One moved from marv to Anthropic directly is rejected there until the client drops its earlier thinking.
  - *Chat Completions clients* have no field for it, so marv remembers it in process, per virtual key and provider, under the answer's first tool call: for 24 hours, up to 20,000 answers or 64 MiB of reasoning, and not across a restart. Reasoning behind an answer without tool calls is not kept.
  - Where it is missing, the model just continues without it. If the upstream refuses it, marv asks once more without it, and forgets it for a Chat Completions client. A Messages client keeps sending it from its own history, so each later turn of that conversation costs one extra upstream request; use keys of one OpenAI organization per provider.
- **Needs** a provider that speaks `openai`. `chat_completions: false` with `responses_api: false` is a config error. It cannot be set on a virtual model, only on its targets. Classifier calls ignore it and still go to `/v1/chat/completions`, so use a classifier model that is served there.

## Only `POST /v1/responses` is served

`GET /v1/responses/{id}`, cancel and the input-items endpoints are not, so `background: true` is refused with `400`.

## Server-held state goes back to where it was created

`previous_response_id`, `conversation` and `item_reference` refer to state the upstream holds under the account of the key that created it. marv remembers, per virtual key, which target and provider key served each stored response, its last output items and each conversation it relays, and sends a request that continues one back there:

- **Same key.** On a provider with several `keys`, the follow-up uses the key that created the state, even while that key is cooling down, and no other key is tried. The state belongs to the key, not the model, so a follow-up that names another model of the same provider is pinned too.
- **Virtual models.** A follow-up that asks for a virtual model (or that a rule or `routing.catch_all` sends to one) goes straight to the target that holds its state: no classification, no fallbacks, and the sticky session is neither read nor written. This happens only when that virtual model is configured to route to the target (as a primary, fallback or local fallback of its route, `catch_all` or classes, or of a virtual model those name). State therefore never reaches a target the requested model could not, so removing a model from a key's `allowed_models` also ends follow-ups to its targets through other models, and switching mid-conversation to a virtual model without that target gets the `400` below instead of being sent back. `allowed_models`, `:local-only`, and the capability checks on the target still apply.
- **No other target can serve it.** When that target is unhealthy or its key is rate limited, the client gets that failure rather than another target's answer. A `:local-only` follow-up to state held by a non-local target is refused with `403`. These errors do not name the target.
- **What marv does not know.** The memory is in process, bounded by `responses_state`, and lost on restart. It is learned only from answers marv relayed (a response's ID and last items, unless the response was not stored or failed; its conversation; and a `previous_response_id`, `conversation` or last `item_reference` an upstream accepted). A request that continues state marv does not know is handled as it always was: on a virtual model it is refused with `400` (as is state whose target the virtual model does not route to), and on a concrete model it goes out with the provider's keys in rotation, so keys of a provider used that way should belong to one upstream account/project.
- **Anonymous access.** With `allow_anonymous: true` every unauthenticated caller is the same virtual key, so they share one memory: any of them that knows a response ID is routed by it.
- **First-token deadline.** marv's token estimate cannot see the stored history. When the upstream reported the size of the state being continued, that size is added to the visible estimate. Otherwise the deadline assumes the target's input window when that is known, capped at 128k tokens (at most 64s more at the default `ttft_per_1k_tokens`, so a stalled model still falls back), or the visible estimate if that is larger.

An entry's `responses_state.ttl` restarts each time it is written. At `max_entries` the least recently used entry is dropped, and a follow-up to that state is then state marv does not know; `marv_response_state_evictions_total` counts these. `0` means the default for either setting.

**`item_reference`.** Clients such as the Vercel AI SDK, with its default settings, resend the whole conversation and name earlier output by `item_reference`. marv sends such a request where the last item it knows is held, looking at the last 16 named. It remembers at most two items per stored response, its last one and, if that is a tool call the client runs, the last that is not, so a client that names only other items is not followed. Each counts toward `max_entries`.

Such a conversation stays with its target, like any other that continues server-held state. For a virtual model that should keep choosing (classify again, escalate, fall back), have the client resend the items themselves with `store: false`, for that SDK `providerOptions.openai.store`. The SDK then drops the model's reasoning between turns unless the request also asks for it encrypted, with `include: ["reasoning.encrypted_content"]`.

## Streaming

OpenAI opens a stream with `response.created`/`response.in_progress` before generating. marv keeps holding its response through those, so the first-token deadline and pre-commit fallback still apply to a model that stalls after them. A `response.failed` (or `error`) event before any output falls back like any other model error; one after output has been relayed is recorded as a failure, not a success. A non-streaming `2xx` whose body has `status: "failed"` falls back the same way and is relayed only if nothing else succeeds. Content TTFT is measured on the first non-empty `.delta` event.

## Hosted tools

`web_search*` and `mcp` tools make the upstream itself contact the network, so `:local-only` requests that carry them are refused with `403`. Outside `:local-only`, `capabilities.hosted_tools` lists the built-in tool types a model supports on its provider (every tool `type` other than `function` and `custom`, which the client runs itself), and a `/v1/responses` request using a type outside the list is pruned from that model. An entry also covers the spellings that extend it with an underscore, so `web_search` covers `web_search_preview` and `web_search_2025_08_26`. `hosted_tools: []` means none are supported; leaving it unset means unknown, and the upstream's own error is relayed. Hosted tools also count as plain tool use for the `tools` capability.

## Response model

Also rewrites the `model` nested in `response.*` SSE events.

## Audit

Decision records carry `endpoint`, so Responses and Chat Completions traffic (both `client_dialect=openai`) can be told apart. A request steered by server-held state carries `state_pin`: `key`, `target` or `target+key`. One refused because marv cannot route to its state carries `state_refusal`: `unknown`, `not_routed` (marv knows the target, but the virtual model does not route to it) or `item_reference` (named only that way, and marv knows none of the items). Both are also counted ([observability.md](observability.md)).
