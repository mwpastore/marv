# Design: provider-side context management (roadmap 28)

**Status:** designed and scoped, not built. The owner answered every open question on 2026-12-21, including the four refinements a first review raised (section 10). Read from `internal/proxy`, `internal/dialect`, `internal/catalog`, `internal/config`, [spec.md](../spec.md), [dialects.md](../dialects.md) and [capabilities.md](../capabilities.md) on 2026-12-21, and measured against an ad-hoc fake-upstream test (section 3) — deliberately not called a *probe*, which means something specific here ([capabilities.md](../capabilities.md#probing-for-overrides)).

Roadmap item 28, Now. Work items WI-14 (carry), WI-15 (capability), WI-16 (emulate) in [work-items-now.md](../work-items-now.md).

## 1. What the feature is

*Context management* means the API deleting dead weight from a conversation before the model reads it, and reporting what it freed. Three strategies exist on the wire today, all Anthropic-shaped:

| Strategy | What it removes | Requires `anthropic-beta` |
|---|---|---|
| `clear_tool_uses_20250919` | the content of old `tool_result` blocks, oldest first; optionally the `tool_use.input` that produced them | `context-management-2025-06-27` |
| `clear_thinking_20251015` | `thinking` blocks from earlier assistant turns | `context-management-2025-06-27` (shared with the row above) |
| `compact_20260112` | whole earlier turns, replaced by a summary the provider writes | `compact-2026-01-12` (its own header) |

They are requested by a top-level `context_management: {edits: [...]}` on `POST /v1/messages`, gated by the header column above, and answered by a top-level `context_management: {applied_edits: [...]}` on the response — the report only, never the edited content, and the key is **absent** when the trigger did not fire. Streaming carries the report in the final `message_delta` event. `clear_thinking` must be listed **first** when combined with another edit. ([Anthropic: context editing](https://platform.claude.com/docs/en/build-with-claude/context-editing), [compaction at a threshold](https://platform.claude.com/docs/en/build-with-claude/compaction-threshold).)

OpenAI's counterpart is a top-level `context_management: [{type: "compaction", compact_threshold: N}]` on `/v1/responses` plus a standalone `POST /v1/responses/compact`, returning an **encrypted, opaque** item the client must replay verbatim. `/v1/responses` is relay-only in marv, so none of it is marv's problem today ([responses-api.md](../responses-api.md)).

Two reasons this is worth marv's attention rather than a passthrough footnote:

- **It works, and the cheap version is the proven one.** Anthropic reports a 29% improvement from context editing alone and 39% combined with the memory tool, and an 84% token reduction in a 100-turn search evaluation ([Anthropic: context management](https://www.anthropic.com/news/context-management)); *their pages do not define the performance metric beyond "performance", so read those as vendor-reported magnitudes, not a coding benchmark.* At the same granularity as marv would act, the one published head-to-head ([arXiv 2508.21433](https://arxiv.org/abs/2508.21433)) found deterministic observation masking **halved cost while matching LLM summarization's solve rate** on SWE-bench Verified across five model configurations.
- **It is the only lever that exists for a local upstream.** llama.cpp, vLLM and Ollama have no server-side context management at all, so a long agentic session against `llamacpp[box]` can only shrink itself through client-side compaction — a model call that loses detail. Router-side clearing gives the homelab the same win without a model call, and shortens the prefill marv's slowest targets pay, which is where this item started.

**Audience (owner, 2026-12-21):** Chat-Completions-only clients are first-class. That is what forces section 6: a client that can only speak the OpenAI wire can never send these fields, and "then speak `/v1/messages`" is not an answer.

## 2. What the code does today

marv already made the decision that matters most, correctly. [spec.md §Lossless Same-Dialect Passthrough](../spec.md) requires a shared-dialect request to pass through with only `model` and auth headers rewritten "so vendor/beta fields (`cache_control`, extended thinking signatures, `reasoning_effort`, custom sampling params) survive intact", and [research/adversarial-review.md](../research/adversarial-review.md) records the same problem and its resolution. The code matches: the same-dialect path byte-patches the `model` string span (`rewriteJSONModel`, `internal/proxy/proxy.go:2100-2115`, called at `:549`) instead of re-serialising, and [dialects.md](../dialects.md) documents the exceptions (foreign reasoning blocks stripped for an Anthropic upstream; the Gemini field scrub and thought-signature repair).

The translated path was never specced for this and is struct-typed: `internal/dialect/openai_to_anthropic.go` unmarshals into a request struct and rebuilds, so any field the struct does not name is gone. `anthropic-beta` reaches the upstream only on the non-translated path (`internal/proxy/proxy.go:2359-2369` is the non-translated branch); a translated Anthropic request gets marv's own default `anthropic-version: 2023-06-01` and no beta header at all (`:680-685`). And the name is absent from marv's vocabulary: inside `internal/`, `context_management` appears exactly once, as a category Anthropic's Models API reports and marv deliberately does not map (`internal/catalog/vendor_model_lists.go:141-146`).

## 3. Measured behaviour

A local marv built from `main` was pointed at a fake `/v1/messages` upstream that records the exact body and headers marv sends and answers with an `applied_edits` report (usage fixture: `input_tokens 1234`, `output_tokens 5`, both cache fields `0`). Same conversation, four tool-use/result pairs, both paths:

| | native `/v1/messages` | translated `/v1/chat/completions` |
|---|---|---|
| routing decision | `client_dialect=anthropic, translated=false` | `client_dialect=openai, translated=true` |
| `context_management` reached upstream | yes, byte-intact | **no** |
| `anthropic-beta` reached upstream | yes | **no**, though the client sent it |
| upstream's `applied_edits` reached client | yes, top level | **no**, and no OpenAI-side equivalent |
| usage reaching the client | the four Anthropic fields as sent | `prompt/completion/total_tokens` only |

The usage row deserves precision rather than a headline. Translation collapses Anthropic's usage into the OpenAI shape (`internal/dialect/openai_to_anthropic.go:616-626`, streaming twin `internal/dialect/stream_anthropic_to_openai.go:329-343`): `prompt_tokens` is the sum of input, cache-write and cache-read counts, and cache reads surface again as `prompt_tokens_details.cached_tokens` **only when non-zero** — so what is lost is the split and the cache-write count, not the total.

Two conclusions. An Anthropic-dialect client — Claude Code is the obvious one — gets the whole feature through marv today, unmodified. An OpenAI-dialect client loses the request *and* the header *and* the receipt, silently, which is out of step with how marv treats every other drop (`OnDroppedParams` names dropped fields, `OnThinkingAdjustment` records `requested->effective`, the Gemini scrub logs).

## 4. The decision: carry and emulate are different features

| | **Carry** (WI-14) | **Emulate** (WI-16) |
|---|---|---|
| Who does the work | the upstream provider | marv, before dispatch |
| Works for | any route whose capability names the strategy | every route the capability does not name as native, whose `mode` permits emulation |
| Strategies | all three | `clear_tool_uses_20250919` only |
| Needs a model call | no | no (deterministic; section 6) |
| Cost to build | small: translation, header pairing, logging | medium: a policy, defaults, reporting |

Keeping them separate is load-bearing, because the answers differ per strategy:

- **Carry a strategy wherever the resolved capability names it.** A client that asked for a provider feature should get it, or a reason it did not. On the translated path this means teaching `openai_to_anthropic.go` to map `context_management` (the OpenAI wire has no such field, so it arrives in a Chat Completions body, which is what an SDK does when a user passes extra params) and forwarding `anthropic-beta` there too.
- **Emulate tool-result clearing only.** `clear_thinking` is excluded for a documented reason, not a hunch: Anthropic states that *including* the strategy without an explicit `keep` forces `{thinking_turns: 1}` on **every** model, overriding models that otherwise keep all prior thinking — so a router injecting it would change model behaviour and cut cache hits. LiteLLM does not emulate it either; its docs mark it "coming soon" and say the polyfill skips it and logs nothing ([LiteLLM: Claude Code context management](https://docs.litellm.ai/docs/claude_code_context_management)).
- **Compaction is a different feature, not a smaller one.** It needs a summary model (a second model call on the request path — exactly the model-in-the-router idea this design rejects), a `trigger.value` of at least 50,000, and on the OpenAI side an opaque block whose replay depends on provider-held state. Carry it; never fake it.

### 4.1 One rule, applied per requested edit

The capability answer, not the provider name, is the sole arbiter. For each entry in the client's `edits`:

1. **Carry** — the resolved `context_editing` names the strategy *and* the path can express it (same-dialect relay, or a translated mapping that exists). The forwarded body keeps the entry.
2. **Emulate** — otherwise, if the strategy is `clear_tool_uses_20250919` and the route's mode permits emulation: marv applies the equivalent itself (section 6) and **removes that entry from the forwarded body**, so the upstream cannot act on it a second time.
3. **Refuse** — otherwise: a 400 naming the edit and the reason, the same "complex refusal names the model only when the caller named it" restraint used elsewhere. Nothing is ever dropped quietly.

Rule 3 closes the case a first review caught — `clear_thinking` aimed at a local route, or any edit on a route where emulation is off. It also settles the owner's answer on the awkward route: **Anthropic behind a gateway that strips the header or rejects the field emulates** — once the route's `context_editing` resolves to no native support, via discovery or the per-model override (a mirroring gateway whose discovery says native carries under rule 1). That is why the arbiter is the capability and not the provider name; it is why `context_editing` has to be overridable per model ([LiteLLM documents](https://docs.litellm.ai/docs/claude_code_context_management) Azure having `compact-2026-01-12` stripped, and Bedrock Invoke taking only `clear_tool_uses_20250919` and `compact_20260112` — vendor-reported, unverified here).

Two clarifications the rule needs to be implementable:

- **`mode` gates emulation only, never carry.** A route set to `off` still carries whatever the capability names. And when the route resolves to `on` — operator setting or client modifier — emulation runs **even when the client sent no `edits` at all**, as though a default `clear_tool_uses` ask had been made. That is the case an operator turns it on for: a Chat-Completions client that cannot ask.
- **The rule is evaluated per concrete candidate,** because capabilities resolve per concrete model and a virtual model may mix a native primary with a local fallback. A candidate that can neither carry nor emulate the requested edits is skipped with a decision-record reason (a skip on a *known* mismatch, not a prune on an unknown one, so P3 is untouched), and the 400 is returned only when no surviving candidate can serve the edit.
- **Rule 3 is a second documented exception to `catch_all`'s never-capability-checked guarantee** (the first is `/v1/responses`, [capabilities.md](../capabilities.md)): a `catch_all` is never pruned for an unknown capability, but a request whose edits *no* candidate can serve gets the named 400 even when the only candidate is a `catch_all` — the refusal names the edit, not the route.

## 5. Capability: `context_editing` (WI-15)

```yaml
providers:
  anthropic:
    default_capabilities:
      context_editing: [clear_tool_uses, clear_thinking, compact]
```

- **Shape:** a pointer to a list of strategy names, exactly like `hosted_tools` (`internal/config/types.go:353-359`) — a closed set where one entry says nothing about the others, `nil` unknown, stated-empty means none.
- **Precedence and provenance:** the existing chain, embedded table < provider `default_capabilities` < runtime discovery < per-model config.
- **Defaults:** all three for the `anthropic` provider; unset elsewhere; per-model override can state fewer (section 4.1).
- **Fail open, in the sense that matters here (P3):** an unknown value **never rejects or prunes a route**. Unknown means *no native support is known*, which routes the decision to rule 2 or rule 3 of section 4.1 — it does not mean "relay the field as sent", which is not even possible on a translated path. The lossless-passthrough invariant is untouched where it still applies: a same-dialect body whose edits are carried — or that carries none — is forwarded with the client's entry intact.
- **It is a capability, not a dialect declaration.** Declaring `anthropic` in `endpoint.dialects` silently flips translated traffic to native passthrough and loses capability shaping and error normalisation — the issue #109 lesson. `context_editing` changes what a body carries and nothing about how traffic is dispatched, and a test pins that.

### 5.1 Can this capability be probed?

Three candidate designs, and the answer is that discovery beats all of them.

| | Signal | Cost | Why it does or does not work |
|---|---|---|---|
| **Discovery from the Models API** | Anthropic reports `context_management` in `ModelCapabilities` as a states object keyed by the exact wire strings — `{supported, clear_tool_uses_20250919:{supported}, clear_thinking_20251015:{supported}, compact_20260112:{supported}}` — and it discriminates: of the 14 models `GET /v1/models` returned on 2026-12-21, `claude-opus-4-5-20251101` and `claude-haiku-4-5-20251001` report `compact_20260112: {supported: false}` while every other strategy is true everywhere. marv already parses that object, maps four members (`image_input`, `structured_outputs`, `effort`, `thinking`) and leaves `context_management` unread (`internal/catalog/vendor_model_lists.go:142-153`) | zero — the object is already polled, same path as `thinking_form` (issue #34) | **Chosen.** Caveat: it declares vendor support, not route support, so a gateway that strips the header still needs the per-model override |
| **Refusal probe** — send the edit with its beta header; a 400 naming the field or header means false | matches the house style (`thinking_levels` and `thinking_form` prove by refusal, as does `sampling_params`) | one small request per model | Rejected: *accepted* may mean *ignored*. Anthropic does not promise to reject a field it does not implement, and a gateway may strip it silently. That fails in the dangerous direction — a false `true` suppresses emulation on a route that needs it |
| **Report probe** — synthetic tool-use conversation with a low trigger, then look for `applied_edits` | the strongest signal available | a tool-shaped body per model per provider, and it costs real tokens | Rejected: **the negative is ambiguous.** Absent report means either "unsupported" or "trigger not met" (the key is absent by design when the trigger does not fire), and marv's probe table requires a crisp signal on both sides |
| `compact_20260112` at all | — | a ≥50,000-input-token request that also writes a summary | Not probeable in practice. Not worth any of that |

The deciding argument for not spending tokens here is the **asymmetry of being wrong**: a capability mismatch never prunes a target (P3), and only picks carry, emulate or refuse. A wrongly-stated `true` surfaces as an upstream 400, which marv relays or falls back from like any other upstream error. Cheap to be wrong is a strong reason to stay silent.

So: **resolution order is per-model config > discovery > provider `default_capabilities` > unknown, and the capability is never probed** — recorded in the probe column of [capabilities.md](../capabilities.md) as *never*, with the ambiguity and the asymmetry as the stated reasons.

That live check also settles the shape question an earlier draft left open: discovery is **per-strategy**, in the same `{supported: …}` form `effort` and `thinking` already use, so for Anthropic the provider default is a fallback rather than the primary source, and a stated `false` means *stated unsupported* (route it to emulate-or-refuse), not unknown. One drift note: the object now carries eleven members — `async_tools` is newer than the code comment — so that comment's catalogue is slightly stale.

## 6. Emulation rules (WI-16)

Boring on purpose.

**Which bodies.** Chat-shaped ones: `/v1/chat/completions` and `/v1/messages`. `/v1/responses` is out of scope entirely — it is relay-only, and `item_reference` and encrypted compaction items make rewriting unsound. On the Anthropic wire the targets are `tool_result` blocks (with `tool_use.input` as the optional input side); on the OpenAI wire they are `role: "tool"` messages matched by `tool_call_id`, with `tool_calls[].function.arguments` as the input side. `status: "running"` exists only on the Anthropic wire; the OpenAI path has no equivalent and needs no carve-out.

**What changes.** Message count, role order and ids are untouched. Only the content of the selected tool results changes, to one fixed marker (`[tool result cleared by marv context management]`, defined once and part of marv's documented output vocabulary), plus emptied tool inputs when the client asked for `clear_tool_inputs`. Never touched: the newest completed tool result (the one the model is about to answer), a `status: "running"` call, a result whose original content is under ~48 bytes (clearing those saves less than the marker explains), or a block that already carries the marker.

**Determinism, and its honest limit.** The pass is a pure function of the incoming request plus the route's configuration: the same body in produces the same body out, so a replay after a restart is byte-identical and no state is needed, which is what keeps this item out of WI-09's dependency graph. **That buys idempotence, not monotonicity across a conversation.** The keep window slides, so a result kept on turn *t* becomes eligible on turn *t+1*, and clearing it rewrites a prefix the provider has already cached: that request pays a full cache rewrite. This design does not pretend otherwise, and it does not claim "once cleared, always cleared" — a stateless marv cannot know a block was cleared earlier when the client resends the original, which is what every agent loop does.

What bounds each sweep's *cost* is the economic floor below: a pass runs only when the emulatable mass outside the keep window clears it, so any sweep that does run frees at least the floor, and the two are combined as `max(client clear_at_least, route floor)`. **It does not bound how often sweeps run.** The pass is stateless and the client resends the original, so on a tool-heavy transcript that has passed the percentage gate the estimate and the emulatable mass both stay above their thresholds and every subsequent turn sweeps, until the deferred cleared-id cache below lands. Whether a 12%-of-window gain outweighs the cache rewrite it triggers is an assumption imported from the 128k measurement, not something the floor proves.

> **The trade-off, stated plainly.** The only way to make sweeps rare *and* byte-stable is to remember which tool-result ids were cleared, so later requests stay identical until the next deliberate sweep — which is what [LiteLLM's polyfill](https://docs.litellm.ai/docs/claude_code_context_management) and pi's `pi-context-steward` extension do. That is session state, and durable session state is WI-09. The owner chose stateless determinism for the first cut; a bounded session-scoped cleared-id cache is the obvious follow-up once 15(b) lands, and it is the one change that would let the defaults get more aggressive.

### Defaults: cache-aware, and different per route

Clearing old history invalidates a prompt cache, and a refill can cost more than the tokens it removes. **Every engine has one**, so the axis is not whether a route can lose a cache but what a refill costs and who is billed for it: llama.cpp ships `cache_prompt` **enabled** and reuses "the common prefix... only the suffix that differs" ([server README](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)); vLLM has had automatic prefix caching **on by default** since V1 (`enable_prefix_caching: bool = True`) and states the rule verbatim — *"a prompt that differs at one token recomputes that block and every block after it, even if the later text is identical"* ([docs](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/)); Ollama returns `prompt_eval_cached_count` on every response ([api.md](https://github.com/ollama/ollama/blob/main/docs/api.md)). All three are prefix-keyed, so a mid-history clear forfeits hits everywhere; only the currency differs — a managed refill is billed, a local one is GPU seconds nobody invoices. vLLM's own guidance is the append-don't-rewrite rule this design inherits: keep earlier messages token-identical, add at the end.

And because clients resend the originals, a stateless sweep re-clears the same mass turn after turn: **the refill recurs and the saving is never banked**, locally as much as in the cloud. That is what makes the default below a live question rather than a settled one ([Decisions](#10-decisions)).

| | Managed route (refill is billed) | Local route (refill is GPU time) |
|---|---|---|
| Fires when | estimated context ≥ 85% of the usable window **and** the emulatable mass clears the floor below | emulatable mass clears the floor |
| Clears down to | ~35% of the window | ~40% |
| Keeps | newest 3 tool results | newest 3 |
| Skips the sweep if | frees < 12% of the window | frees < 2,000 tokens |

Window comes from the resolved `context_window` / `max_input_tokens` and `internal/tokenest`'s existing estimate; no new measurement machinery. The floor sets the *minimum gain per sweep*; it does not pace the 85% gate, because a transcript that passes it stays there — see the determinism section above, and note that this is the specific reason the cleared-id cache is the first thing worth adding once WI-09 exists. Newest-3 survives from Anthropic's default because that is roughly how much of a tool history an agent re-reads; it is a route-tunable, not a truth. Which column a route uses is derived from the provider with a per-route override, because a cloud route behind a fronting cache, a local route running with `--cache-reuse` on, or Anthropic reached through something that drops `cache_control` all change the arithmetic. These thresholds came from a public measurement at a 128k budget with small run counts, so they ship as a starting point, and section 7's fields plus the engine counters below are what retunes them from evidence.

Two things make the local column less generous than it first looks, and one makes it much better:

- **The refill is not free, and it is not invisible either.** All three engines report what a request actually read from cache: llama.cpp `timings.cache_n` in every response, Ollama `prompt_eval_cached_count` (with `prompt_eval_duration` defined as time on *uncached* tokens), vLLM `usage.prompt_tokens_details.cached_tokens` under `--enable-prompt-tokens-details`. [capabilities.md](../capabilities.md) records nothing about cache telemetry on local routes today; the fact it needs (added under its Gaps section as part of WI-16) is that the absence is true of **headers** only — no local engine sends one — and false of **bodies**; marv can measure the cost of its own sweep per route instead of assuming it.
- **`--cache-reuse` is the case where clearing is nearly free.** llama.cpp's `--cache-reuse N` (default **0 = off**) removes a chunk from the middle of the cached prompt and shifts the KV back into place rather than recomputing it; its benchmark deletes a mid-prompt paragraph and re-evaluates **1 token instead of 1,187** ([#31621](https://github.com/ggml-org/llama.cpp/pull/31621)). A tool-result clear is exactly that shape. So "local first" survives as *a route configured for mid-prompt deletion*, not as a property of local routes: vLLM has no equivalent, and [#34757](https://github.com/ggml-org/llama.cpp/pull/34757) disables cache-reuse on recurrent/hybrid models as unsound.

## 7. Reporting

- **Anthropic-dialect responses:** Anthropic's own shape — top-level `context_management.applied_edits`, and in the final `message_delta` when streaming. Section 3 shows the native path already relays it untouched, so this covers only responses marv synthesised or translated.
- **OpenAI-dialect responses:** the same key on a **non-streaming** response only when the request asked for the feature (its modifier, or its own `context_management` field). Strict SDK response validators reject unknown top-level fields, and a client that asked is by definition not surprised by it. Streaming responses, and every response to a client that did not ask, carry headers and the decision record only — the OpenAI stream protocol has no slot for it. Operator `mode: on` does **not** count as the client asking; it earns the header, not the body field.
- **Always:** `X-Marv-Context-Management: cleared=<n>;tokens=<n>`, plus `cleared_tool_uses`, `cleared_input_tokens` and `context_source` (`native` | `emulated`) on the decision record, so the dashboard can show tokens freed per route and per key. This is the first time marv can answer "did any of that help?" about its own context handling.
- **`/v1/messages/count_tokens`** counts what marv would send after emulation, or the count and the request disagree.

## 8. Opt-in surface

```yaml
context_management:
  mode: off | allow | on        # per route (provider, model, virtual model class); default off
  defaults: {...}               # section 6 overrides
```

The operator's setting is `off | allow | on`, with the **recommended** default `off` everywhere — including providers with native support, where the feature is the client's to ask for. (The default is the reopened item in section 10, pending the owner's call; `off` is the safe value in the meantime.) A client modifier on the existing `:` allowlist (`virtual/coder:clear-stale`) may move `allow → on` and can never move `off → on`: the operator's route setting can always be stricter than its clients, and a client can never relax an `off`. (The shape is the same one-way ratchet `force_local_only` uses, though that one is per key and this one is per route.)

`:local-only` needs no new rule: emulation only *removes* content and never adds an egress, so P1 holds by construction. [privacy.md](../privacy.md) should say so anyway, because a deliberate absence otherwise reads as an oversight.

## 9. Risks

- **Cache arithmetic can go negative**, and section 6 cannot fully prevent it: a keep window that slides will rewrite cached history, on local routes as much as managed ones. Mitigated by the floor, the two-column defaults and the marker check; the thresholds are untested at marv's routes, and the decision-record fields plus the engines' own cache counters (`timings.cache_n`, `prompt_eval_cached_count`, `cached_tokens`) are what turn them from borrowed numbers into measured ones.
- **The client's own token math stops matching the wire.** A harness that counted what it sent reads a smaller `usage.input_tokens` back. Inherent to any clearing; that is what the report and header are for.
- **Double clearing** if the capability lies. Section 4.1 makes the capability the only arbiter and strips emulated entries from the forwarded body, so a route either carries or emulates, never both.
- **A smuggled-field request can be malformed in ways the upstream 400s for.** Carry validates what it forwards and refuses bad shapes with a named error rather than coercing them: LiteLLM documents coercing bad `trigger`/`keep` values to defaults, which leaves a `tool_uses` trigger that can never fire. That is the failure mode to avoid.

## 10. Decisions

**Owner, 2026-12-21:** opt-in from both operator and client; a capability declaring native support, defaulted on for `anthropic` and any other provider identified later; all three strategies supported; **emulate on any route whose capability says no native support, Anthropic gateways included**; smarter cache-aware defaults rather than Anthropic's 100k/3/none; the report in the response body only where it cannot break a client; **item 28 in Now.**

Also accepted from review: the one-way opt-in gate; the per-model escape hatch on a provider-level default; the carry-all-three / emulate-one split; and the reading that "no emulation when the provider is Anthropic" means *do not double-apply*, not *do nothing* — an OpenAI-dialect client asking against an Anthropic upstream is still carried.

**Reopened 2026-12-21, needs the owner's call.** The cache-aware defaults were originally framed as "a local route has no cache to lose, so default `on` there". That premise is **false** — llama.cpp caches prompts by default, vLLM's prefix cache has been on by default since V1, Ollama reports cache reads on every response — and a stateless re-clear banks no saving on any warm cache, local or managed. The section 6 thresholds still stand as thresholds; what no longer stands is the default. **Recommendation: `off` everywhere until a cleared-id cache exists** (WI-09 state), operator-optable per route, with llama.cpp routes running `--cache-reuse` the natural first candidates because there a mid-history clear costs about one token of re-evaluation instead of the tail.

**Non-goals:** any model call in the emulated path; summarisation or compaction of marv's own devising; `clear_thinking` emulation; response caching (item 8); guardrails or redaction (item 9); touching `/v1/responses` state or OpenAI's opaque compaction items.

## 11. Work items

WI-14 carry (S) and WI-15 capability (S) are independent; WI-16 emulate (M) needs WI-15. All three are in [work-items-now.md](../work-items-now.md).

**Doc surface the work must touch:** the capability table and probe column of [capabilities.md](../capabilities.md) (`never`, with section 5.1's reasons); the capability enumeration in [spec.md](../spec.md) plus a sentence extending the lossless-passthrough invariant with the *translated-path* rule (carry, emulate-with-entry-stripped, or refuse — never drop) and the new same-dialect emulation exception; [dialects.md](../dialects.md) for the `anthropic-beta` asymmetry on translated requests; the `/v1/models` surface in [model-list.md](../model-list.md); [privacy.md](../privacy.md) for the P1 note; and [comparisons/litellm.md](../comparisons/litellm.md), which lists neither the polyfill nor marv's answer to it.
