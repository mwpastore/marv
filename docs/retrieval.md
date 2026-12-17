# Embeddings and rerank endpoints

marv serves two retrieval endpoints next to its inference endpoints: `POST /v1/embeddings` (OpenAI-shaped) and `POST /v1/rerank` (Cohere-shaped, as llama.cpp's server serves it). Both are **passthrough plus routing**: the body is relayed unchanged apart from `model` and the upstream key, and everything else about a request — virtual keys, routing rules, weighted fallbacks, breakers, key rotation, `:local-only`, the decision log and the `X-Marv-*` headers — works as for the inference endpoints.

This is roadmap item 7, kept deliberately narrow: there is **no translation, no body inspection, no classifier call and no streaming**. An embeddings input is not a prompt, so there is nothing for a classifier to read and no dialect to translate between: every server that serves these paths serves the same wire shape. Audio endpoints (item 26) are expected to reuse the same handler.

## Configuration

A target must serve the OpenAI wire natively (`endpoint.dialects` includes `openai`) — no translation exists, so a provider that does not speak OpenAI cannot serve these endpoints — and the model must be known to marv (discovered, passed through, aliased or virtual). Typically that is a llama.cpp server started with `--embeddings` or `--rerank`:

```yaml
providers:
  "llamacpp-embeddings[<instance>]":
    local: true
    endpoint:
      dialects: [openai]
      base_url: http://<host>:11436
    keys: ["${env.RETRIEVAL_API_KEY}"]
    passthrough:
      - "qwen3-embedding-0.6b"

virtual_providers:
  virtual:
    models:
      embeddings:
        type: simple
        route:
          target: "llamacpp-embeddings[<instance>]/qwen3-embedding-0.6b"
```

Clients then name either the virtual model or the direct target:

```bash
curl localhost:8080/v1/embeddings \
  -H "Authorization: Bearer $MARV_KEY" -H 'Content-Type: application/json' \
  -d '{"model":"virtual/embeddings","input":["The quick brown fox","Hello world"]}'

curl localhost:8080/v1/rerank \
  -H "Authorization: Bearer $MARV_KEY" -H 'Content-Type: application/json' \
  -d '{"model":"virtual/reranker","query":"Which planet has rings?","documents":["Saturn has rings.","Mars has moons."]}'
```

## What is accepted, and what is refused

- **Direct targets and aliases** (`llamacpp-embeddings[iapetus]/qwen3-embedding-0.6b`) and **simple virtual models** route normally, including rules, `allowed_models`, weighted fallbacks and `:local-only`.
- **An unknown model is a 404, never the top-level `routing.catch_all`.** A wire dialect cannot express "serves `/v1/embeddings`", so a catch_all chat target would silently answer these requests — and a llama.cpp or vLLM server started with `--embeddings` answers 200 with vectors from a chat model, turning the misroute into silent garbage. Routing rules still apply: an operator rule is an explicit choice, unlike a catch-all for whatever the caller did not name.
- **Complex virtual models are refused with a 400.** A complex model can only be served by classifying a prompt, and these endpoints carry none. The refusal names the model only when the caller named it (a top-level name or a `:modifier` of it) and advises a simple model, an alias or a direct target; a complex model reached through a routing rule or nesting gets a generic "the model this request is routed to" refusal — the client never named it and cannot act on it — with the name logged for the operator. This covers complex models reached through nesting, not just the one named.
- **`:local-only` and `force_local_only` hold** exactly as for inference: non-local targets are pruned at routing and a hard pre-egress guard backs it up, so a local-only retrieval request never reaches a cloud provider. A nested local-only refusal is a 403, as for inference.
- A missing, non-string or duplicate top-level `model` is a 400, as for the inference endpoints, so a client cannot smuggle a second model past routing.

## Failure semantics

- **Retryable upstream failures** (401/402/408/429/5xx/529) fall back to the next candidate with key rotation, exactly as for inference. When every candidate fails retryably, the last upstream answer is relayed (including `Retry-After`); an upstream 401/402 is marv's own credential problem and maps to a generic 502.
- **A 400 is the caller's problem**: relayed verbatim, no fallback.
- **A 404/405/501 means the server does not serve the endpoint's route** (llama.cpp without `--embeddings` answers 501). That is diagnostic, not a failure: the candidate is skipped like any pre-commit failure, its breaker slot is released neutral (the server is healthy, it just does not serve this endpoint), and the answer is relayed only when no candidate serves the path.
- **A 3xx counts as route-not-served**: a redirect is not a valid answer for these endpoints, and marv does not follow upstream redirects — the response-header allow-list strips `Location`, so a relayed redirect would be unfollowable. A candidate answering 3xx is skipped like a missing route (neutral breaker release, fallback to the next candidate), and the 3xx is relayed only when no candidate serves the path — with `Location` still absent. The inference allow-list/`Location` question is deliberately out of scope.
- **An open circuit breaker** is a 503 with `Retry-After`, as for inference.

## Size limits

Requests and responses share marv's 32 MiB body caps. An OpenAI-shaped embeddings answer is float JSON and a large batch is normal-sized — 1024 vectors of 3072 dimensions run 40–60 MB — so a response over the cap answers 502 naming marv's limit; the candidate is **not** penalised (no breaker or key-health impact), because the upstream fully succeeded and the limit is marv's buffering policy. Split the batch.

The 502 is deliberate for now, with a known cost: OpenAI-style SDKs auto-retry 5xx, and this failure is deterministic, so each retry re-spends the same upstream compute. A non-retryable class (413/422-flavoured) would make "split the batch" self-enforcing, and streaming the response copy — so the cap bounds buffering instead of operability, which would make the class largely disappear — costs the response-model rewrite and usage accounting this handler keeps. Both decisions are deliberately bundled with roadmap item 26 (audio endpoints: base64 transcription payloads are the same large-response class) rather than taken here (owner-accepted 2026-12-10).

## Observability

Each request is one decision record like any inference request, with `endpoint` set to `/v1/embeddings` or `/v1/rerank`. Token usage is recorded when the upstream reports it (an OpenAI-shaped embeddings answer carries `prompt_tokens`; a rerank answer usually carries none). Fallbacks count in `marv_fallbacks_total` and attempts in the decision record as usual.

Two things these endpoints do **not** do yet: they are not in `GET /v1/models` as a separate kind (a virtual model serving them is listed like any model, and the list has no per-endpoint capability — so a *known* chat model named on these endpoints is only caught by the upstream's own 404/501, see failure semantics above), and there is no response cache (roadmap item 8).