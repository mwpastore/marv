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
- **Complex virtual models are refused with a 400.** A complex model can only be served by classifying a prompt, and these endpoints carry none; marv will not silently take the `catch_all`. The refusal names the model and says to use a simple model, an alias or a direct target. This covers complex models reached through nesting, not just the one named.
- **`:local-only` and `force_local_only` hold** exactly as for inference: non-local targets are pruned at routing and a hard pre-egress guard backs it up, so a local-only retrieval request never reaches a cloud provider.
- A missing, non-string or duplicate top-level `model` is a 400, as for the inference endpoints, so a client cannot smuggle a second model past routing.

## Observability

Each request is one decision record like any inference request, with `endpoint` set to `/v1/embeddings` or `/v1/rerank`. Token usage is recorded when the upstream reports it (an OpenAI-shaped embeddings answer carries `prompt_tokens`; a rerank answer usually carries none). Fallbacks count in `marv_fallbacks_total` and attempts in the decision record as usual.

Two things these endpoints do **not** do yet: they are not in `GET /v1/models` as a separate kind (a virtual model serving them is listed like any model, and the list has no per-endpoint capability), and there is no response cache (roadmap item 8).