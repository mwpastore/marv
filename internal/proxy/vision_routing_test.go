package proxy

// End-to-end proof that a vision model (e.g. arc-pro-smol's Qwen3-VL-4B service)
// is reachable through the existing dialects and config syntax: discovery reads
// the vision modality from llama.cpp's /props, an image request prunes every
// target *known* not to accept images (fail-closed on known mismatch, open for
// the unknown), and both the OpenAI and Anthropic wires route natively to it.

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/mwpastore/marv/internal/catalog"
	"github.com/mwpastore/marv/internal/config"
	"github.com/mwpastore/marv/internal/router"
	"github.com/mwpastore/marv/internal/telemetry"
)

func TestVisionModelRoutedThroughDialects(t *testing.T) {
	var visHits, chatHits atomic.Int32
	lastVisBody := new(string)

	// The vision server: llama.cpp with --mmproj, so /props reports the vision
	// modality and both wires are served natively.
	visSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		switch r.URL.Path {
		case "/v1/models":
			w.Write([]byte(`{"data":[{"id":"Qwen3VL-4B-Instruct-Q8_0"}]}`))
		case "/props":
			w.Write([]byte(`{"total_slots":1,"modalities":{"vision":true},"default_generation_settings":{"n_ctx":8192}}`))
		case "/v1/chat/completions", "/v1/messages":
			visHits.Add(1)
			*lastVisBody = string(body)
			w.Header().Set("Content-Type", "application/json")
			var req struct {
				Model string `json:"model"`
			}
			_ = json.Unmarshal(body, &req)
			if r.URL.Path == "/v1/messages" {
				fmt.Fprintf(w, `{"id":"msg_1","type":"message","role":"assistant","model":%q,"content":[{"type":"text","text":"a receipt"}],"stop_reason":"end_turn","usage":{"input_tokens":10,"output_tokens":2}}`, req.Model)
				return
			}
			fmt.Fprintf(w, `{"id":"chatcmpl_1","model":%q,"choices":[{"message":{"role":"assistant","content":"a receipt"}}]}`, req.Model)
		default:
			http.NotFound(w, r)
		}
	}))
	t.Cleanup(visSrv.Close)

	// A chat-only local server whose /props says vision:false — a *known* mismatch
	// an image request must be pruned away from.
	chatSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/v1/models":
			w.Write([]byte(`{"data":[{"id":"qwen3-chat"}]}`))
		case "/props":
			w.Write([]byte(`{"total_slots":2,"modalities":{"vision":false},"default_generation_settings":{"n_ctx":32768}}`))
		case "/v1/chat/completions":
			chatHits.Add(1)
			w.Header().Set("Content-Type", "application/json")
			var req struct {
				Model string `json:"model"`
			}
			body, _ := io.ReadAll(r.Body)
			_ = json.Unmarshal(body, &req)
			fmt.Fprintf(w, `{"id":"chatcmpl_2","model":%q,"choices":[{"message":{"role":"assistant","content":"text-only"}}]}`, req.Model)
		default:
			http.NotFound(w, r)
		}
	}))
	t.Cleanup(chatSrv.Close)

	rawYAML := `
version: 2
providers:
  "vis[iapetus]":
    local: true
    discover: true
    endpoint:
      engine: llamacpp
      dialects: [openai, anthropic]
      base_url: ` + visSrv.URL + `
    keys: ["vis-key"]
  "chatonly[yoshi]":
    local: true
    discover: true
    endpoint:
      engine: llamacpp
      dialects: [openai]
      base_url: ` + chatSrv.URL + `
    keys: ["chat-key"]
virtual_keys:
  mike:
    name: Mike
    key: vk-mike
routing:
  catch_all: virtual/vision-first
virtual_providers:
  virtual:
    models:
      vision-first:
        type: simple
        route:
          target: "chatonly[yoshi]/qwen3-chat"
          fallbacks:
            - target: "vis[iapetus]/Qwen3VL-4B-Instruct-Q8_0"
              weight: 100
`
	cfg, err := config.Load([]byte(rawYAML), config.LoadOptions{})
	if err != nil {
		t.Fatalf("load config: %v", err)
	}
	cat, err := catalog.New(cfg, nil)
	if err != nil {
		t.Fatalf("new catalog: %v", err)
	}
	cat.RefreshAll(t.Context())
	rt, err := router.New(cfg, cat, nil)
	if err != nil {
		t.Fatalf("new router: %v", err)
	}
	tel := telemetry.New(cfg.Telemetry, nil)
	srv := New(rt, cat, tel)
	dataSrv := httptest.NewServer(srv.DataHandler())
	t.Cleanup(dataSrv.Close)

	post := func(path, body string) *http.Response {
		req, _ := http.NewRequest(http.MethodPost, dataSrv.URL+path, strings.NewReader(body))
		req.Header.Set("Authorization", "Bearer vk-mike")
		req.Header.Set("Content-Type", "application/json")
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatalf("do %s: %v", path, err)
		}
		return resp
	}

	// 1. An image through the OpenAI wire: the chat-only target is pruned (known
	//    vision:false) and the request lands natively on the vision server.
	const imageMarker = "RECEIPT_IMAGE_BASE64"
	resp := post("/v1/chat/completions", fmt.Sprintf(`{"model":"virtual/vision-first","messages":[{"role":"user","content":[{"type":"text","text":"Extract the total."},{"type":"image_url","image_url":{"url":"data:image/png;base64,%s"}}]}]}`, imageMarker))
	if resp.StatusCode != http.StatusOK {
		b, _ := io.ReadAll(resp.Body)
		t.Fatalf("openai image request: status %d body %s", resp.StatusCode, b)
	}
	resp.Body.Close()
	if visHits.Load() != 1 || chatHits.Load() != 0 {
		t.Errorf("image request went to vis=%d chat=%d, want 1/0", visHits.Load(), chatHits.Load())
	}
	if !strings.Contains(*lastVisBody, imageMarker) || !strings.Contains(*lastVisBody, "Qwen3VL-4B-Instruct-Q8_0") {
		t.Errorf("vision server did not receive the image with the discovered model id: %s", *lastVisBody)
	}

	// 2. The same through the Anthropic wire, served natively (no translation).
	resp = post("/v1/messages", fmt.Sprintf(`{"model":"virtual/vision-first","max_tokens":64,"messages":[{"role":"user","content":[{"type":"image","source":{"type":"base64","media_type":"image/png","data":"%s"}},{"type":"text","text":"Extract the total."}]}]}`, imageMarker))
	if resp.StatusCode != http.StatusOK {
		b, _ := io.ReadAll(resp.Body)
		t.Fatalf("anthropic image request: status %d body %s", resp.StatusCode, b)
	}
	resp.Body.Close()
	if visHits.Load() != 2 {
		t.Errorf("anthropic image request did not reach the vision server (hits %d)", visHits.Load())
	}
	if !strings.Contains(*lastVisBody, imageMarker) {
		t.Errorf("anthropic image not forwarded: %s", *lastVisBody)
	}

	// 3. A text-only request still prefers the chat-only primary: pruning is about
	//    known mismatch, not stickiness to the vision model.
	chatHitsBefore := chatHits.Load()
	resp = post("/v1/chat/completions", `{"model":"virtual/vision-first","messages":[{"role":"user","content":"hello"}]}`)
	if resp.StatusCode != http.StatusOK {
		b, _ := io.ReadAll(resp.Body)
		t.Fatalf("text request: status %d body %s", resp.StatusCode, b)
	}
	resp.Body.Close()
	if chatHits.Load() != chatHitsBefore+1 || visHits.Load() != 2 {
		t.Errorf("text request went to chat=%d (was %d) vis=%d, want chat+1 and vis unchanged", chatHits.Load(), chatHitsBefore, visHits.Load())
	}
}
