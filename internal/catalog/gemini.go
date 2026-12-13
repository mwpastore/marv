package catalog

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/url"
	"strings"

	"github.com/mwpastore/marv/internal/config"
)

// Discovery for the Gemini API's OpenAI-compatibility layer (endpoint.engine
// "gemini", issue #102).
//
// The compatibility model list names every model "models/<id>" and states
// nothing else about it, while inference takes the bare ID. marv lists the bare
// ID, so a model is addressed as google/gemini-4-neon, and reads limits and
// thinking support from the native model list one path segment up.

const geminiModelPrefix = "models/"

// trimGeminiModelPrefix re-keys discovered models by their bare ID.
func trimGeminiModelPrefix(in map[string]*discoveredModel) map[string]*discoveredModel {
	out := make(map[string]*discoveredModel, len(in))
	for id, dm := range in {
		bare := strings.TrimPrefix(id, geminiModelPrefix)
		if bare == "" {
			continue
		}
		dm.upstreamID = bare
		out[bare] = dm
	}
	return out
}

// geminiNativeModelsURL derives the native model list URL from the
// compatibility base URL (".../v1beta/openai" -> ".../v1beta/models"), or
// returns "" when the base URL does not end in the compatibility segment. The
// host never changes, so this adds no egress target.
func geminiNativeModelsURL(baseURL string) string {
	root, ok := strings.CutSuffix(baseURL, "/openai")
	if !ok {
		return ""
	}
	return root + "/models"
}

// geminiNativeModel is the subset of the native Model resource marv maps.
// Fields decode leniently: a malformed one is ignored, never the whole list.
type geminiNativeModel struct {
	Name             string          `json:"name"`
	InputTokenLimit  lenientInt      `json:"inputTokenLimit"`
	OutputTokenLimit lenientInt      `json:"outputTokenLimit"`
	Thinking         json.RawMessage `json:"thinking"`
}

func (m geminiNativeModel) capabilities() *config.Capabilities {
	caps := &config.Capabilities{}
	stated := false
	if m.InputTokenLimit > 0 {
		n := int(m.InputTokenLimit)
		caps.ContextWindow = &n
		caps.MaxInputTokens = &n
		stated = true
	}
	if m.OutputTokenLimit > 0 {
		n := int(m.OutputTokenLimit)
		caps.MaxOutputTokens = &n
		stated = true
	}
	// The field is omitted for a model that does not think, which is not a
	// statement: only a stated true is mapped.
	var thinking bool
	if tryDecodeLenient(m.Thinking, &thinking) && thinking {
		caps.Reasoning = &thinking
		stated = true
	}
	if !stated {
		return nil
	}
	return caps
}

// mergeGeminiNativeModels adds what the native model list states (token limits,
// thinking support) to the models already discovered. It is optional metadata:
// any failure leaves the discovered models as they are and never fails
// discovery. Models only the native list names are not added, since they are
// not known to be served by the compatibility layer.
func (c *Catalog) mergeGeminiNativeModels(ctx context.Context, pr *providerRuntime, discovered map[string]*discoveredModel) {
	listURL := geminiNativeModelsURL(pr.cfg.Endpoint.BaseURL)
	if listURL == "" || len(discovered) == 0 {
		return
	}
	key := c.peekKey(pr)
	pageToken := ""
	for page := 0; page < maxModelPages; page++ {
		q := url.Values{}
		q.Set("pageSize", "1000")
		if pageToken != "" {
			q.Set("pageToken", pageToken)
		}
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, listURL+"?"+q.Encode(), nil)
		if err != nil {
			return
		}
		if key != "" {
			// The native API takes the key in this header; it rejects a bearer token.
			req.Header.Set("x-goog-api-key", key)
		}
		resp, err := c.client.Do(req)
		if err != nil {
			c.logger.Debug("gemini native model list unavailable", "provider", pr.id, "error", err.Error())
			return
		}
		if resp.StatusCode != http.StatusOK {
			resp.Body.Close()
			c.logger.Debug("gemini native model list unavailable", "provider", pr.id, "status", resp.StatusCode)
			return
		}
		var payload struct {
			Models        []geminiNativeModel `json:"models"`
			NextPageToken string              `json:"nextPageToken"`
		}
		err = json.NewDecoder(io.LimitReader(resp.Body, 8*1024*1024)).Decode(&payload)
		resp.Body.Close()
		if err != nil {
			c.logger.Debug("gemini native model list unreadable", "provider", pr.id, "error", err.Error())
			return
		}
		for _, m := range payload.Models {
			dm, ok := discovered[strings.TrimPrefix(m.Name, geminiModelPrefix)]
			if !ok {
				continue
			}
			if caps := m.capabilities(); caps != nil {
				dm.capabilities = dm.capabilities.Merge(caps)
			}
		}
		if payload.NextPageToken == "" || payload.NextPageToken == pageToken {
			return
		}
		pageToken = payload.NextPageToken
	}
}
