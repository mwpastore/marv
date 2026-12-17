{{/*
Chart name, overridable with nameOverride.
*/}}
{{- define "marv.name" -}}
{{- default .Chart.Name .Values.nameOverride | trunc 63 | trimSuffix "-" }}
{{- end }}

{{/*
Fully qualified name for the Deployment, Service and ConfigMap (the `helm create`
convention): fullnameOverride if set; otherwise the release name alone when it already
contains the chart name; otherwise <release>-<chart>. Truncated to 63 characters, the
limit for a DNS label.
*/}}
{{- define "marv.fullname" -}}
{{- if .Values.fullnameOverride }}
{{- .Values.fullnameOverride | trunc 63 | trimSuffix "-" }}
{{- else }}
{{- $name := default .Chart.Name .Values.nameOverride }}
{{- if contains $name .Release.Name }}
{{- .Release.Name | trunc 63 | trimSuffix "-" }}
{{- else }}
{{- printf "%s-%s" .Release.Name $name | trunc 63 | trimSuffix "-" }}
{{- end }}
{{- end }}
{{- end }}

{{/*
ConfigMap name: the full name plus "-config", kept within 63 characters.
*/}}
{{- define "marv.configName" -}}
{{- printf "%s-config" (include "marv.fullname" . | trunc 56 | trimSuffix "-") }}
{{- end }}

{{/*
Checksum over the data of every Secret named in envFromSecrets, read from the cluster
with `lookup`. Env vars from a Secret are only read at container start, so this goes in a
pod annotation: when a Secret's data changes, the next Helm install/upgrade renders a
different value and the Deployment rolls. A Secret that does not exist (yet) hashes as
empty. `lookup` returns nothing under `helm template` and client-side dry runs, so there
the value is the hash of empty data and does not reflect the cluster.
*/}}
{{- define "marv.secretsChecksum" -}}
{{- $data := dict -}}
{{- range .Values.envFromSecrets -}}
{{- $secret := lookup "v1" "Secret" $.Release.Namespace . -}}
{{- $_ := set $data . (default dict (get (default dict $secret) "data")) -}}
{{- end -}}
{{- toJson $data | sha256sum -}}
{{- end }}

{{/*
One config file's text from a values entry: a string is used verbatim, a map is rendered
with toYaml, and null renders an empty file. An empty extraConfigs file adds nothing, but
marv.yaml must not be empty (it must set version), so marv.configData refuses that, an
empty map included.
*/}}
{{- define "marv.configText" -}}
{{- if kindIs "string" . -}}
{{- . -}}
{{- else if kindIs "map" . -}}
{{- toYaml . -}}
{{- else if not (kindIs "invalid" .) -}}
{{- fail (printf "marv config must be a YAML string or a map, got %s" (kindOf .)) -}}
{{- end -}}
{{- end }}

{{/*
The ConfigMap's data as a dict: marv.yaml from .Values.config, then one "<name>.yaml"
key per .Values.extraConfigs entry. Fails on an empty config, or on a missing, malformed
or repeated name.
*/}}
{{- define "marv.configData" -}}
{{- $main := include "marv.configText" .Values.config -}}
{{- if or (not (trim $main)) (and (kindIs "map" .Values.config) (empty .Values.config)) -}}
{{- fail "config is empty: it is mounted as marv.yaml, the first config file, which must at least set version" -}}
{{- end -}}
{{- $data := dict "marv.yaml" $main -}}
{{- range $i, $e := .Values.extraConfigs -}}
{{- if not (kindIs "map" $e) -}}
{{- fail (printf "extraConfigs[%d] must be a map with name and config" $i) -}}
{{- end -}}
{{- $name := toString (default "" $e.name) -}}
{{- if not (regexMatch "^[a-z0-9]([-a-z0-9]*[a-z0-9])?$" $name) -}}
{{- fail (printf "extraConfigs[%d].name %q must be lower-case letters, digits and dashes" $i $name) -}}
{{- end -}}
{{- $key := printf "%s.yaml" $name -}}
{{- if hasKey $data $key -}}
{{- fail (printf "extraConfigs[%d].name %q is already used" $i $name) -}}
{{- end -}}
{{- $_ := set $data $key (include "marv.configText" $e.config) -}}
{{- end -}}
{{- toYaml $data -}}
{{- end }}
