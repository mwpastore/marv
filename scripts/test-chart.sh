#!/usr/bin/env bash
# Render the Helm chart with test values and check what the templates produce:
# the config file forms (string and map), extraConfigs mounts and their -config
# args, and the template's own refusals. helm lint checks syntax only.
#
#   scripts/test-chart.sh
#
# publish-chart.sh runs this after `helm lint`, so CI's chart job runs it too.
set -euo pipefail
cd "$(dirname "$0")/.."

tmp="$(mktemp -d)"
trap 'rm -rf "${tmp}"' EXIT
failures=0

fail() {
    echo "FAIL: $*"
    failures=$((failures + 1))
}

# expect FILE STRING: the rendered output must contain STRING as a whole line.
expect() {
    grep -qxF -- "$2" "$1" || fail "$(basename "$1"): missing line: $2"
}

# refuse NAME MESSAGE VALUES: rendering with VALUES must fail, mentioning MESSAGE.
refuse() {
    local name="$1" message="$2"
    printf '%s\n' "$3" >"${tmp}/${name}.values.yaml"
    if helm template t charts/marv -f "${tmp}/${name}.values.yaml" >"${tmp}/${name}.out" 2>&1; then
        fail "${name}: rendered, but should have been refused"
    elif ! grep -qF -- "${message}" "${tmp}/${name}.out"; then
        fail "${name}: refused without '${message}': $(cat "${tmp}/${name}.out")"
    fi
}

# The default values: one file, one -config.
helm template t charts/marv >"${tmp}/default.yaml"
expect "${tmp}/default.yaml" '            - "/etc/marv/marv.yaml"'
if grep -qF '.yaml"' <(grep -vF '/etc/marv/marv.yaml' "${tmp}/default.yaml"); then
    fail "default: an extra -config path rendered"
fi

# A map config and both forms of extraConfigs.
cat >"${tmp}/forms.values.yaml" <<'VALUES'
config:
  version: 2
  providers:
    p:
      keys: ["${env.KEY}", "$${env.ESCAPED}"]
      default_capabilities:
        context_window: 1048576
        vision: false
        ratio: 0.5
  routing:
    rules: [{name: a, weight: 100}]
extraConfigs:
  - name: probed-providers
    config: |
      providers:
        p:
          # Kept: a string is mounted verbatim.
          passthrough: [m]
  - name: overrides
    config:
      server: {listen: ":8081"}
VALUES
helm template t charts/marv -f "${tmp}/forms.values.yaml" >"${tmp}/forms.yaml" 2>/dev/null
# An empty extra file is allowed: it adds nothing.
helm template t charts/marv --set-string 'extraConfigs[0].name=empty' --set-string 'extraConfigs[0].config=' >/dev/null ||
    fail "an empty extraConfigs entry was refused"
f="${tmp}/forms.yaml"
# Map form: integers stay integers (Helm reads numbers as float64), env references
# and their escape pass through untouched, false stays false.
expect "${f}" '          context_window: 1048576'
expect "${f}" '        weight: 100'
expect "${f}" '          ratio: 0.5'
expect "${f}" '          vision: false'
# shellcheck disable=SC2016 # the literal ${env...} text is the point
expect "${f}" '        - ${env.KEY}'
# shellcheck disable=SC2016

expect "${f}" '        - $${env.ESCAPED}'
expect "${f}" '    version: 2'
# String form, verbatim, comment included.
expect "${f}" '  probed-providers.yaml: |'
expect "${f}" '        # Kept: a string is mounted verbatim.'
expect "${f}" '  overrides.yaml: |-'
expect "${f}" '      listen: :8081'
# The -config args follow the list order, after marv.yaml.
args="$(grep -A1 -- '- "-config"' "${f}" | grep -F '/etc/marv/' | tr -d ' ')"
want=$'-"/etc/marv/marv.yaml"\n-"/etc/marv/probed-providers.yaml"\n-"/etc/marv/overrides.yaml"'
[ "${args}" = "${want}" ] || fail "forms: -config args out of order: ${args}"

# checksum/config covers every file, in either form.
checksum() {
    helm template t charts/marv -f "${tmp}/forms.values.yaml" "$@" 2>/dev/null | grep -F 'checksum/config:'
}
base_sum="$(checksum)"
[ "${base_sum}" != "$(checksum --set 'extraConfigs[1].config.server.listen=:9')" ] ||
    fail "checksum/config ignores a map-form extra config"
[ "${base_sum}" != "$(checksum --set-string 'extraConfigs[0].config=providers: {}')" ] ||
    fail "checksum/config ignores a string-form extra config"
[ "${base_sum}" != "$(checksum --set 'config.version=3')" ] ||
    fail "checksum/config ignores a map-form config"

refuse bad-name "must be lower-case" 'extraConfigs: [{name: Probed, config: ""}]'
refuse no-name "must be lower-case" 'extraConfigs: [{config: ""}]'
refuse reserved-name "already used" 'extraConfigs: [{name: marv, config: ""}]'
refuse repeated-name "already used" 'extraConfigs: [{name: a, config: ""}, {name: a, config: ""}]'
refuse not-a-map "must be a map" 'extraConfigs: [probed]'
refuse list-config "must be a YAML string or a map" 'config: [a]'
refuse null-config "config is empty" 'config: null'
refuse empty-config "config is empty" 'config: ""'
refuse blank-config "config is empty" 'config: "  \n"'
refuse empty-map-config "config is empty" 'config: {}'

if [ "${failures}" -gt 0 ]; then
    echo "${failures} chart check(s) failed"
    exit 1
fi
echo "chart checks passed"
