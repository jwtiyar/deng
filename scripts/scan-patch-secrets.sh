#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  printf 'usage: %s PATCH_FILE\n' "$0" >&2
  exit 2
fi

patch_file=$1
scanner=${BETTERLEAKS_BIN:-betterleaks}

if [[ ! -f "${patch_file}" ]]; then
  printf '%s\n' 'Patch file is unavailable; upload blocked.' >&2
  exit 1
fi

if [[ "${scanner}" != */* ]]; then
  scanner="$(command -v "${scanner}" || true)"
fi
# Resolve relative executables before the scan subshell changes directory.
if [[ -n "${scanner}" && "${scanner}" != /* ]]; then
  scanner_parent="$(dirname -- "${scanner}")"
  scanner_name="$(basename -- "${scanner}")"
  if resolved_parent="$(cd -- "${scanner_parent}" 2>/dev/null && pwd -P)"; then
    scanner="${resolved_parent}/${scanner_name}"
  else
    scanner=""
  fi
fi
if [[ -z "${scanner}" ]]; then
  printf '%s\n' 'Secret scanner is unavailable; upload blocked.' >&2
  exit 1
fi

scan_dir="$(mktemp -d)"
trap 'rm -rf -- "$scan_dir"' EXIT

if ! cp -- "${patch_file}" "${scan_dir}/changes.patch"; then
  printf '%s\n' 'Could not prepare the patch for scanning; upload blocked.' >&2
  exit 1
fi

if [[ -n "${BETTERLEAKS_IGNORE_FILE:-}" ]]; then
  if ! cp -- "${BETTERLEAKS_IGNORE_FILE}" "${scan_dir}/input-ignore"; then
    printf '%s\n' 'Could not prepare the scanner ignore file; upload blocked.' >&2
    exit 1
  fi
  ignore_file="${scan_dir}/input-ignore"
else
  ignore_file="${scan_dir}/empty-ignore"
  : > "${ignore_file}"
fi

# Scan from a fresh directory so cwd/target ignore files cannot suppress findings.
# Ignore external scanner configuration as well: an empty config must not disable rules.
# Scanner output is discarded so a finding cannot disclose the credential in logs.
if ! (
  cd "${scan_dir}"
  env \
    -u BETTERLEAKS_CONFIG \
    -u BETTERLEAKS_CONFIG_TOML \
    -u BETTERLEAKS_IGNORE_FILE \
    -u GITLEAKS_CONFIG \
    -u GITLEAKS_CONFIG_TOML \
    -u GITLEAKS_IGNORE_PATH \
    HOME="${scan_dir}" \
    XDG_CONFIG_HOME="${scan_dir}" \
    "${scanner}" stdin \
      --no-banner \
      --no-color \
      --redact=100 \
      --log-level=error \
      --ignore-gitleaks-allow \
      --gitleaks-ignore-path "${ignore_file}" \
      < "${scan_dir}/changes.patch" > /dev/null 2>&1
); then
  printf '%s\n' 'Potential secrets detected or the secret scanner failed; upload blocked.' >&2
  exit 1
fi
