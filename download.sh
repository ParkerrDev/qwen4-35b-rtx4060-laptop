#!/usr/bin/env bash
# Fetch just the runtime inputs. Existing model files are never replaced.
set -euo pipefail
cd "$(dirname "$0")"
models=${1:-models}
geode=Maximilian228/Geode-Qwen4-35B-A3B-q4i-Strata/resolve/08036c995e44bdced40757994cc8ddf634ad033b
gguf=ggml-org/Qwen4-35B-A3B-GGUF/resolve/a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11
manifest=config/SHA256SUMS
if [[ ${2:-} == chain ]]; then
  manifest=config/CHAIN-SHA256SUMS
elif [[ -n ${2:-} ]]; then
  printf 'Expected optional argument chain\n' >&2
  exit 2
fi
while read -r digest name; do
  case "$name" in
    qwen4-chaintuned/*) source_path=zjj1993/Qwen4-35B-A3B-MTP-ChainTuned/resolve/30ff672f8a998cc25b56a22bedf280125a090f41 ;;
    qwen4-35b-a3b-geode-q4i/*) source_path=$geode ;;
    qwen4-35b-a3b/*) source_path=$gguf ;;
    *) exit 1 ;;
  esac
  target="$models/$name"
  mkdir -p "$(dirname "$target")"
  if [[ -e "$target" ]]; then
    printf '%s  %s\n' "$digest" "$target" | sha256sum -c -
    continue
  fi
  url="https://huggingface.co/$source_path/${name#*/}"
  curl --proto '=https' --proto-redir '=https' -fL --retry 3 -C - -o "$target.part" "$url"
  printf '%s  %s\n' "$digest" "$target.part" | sha256sum -c -
  mv -n "$target.part" "$target"
done < "$manifest"
