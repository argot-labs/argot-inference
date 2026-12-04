#!/usr/bin/env bash
# Download the public int8 ONNX model, its tokenizer and its prompt config. No token needed.
# Revisions and checksums are pinned; change them together when the model changes.
#
#   scripts/fetch_model.sh [directory]      default: ./model
set -euo pipefail

dir=${1:-model}
onnx=https://huggingface.co/argot-labs/artha-embed-indianfs-v1-onnx/resolve/f00ad1fb2b5526566bccfe3a1d727a9b351837f3
base=https://huggingface.co/argot-labs/artha-embed-indianfs-v1/resolve/9b533ccbc4b8f861ac3262feee45c300807d5a79

sha256() {
  if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1
}

fetch() { # url, destination, checksum
  if [ -f "$2" ] && [ "$(sha256 "$2")" = "$3" ]; then
    echo "have $2"
    return
  fi
  mkdir -p "$(dirname "$2")"
  curl -fL --retry 3 --silent --show-error -o "$2.part" "$1"
  if [ "$(sha256 "$2.part")" != "$3" ]; then
    rm -f "$2.part"
    echo "checksum mismatch: $1" >&2
    exit 1
  fi
  mv "$2.part" "$2"
  echo "got  $2"
}

fetch "$onnx/onnx/model.onnx" "$dir/onnx/model.onnx" \
  dcfc63845677345e5a5662e30b51b2336760bdbd026694d26199e1420ce781d8
fetch "$onnx/tokenizer.json" "$dir/tokenizer.json" \
  8228146e873f0cf434e8ce247e13698a54e909a0de0eb46010aac6d7119d6029
fetch "$base/config_sentence_transformers.json" "$dir/config_sentence_transformers.json" \
  630aa268ef17deddfff6b28e924f4f039135875602412e47b31c029b7be7b7d6
