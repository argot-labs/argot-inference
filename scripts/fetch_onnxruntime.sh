#!/usr/bin/env bash
# Download ONNX Runtime 1.32.0 from its PyPI wheel and unpack only the shared library.
# The wheel is a zip file; Python is not needed.
#
#   scripts/fetch_onnxruntime.sh [directory]      default: ./runtime
#   export ORT_DYLIB_PATH=<the path it prints>
set -euo pipefail

dir=${1:-runtime}
hosted=https://files.pythonhosted.org/packages
case "$(uname -s)-$(uname -m)" in
  Linux-x86_64)
    url=$hosted/a3/81/55845186c20cba59f614991f4065dea148e48eeb9749893768c85ce64327/onnxruntime-1.32.0-cp312-cp312-manylinux_2_28_x86_64.whl
    sum=99e1074c4b2197accd5073052a465361be17b89c093b8ffb6e6bd8f986c52df8
    ;;
  Linux-aarch64 | Linux-arm64)
    url=$hosted/4a/8f/1e43fb994513c7c7a9c6965272ef89d963c1bd4080993a6267bf913701d1/onnxruntime-1.32.0-cp312-cp312-manylinux_2_28_aarch64.whl
    sum=e36c187006e7a7c8b8d6d57f1a209dd63f52430dca6c282b177718ad6b841054
    ;;
  Darwin-arm64)
    url=$hosted/6f/a4/480cd367bc135dd9951c89d461cc6af6be9302cd2ce91e231f6cb0e7ee1b/onnxruntime-1.32.0-cp312-cp312-macosx_14_0_arm64.whl
    sum=d52510bbbcc880c13b826f7d75cdf33ac5cf0bb864d960000fc29ce73f0cb83e
    ;;
  *)
    echo "no pinned ONNX Runtime for $(uname -s) $(uname -m)" >&2
    exit 1
    ;;
esac

sha256() {
  if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1
}

mkdir -p "$dir"
wheel=$dir/onnxruntime.whl
curl -fL --retry 3 --silent --show-error -o "$wheel" "$url"
if [ "$(sha256 "$wheel")" != "$sum" ]; then
  rm -f "$wheel"
  echo "checksum mismatch: $url" >&2
  exit 1
fi
# only the main library: the wheel's other files are Python bindings
unzip -o -j -q "$wheel" 'onnxruntime/capi/libonnxruntime*' -d "$dir"
# the licence travels with the library
unzip -o -j -q "$wheel" onnxruntime/LICENSE onnxruntime/ThirdPartyNotices.txt -d "$dir"
rm -f "$wheel"
lib=$(find "$dir" -maxdepth 1 -type f \( -name 'libonnxruntime.so*' -o -name 'libonnxruntime.*dylib' \) ! -name '*providers*' | head -1)
[ -n "$lib" ] || { echo "library not found in the wheel" >&2; exit 1; }
echo "$(cd "$(dirname "$lib")" && pwd)/$(basename "$lib")"
