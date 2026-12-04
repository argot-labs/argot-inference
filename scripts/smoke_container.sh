#!/usr/bin/env bash
# Start the image as a server inside a 2 CPU / 4 GB limit, use it, and stop it.
#
#   scripts/smoke_container.sh [image] [model directory]
set -euo pipefail

image=${1:-argot-inference}
model=$(cd "${2:-model}" && pwd)

name=argot-smoke-$$
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
docker run -d --name "$name" --cpus=2 --memory=4g --memory-swap=4g --read-only \
  -p 127.0.0.1::8080 -v "$model:/model:ro" "$image" >/dev/null
url=http://$(docker port "$name" 8080/tcp | head -1)

ready=
for _ in $(seq 60); do
  if curl -fs "$url/health" >/dev/null 2>&1; then ready=1 && break; fi
  sleep 1
done
[ -n "$ready" ] || { echo "server did not start" >&2; docker logs "$name" >&2; exit 1; }

answer=$(curl -fsS "$url/v1/embeddings" -d '{"input":"block a lost debit card","input_type":"query"}')
case $answer in
  *'"object":"embedding"'*) echo "embeddings: ok" ;;
  *) echo "unexpected answer: ${answer:0:200}" >&2; exit 1 ;;
esac
curl -fsS "$url/metrics" | grep -q '^argot_inputs_total 1$' && echo "metrics: ok"

docker stop -t 30 "$name" >/dev/null
code=$(docker inspect -f '{{.State.ExitCode}}' "$name")
[ "$code" = 0 ] || { echo "exit code $code after SIGTERM" >&2; docker logs "$name" >&2; exit 1; }
echo "stops cleanly on SIGTERM: ok"
