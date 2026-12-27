#!/usr/bin/env bash
# Start an image and check that it serves the model in models/.
# Usage: scripts/smoke_test.sh IMAGE
set -euo pipefail

image=$1
container=$(docker run -d -p 127.0.0.1::8000 -e PREDICTION_LOG=/tmp/predictions.jsonl "$image")
cleanup() {
  status=$?
  [ $status -eq 0 ] || docker logs "$container"
  docker rm -f "$container" >/dev/null
}
trap cleanup EXIT
url="http://$(docker port "$container" 8000/tcp | head -n 1)"

health=$(curl -fsS --retry 30 --retry-delay 1 --retry-all-errors "$url/health")
echo "$health"
expected=$(python3 -c 'import json; print(json.load(open("models/metadata.json"))["run_id"])')
served=$(python3 -c 'import json, sys; print(json.load(sys.stdin)["run_id"])' <<<"$health")
if [ "$served" != "$expected" ]; then
  echo "image serves run $served, expected $expected" >&2
  exit 1
fi

curl -fsS --json @examples/request.json "$url/predict"
echo
if [ "$(docker exec "$container" id -un)" != app ]; then
  echo "image does not run as the app user" >&2
  exit 1
fi
log=$(docker exec "$container" cat /tmp/predictions.jsonl)
if [ "$(wc -l <<<"$log")" -ne 2 ] || grep -q customerID <<<"$log"; then
  echo "prediction log should hold two rows and no customer IDs" >&2
  exit 1
fi
