#!/usr/bin/env bash
set -euo pipefail

IMAGE_NAME="${HERMES_DOCKER_IMAGE:-hermes-agent-feedback:local}"
CONTAINER_NAME="${HERMES_DOCKER_CONTAINER:-hermes-feedback}"
HERMES_DATA_DIR="${HERMES_DOCKER_HOME:-$HOME/.hermes-docker}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

mkdir -p "$HERMES_DATA_DIR"

docker build -t "$IMAGE_NAME" "$REPO_ROOT"

docker_env=(-e HERMES_HOME=/opt/data)
if [[ -n "${OPENAI_API_KEY:-}" ]]; then
  docker_env+=(-e "OPENAI_API_KEY=$OPENAI_API_KEY")
fi
if [[ -n "${ANTHROPIC_API_KEY:-}" ]]; then
  docker_env+=(-e "ANTHROPIC_API_KEY=$ANTHROPIC_API_KEY")
fi
if [[ -n "${OPENROUTER_API_KEY:-}" ]]; then
  docker_env+=(-e "OPENROUTER_API_KEY=$OPENROUTER_API_KEY")
fi

docker run --rm -it \
  --name "$CONTAINER_NAME" \
  -v "$HERMES_DATA_DIR:/opt/data" \
  "${docker_env[@]}" \
  "$IMAGE_NAME" gateway
