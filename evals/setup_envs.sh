#!/usr/bin/env bash
# Create one isolated venv per competitor framework (their pins conflict).
# Usage: evals/setup_envs.sh [name ...]   (default: all)
set -euo pipefail
cd "$(dirname "$0")"
declare -A PKGS=(
  [langgraph]="langgraph langchain-openai"
  [openai_agents]="openai-agents"
  [autogen]="autogen-agentchat autogen-ext[openai]"
  [crewai]="crewai"
)
names=("$@"); [ ${#names[@]} -eq 0 ] && names=("${!PKGS[@]}")
for n in "${names[@]}"; do
  echo "== $n"
  uv venv --python 3.12 --quiet "envs/$n"
  # shellcheck disable=SC2086
  uv pip install --quiet --python "envs/$n/bin/python" ${PKGS[$n]}
  uv pip freeze --python "envs/$n/bin/python" > "envs/$n/freeze.txt"
done
