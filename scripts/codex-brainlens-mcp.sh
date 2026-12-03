#!/bin/sh
# Use the same recording workspace when Codex is started in a project subdirectory.
set -eu
repo_dir=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd -P)
cd "$repo_dir"
workspace=${BRAINLENS_WORKSPACE:-"$repo_dir/workbench_results"}

if [ -x "$repo_dir/.venv/bin/brainlens-mcp" ]; then
    exec "$repo_dir/.venv/bin/brainlens-mcp" --workspace "$workspace"
fi
exec brainlens-mcp --workspace "$workspace"
