#!/usr/bin/env bash
# Computer 1: 16 original-reward models, selected by --profile or --seed.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
exec uv run python -m minigrid.custom_scripts.evaluate_available_runs \
    --reward-group original --instruction-set seen "$@"
