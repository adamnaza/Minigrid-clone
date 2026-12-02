#!/usr/bin/env bash
# Computer 2: 16 first-pickup-only models, selected by --profile or --seed.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
exec uv run python -m minigrid.custom_scripts.evaluate_available_runs \
    --reward-group first-pickup --instruction-set seen "$@"
