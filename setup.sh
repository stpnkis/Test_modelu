#!/usr/bin/env bash
# Prepare a fresh clone: create datasets/ and install the host dependencies.

set -euo pipefail
cd "$(dirname "$0")"

mkdir -p datasets
python3 -m pip install -r requirements.txt

echo
echo "Next steps (see README.md):"
echo "  1. Build the Docker images, or keep existing ones"
echo "  2. Place the datasets in datasets/<id>/"
echo "  3. python tools/model_weights.py"
echo "  4. python tools/check_reference_data.py --original <original checkout>"
echo "  5. python benchmark/run.py --dataset <id> --all-models"
echo "All of this at once: python tools/brno.py, see docs/BRNO_RUNBOOK.md"
