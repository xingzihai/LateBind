#!/bin/bash
# Run in a fresh private workspace after gate38.py freeze, never in source control.
set -euo pipefail
: "${V:?Set V to the frozen V3.8 directory}"
python3 -Bu "$V/gate38.py" run
python3 -Bu "$V/stage38.py" decision
touch ready-decision
python3 -Bu "$V/stage38.py" diagnose
touch ready-diagnose
python3 -Bu "$V/stage38.py" bench
touch ready-bench
