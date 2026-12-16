#!/usr/bin/env bash
# usage (on the box, detached): box/step.sh i160p box/run-i160p.sh
# Internal issue 160's partition prototype: upload-ab-src.sh <format-4 ref> <partitions ref> first (ab_build compiles
# both; the runs use B). The box powers off 20 minutes after the chain ends, success or not.
set -euo pipefail
trap 'sudo shutdown -h +20 "i160p finished"' EXIT
source "$HOME/.bench-env"
P=$(dirname "${BASH_SOURCE[0]}")/phase.sh
BOX_LABEL=${BOX_LABEL:?set BOX_LABEL} "$P" ab_build data data_wikidpr10m i160p_prep i160p_1m i160p_10m settings
