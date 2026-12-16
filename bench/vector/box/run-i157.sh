#!/usr/bin/env bash
# usage (on the box, detached): box/step.sh i157 box/run-i157.sh
# Internal issue 157 on the installed 0.15.0 release (install-pg_pinecone.sh with PG_PINECONE_VERSION=0.15.0 first).
# The box powers off 20 minutes after the chain ends, success or not: teardown.sh still deletes it.
set -euo pipefail
trap 'sudo shutdown -h +20 "i157 finished"' EXIT
source "$HOME/.bench-env"
P=$(dirname "${BASH_SOURCE[0]}")/phase.sh
BOX_LABEL=${BOX_LABEL:?set BOX_LABEL} "$P" data_wikidpr10m i157_prep i157_1pct i157_bounded i157_confirm settings
