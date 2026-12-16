#!/usr/bin/env bash
# usage (on the box, detached): box/step.sh i160 box/run-i160.sh
# Internal issue 160 on the installed release (install-pg_pinecone.sh with PG_PINECONE_VERSION=0.15.0 first).
# The box powers off 20 minutes after the chain ends, success or not: teardown.sh still deletes it.
set -euo pipefail
trap 'sudo shutdown -h +20 "i160 finished"' EXIT
source "$HOME/.bench-env"
P=$(dirname "${BASH_SOURCE[0]}")/phase.sh
BOX_LABEL=${BOX_LABEL:?set BOX_LABEL} "$P" data_wikidpr10m i160_prep i160 settings
