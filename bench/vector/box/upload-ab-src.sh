#!/usr/bin/env bash
# usage: BOX_JSON=<file> upload-ab-src.sh <ref A> <ref B>   (run inside the repo checkout)
# The extension source of two commits to ~/pg_pinecone-src-A and -B on the box, each with its COMMIT, for phase.sh ab_build.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/conn.sh"
ROOT=$(git -C "$HERE" rev-parse --show-toplevel)
for pair in "A $1" "B $2"; do
    set -- $pair
    sha=$(git -C "$ROOT" rev-parse "$2^{commit}")
    git -C "$ROOT" archive --format=tar --prefix="pg_pinecone-src-$1/" "$sha" Cargo.toml Cargo.lock pg_pinecone pg_pinecone-client \
        | bssh "rm -rf ~/pg_pinecone-src-$1 && tar -x -C ~ && echo $sha > ~/pg_pinecone-src-$1/COMMIT"
    echo "$1: $2 = $sha"
done
