#!/bin/sh
# Build the optional GIL-free depth raster for the local board. The Python
# reference remains usable if this library is absent or for a different ABI.
set -eu
dir=$(CDPATH='' cd -- "$(dirname -- "$0")/../attue" && pwd)
out=$(mktemp "$dir/.raster-XXXXXX.so")
trap 'rm -f "$out"' EXIT
cc -std=c11 -O3 -ffp-contract=off -Wall -Wextra -Werror -fPIC -shared "$dir/raster_v1.c" -lm -o "$out"
chmod 755 "$out"
mv -f "$out" "$dir/_raster_v1.so"
