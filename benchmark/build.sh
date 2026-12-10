#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
output=build/warehouse-benchmark
mkdir -p "$output"
if [[ $(uname -s) == Darwin ]]; then
    raylib=raylib-5.5_macos
    links=(-framework Cocoa -framework IOKit -framework CoreVideo -framework OpenGL)
else
    raylib=raylib-5.5_linux_amd64
    links=(-lGL -lX11 -ldl)
fi
if [[ ! -f $raylib/lib/libraylib.a ]]; then
    bash build.sh pogema "$output/pogema" --cpu
fi
binary=$(mktemp "$output/.warehouse.XXXXXXXX")
trap 'rm -f "$binary"' EXIT
"${CC:-clang}" -O3 -march=native -fno-math-errno -fno-trapping-math \
    -fno-signed-zeros -fassociative-math -I. -Isrc -Ivendor -I"$raylib/include" \
    benchmark/warehouse.c "$raylib/lib/libraylib.a" "${links[@]}" \
    -lm -lpthread -o "$binary"
mv "$binary" "$output/warehouse"
