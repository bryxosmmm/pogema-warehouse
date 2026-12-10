#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo 'Usage: bash build.sh pogema [OUT] [--cpu | --web] [--float] [--debug]' >&2
}
[[ ${1:-} == pogema ]] || { usage; exit 1; }
shift
out=
if [[ $# -gt 0 && $1 != -* ]]; then
    out=$1
    shift
fi
mode=train
precision=()
debug=0
for arg in "$@"; do
    case $arg in
        --cpu|--web)
            [[ $mode == train ]] || { usage; exit 1; }
            mode=${arg#--}
            ;;
        --float) precision=(-DPRECISION_FLOAT) ;;
        --debug) debug=1 ;;
        *) usage; exit 1 ;;
    esac
done

env_header=ocean/pogema/pogema.h
defines=(-DENV_HEADER=\"$env_header\" -DPUFFER_ENV_NAME=\"pogema\")
for key in POGEMA_RADIUS POGEMA_OBSERVATION POGEMA_MAP_WIDTH POGEMA_MAP_HEIGHT POGEMA_MAX_AGENTS; do
    if [[ -n ${!key:-} ]]; then
        [[ ${!key} =~ ^[0-9]+$ ]] || { echo "Invalid $key" >&2; exit 1; }
        defines+=("-D$key=${!key}")
    fi
done

case "$mode:$(uname -s)" in
    web:*) raylib=raylib-5.5_webassembly; ext=zip ;;
    *:Darwin) raylib=raylib-5.5_macos; ext=tar.gz ;;
    *:Linux) raylib=raylib-5.5_linux_amd64; ext=tar.gz ;;
    *) echo 'Unsupported desktop platform' >&2; exit 1 ;;
esac
if [[ ! -f $raylib/lib/libraylib.a ]]; then
    tmp=$(mktemp -d)
    trap 'rm -rf "$tmp"' EXIT
    curl -fsSL "https://github.com/raysan5/raylib/releases/download/5.5/$raylib.$ext" -o "$tmp/raylib.$ext"
    if [[ $ext == zip ]]; then unzip -q "$tmp/raylib.$ext"; else tar xzf "$tmp/raylib.$ext"; fi
fi
includes=(-I. -Isrc -Ivendor -I"$raylib/include")
archive="$raylib/lib/libraylib.a"
opt=(-O2)
if (( debug )); then opt=(-O0 -g); fi

if [[ $mode == web ]]; then
    [[ -n $out ]] || out=build/web/pogema/game.html
    mkdir -p "$(dirname "$out")"
    site=${PUFFER_WEBSITE_DIR:-../docker/puffer.ai}
    preload=(--preload-file config/default.ini --preload-file config/pogema.ini)
    if [[ -f $site/config/pogema_web.ini ]]; then
        preload+=(--preload-file "$site/config/pogema_web.ini@config/pogema_web.ini")
    fi
    for weights in "$site/docs/assets/models/pogema_web_weights.bin" "$site/docs/assets/models/pogema_weights.bin"; do
        if [[ -f $weights ]]; then
            preload+=(--preload-file "$weights@resources/pogema/pogema_weights.bin")
            break
        fi
    done
    emcc "${opt[@]}" src/puffercpu.c "$archive" "${includes[@]}" "${defines[@]}" \
        -DPUFFERCPU_EVAL_MAIN -DPLATFORM_WEB -DGRAPHICS_API_OPENGL_ES3 \
        -sUSE_GLFW=3 -sUSE_WEBGL2=1 -sASYNCIFY -sFORCE_FILESYSTEM=1 \
        -sINITIAL_MEMORY=32MB -sALLOW_MEMORY_GROWTH -sSTACK_SIZE=512KB \
        --js-library vendor/puf_web_vsync.js --shell-file vendor/minshell.html \
        "${preload[@]}" -o "$out"
else
    if [[ $(uname -s) == Darwin ]]; then
        omp_prefix=$(brew --prefix libomp)
        omp=(-Xclang -fopenmp -I"$omp_prefix/include" -L"$omp_prefix/lib" -lomp)
        graphics=(-framework Cocoa -framework IOKit -framework CoreVideo -framework OpenGL)
    else
        omp=(-fopenmp)
        graphics=(-lGL)
    fi

    if [[ $mode == cpu ]]; then
        [[ -n $out ]] || out=pogema
        simd=()
        if [[ $(uname -m) == x86_64 ]]; then simd=(-mavx2 -mfma); fi
        "${CC:-clang}" "${opt[@]}" "${simd[@]}" "${includes[@]}" "${defines[@]}" \
            -Wall -Wno-narrowing -Wno-unreachable-code -DPLATFORM_DESKTOP -DPUFFERCPU_EVAL_MAIN \
            src/puffercpu.c "$archive" "${graphics[@]}" -lm -lpthread "${omp[@]}" -o "$out"
    else
        [[ -n $out ]] || out=puffer
        cuda=${CUDA_HOME:-${CUDA_PATH:-}}
        if [[ -z $cuda ]]; then
            nvcc_path=$(command -v nvcc) || { echo 'Set CUDA_HOME or put nvcc on PATH' >&2; exit 1; }
            cuda=$(dirname "$(dirname "$nvcc_path")")
        fi
        nvcc=("$cuda/bin/nvcc")
        if command -v ccache >/dev/null; then nvcc=(ccache "${nvcc[@]}"); fi
        nccl_include=()
        nccl_lib=()
        for dir in /usr/include "$cuda/include"; do
            if [[ -f $dir/nccl.h ]]; then nccl_include=(-I"$dir"); break; fi
        done
        for dir in /usr/lib/x86_64-linux-gnu "$cuda/lib64"; do
            if [[ -f $dir/libnccl.so || -f $dir/libnccl.so.2 ]]; then nccl_lib=(-L"$dir"); break; fi
        done
        if [[ ${#nccl_include[@]} == 0 || ${#nccl_lib[@]} == 0 ]]; then
            nccl=$(python -c 'import nvidia.nccl, os; print(os.path.dirname(nvidia.nccl.__file__))' 2>/dev/null || true)
            if [[ -n $nccl ]]; then
                if [[ ${#nccl_include[@]} == 0 ]]; then nccl_include=(-I"$nccl/include"); fi
                if [[ ${#nccl_lib[@]} == 0 ]]; then nccl_lib=(-L"$nccl/lib"); fi
            fi
        fi
        "${nvcc[@]}" "${opt[@]}" --threads 0 -arch="${NVCC_ARCH:-native}" -std=c++17 \
            "${includes[@]}" -I"$cuda/include" -I"$cuda/include/cccl" "${nccl_include[@]}" \
            "${defines[@]}" -DENV_NAME=pogema -DPUFFER_POGEMA -DPUFFERLIB_BUILD_MAIN \
            -Xcompiler=-DPLATFORM_DESKTOP -Xcompiler=-fopenmp \
            -Xcompiler=-Wno-narrowing -Xcompiler=-Wno-unreachable-code \
            --diag-suppress=2361 --diag-suppress=111 --diag-suppress=128 \
            "${precision[@]}" src/pufferl.cu "$archive" -L"$cuda/lib64" "${nccl_lib[@]}" \
            -lcudart -lnccl -lnvidia-ml -lcublas -lcusolver -lcurand \
            -lm -Xlinker=-lpthread -lomp5 "${graphics[@]}" -o "$out"
    fi
fi
printf 'Built: %s\n' "$out"
