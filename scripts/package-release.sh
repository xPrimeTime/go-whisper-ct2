#!/bin/bash
#
# Package the prebuilt CLI for Linux x86-64: binaries, every shared library except glibc,
# the Silero VAD model and the license texts.
#
# Run it on the oldest distribution to support: the archive needs the glibc it was built
# with, or newer. Build in a neutral directory such as /build, because compiled files
# contain the path. Needs patchelf, and a Debian-based system for the license texts.
#
# Usage: scripts/package-release.sh [output-dir]

set -euo pipefail
cd "$(dirname "$0")/.."

VERSION=$(sed -n 's/^project(whisper_ct2 VERSION \([0-9.]*\).*/\1/p' csrc/CMakeLists.txt)
NAME="go-whisper-ct2-$VERSION-linux-x64"
OUT=$(realpath -m "${1:-dist}")
DEST="$OUT/$NAME"

GOFLAGS=-trimpath make

rm -rf "$DEST"
mkdir -p "$DEST/lib" "$DEST/licenses"
cp bin/whisper-ct2 bin/whisper-benchmark csrc/assets/silero_vad_v6.onnx "$DEST/"

export LD_LIBRARY_PATH="$PWD/csrc/build:$PWD/.deps/ctranslate2-current/lib:$PWD/.deps/onnxruntime-current/lib"
ldd "$DEST/whisper-ct2" | awk '$2 == "=>" { print $1, $3 }' | while read -r soname path; do
    case "$soname" in
        libc.so.*|libm.so.*|libdl.so.*|libpthread.so.*|librt.so.*|libresolv.so.*) continue ;;
    esac
    [ -f "$path" ] || { echo "Error: $soname not found"; exit 1; }
    cp -L "$path" "$DEST/lib/$soname"
    # System libraries bring their Debian copyright file.
    package=$(dpkg-query -S "$(realpath "$path")" 2>/dev/null | head -n 1 | cut -d: -f1 || true)
    if [ -n "$package" ]; then
        cp -L "/usr/share/doc/$package/copyright" "$DEST/licenses/$package.txt"
    fi
done
unset LD_LIBRARY_PATH

chmod -R u+w "$DEST"
strip --strip-unneeded "$DEST"/lib/*.so.* "$DEST/whisper-ct2" "$DEST/whisper-benchmark"
patchelf --set-rpath '$ORIGIN/lib' "$DEST/whisper-ct2" "$DEST/whisper-benchmark"
for lib in "$DEST"/lib/*; do
    patchelf --set-rpath '$ORIGIN' "$lib"
done

cp LICENSE "$DEST/LICENSE"
CT2=$(echo .deps/src/CTranslate2-*)
cp "$CT2/LICENSE" "$DEST/licenses/CTranslate2.txt"
cp "$CT2/third_party/spdlog/LICENSE" "$DEST/licenses/spdlog.txt"
cp "$CT2/third_party/cpu_features/LICENSE" "$DEST/licenses/cpu_features.txt"
cp .deps/src/onednn-*/LICENSE "$DEST/licenses/oneDNN.txt"
cp .deps/src/onednn-*/THIRD-PARTY-PROGRAMS "$DEST/licenses/oneDNN-third-party.txt"
cp .deps/onnxruntime-current/LICENSE "$DEST/licenses/onnxruntime.txt"
cp .deps/onnxruntime-current/ThirdPartyNotices.txt "$DEST/licenses/onnxruntime-third-party.txt"
sed -n '1,/^\*\//p' csrc/third_party/pocketfft/pocketfft_hdronly.h > "$DEST/licenses/pocketfft.txt"
curl -sSfL -o "$DEST/licenses/silero-vad.txt" https://raw.githubusercontent.com/snakers4/silero-vad/master/LICENSE

GLIBC=$(cat "$DEST"/lib/* "$DEST/whisper-ct2" | strings | grep -oE '^GLIBC_2\.[0-9]+' | sort -Vu | tail -n 1 | cut -d_ -f2)
cat > "$DEST/README.txt" <<EOF
go-whisper-ct2 $VERSION, command-line tool for Linux x86-64
https://github.com/xPrimeTime/go-whisper-ct2

Everything needed is in this folder; keep its files together. Requires glibc $GLIBC or newer.

Download a model (needs git-lfs):

    git lfs install
    git clone https://huggingface.co/Systran/faster-whisper-small whisper-small-ct2

Transcribe, with the number of physical CPU cores as -threads:

    ./whisper-ct2 -model whisper-small-ct2 -compute-type int8 -threads 8 audio.wav

Run ./whisper-ct2 -help for all options. To use the Go library, build from source.

License: MIT (LICENSE). The bundled libraries in lib/ have their own licenses, in
licenses/. Only their debug symbols and search paths were changed, and they can be
replaced.
EOF

# onnxruntime is a prebuilt download and contains paths of Microsoft's build.
if grep -rlaE '/home/[a-z]|/Users/|/root/' "$DEST" | grep -vE '/licenses/|/libonnxruntime'; then
    echo "Error: the files above contain a personal path; build in a neutral directory"
    exit 1
fi

tar -C "$OUT" --owner=0 --group=0 --numeric-owner --sort=name -czf "$OUT/$NAME.tar.gz" "$NAME"
(cd "$OUT" && sha256sum "$NAME.tar.gz" | tee "$NAME.tar.gz.sha256")
