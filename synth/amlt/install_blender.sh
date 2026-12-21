#!/usr/bin/env bash
# Usage: source amlt/install_blender.sh
set -euo pipefail
[[ $(uname -sm) == "Linux x86_64" ]] || { echo 'Requires Linux x86_64' >&2; exit 1; }
SUDO=""
if [[ $UID != 0 ]] && command -v sudo >/dev/null; then
    SUDO="sudo"
fi
if ! command -v curl >/dev/null || ! command -v xz >/dev/null; then
    $SUDO apt-get update -qq
    $SUDO env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends ca-certificates curl xz-utils
fi
version=5.3.0
name=blender-$version-linux-x64
sha=dacb8264197a3f7fda6001285a5a506fc97ee943881261c2c3bd63c882f22e05
if [[ -z "${BLENDER_CACHE:-}" ]]; then
    if [[ -d /scratch && -w /scratch ]]; then
        cache="/scratch/insert-blender-$UID"
    else
        cache="${TMPDIR:-/tmp}/insert-blender-$UID"
    fi
else
    cache="$BLENDER_CACHE"
fi
mkdir -p "$cache"
export BLENDER_EXE="$cache/$name/blender"
if [[ ! -x "$BLENDER_EXE" ]]; then
    archive="${BLENDER_ARCHIVE:-}"
    if [[ -z "$archive" ]]; then
        for candidate in "vendor/$name.tar.xz" "${OUTPUT_DIR:-}/.cache/$name.tar.xz" "$cache/$name.tar.xz"; do
            if [[ -n "$candidate" && -f "$candidate" ]]; then
                archive="$candidate"
                break
            fi
        done
    fi
    if [[ -z "$archive" || ! -f "$archive" ]]; then
        archive="$cache/$name.tar.xz"
        curl --fail --location --show-error --silent --retry 5 --retry-all-errors --connect-timeout 30 \
            "https://download.blender.org/release/Blender5.3/$name.tar.xz" -o "$archive.part"
        echo "$sha  $archive.part" | sha256sum -c -
        mv "$archive.part" "$archive"
    else
        echo "$sha  $archive" | sha256sum -c -
    fi
    stage=$(mktemp -d "$cache/unpack.XXXXXXXX")
    tar -xJf "$archive" -C "$stage"
    mv "$stage/$name" "$cache/"
    rmdir "$stage"
fi
if ldd "$BLENDER_EXE" | grep -q 'not found'; then
    if [[ ( $UID != 0 && -z "$SUDO" ) || ${INSTALL_SYSTEM_LIBS:-1} == 0 ]]; then
        ldd "$BLENDER_EXE" | grep 'not found' >&2
        echo 'Missing shared libraries: use an image with Blender dependencies (see README).' >&2
        exit 1
    fi
    $SUDO apt-get update -qq
    $SUDO env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends \
        libx11-6 libxi6 libxrender1 libxfixes3 libxkbcommon0 libsm6 libice6 \
        libxxf86vm1 libxext6 libxrandr2 libxcursor1 libgl1 libegl1 libgomp1 libdbus-1-3
fi
"$BLENDER_EXE" --version
