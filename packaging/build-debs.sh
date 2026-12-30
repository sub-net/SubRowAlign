#!/usr/bin/env bash
# Build the three SubRowAlign Debian packages from already-built release artifacts.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT=""
BIN=""
VERSION=""
ARCH=""
MULTIARCH=""

usage() {
    cat <<'EOF'
Usage: packaging/build-debs.sh --out-dir DIR [--bin-dir DIR] [--version VER] [--arch ARCH] [--multiarch TUPLE]
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --out-dir) OUT="$2"; shift 2 ;;
        --bin-dir) BIN="$2"; shift 2 ;;
        --version) VERSION="$2"; shift 2 ;;
        --arch) ARCH="$2"; shift 2 ;;
        --multiarch) MULTIARCH="$2"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
done

if [[ -z "${OUT}" ]]; then
    echo "error: --out-dir is required" >&2
    exit 2
fi

CARGO_VER="$(awk -F'"' '/^version[[:space:]]*=[[:space:]]*"/ { print $2; exit }' "${ROOT}/Cargo.toml")"
HDR="${ROOT}/crates/sub-rowalign-ffi/include/sub_rowalign.h"
HDR_VER="$(awk -F'"' '/^#define SUB_ROWALIGN_VERSION_STRING[[:space:]]+"/ { print $2; exit }' "${HDR}")"
VERSION="${VERSION:-$CARGO_VER}"
VERSION="${VERSION#v}"
if [[ ! "${VERSION}" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
    echo "error: invalid version ${VERSION}" >&2
    exit 2
fi
if [[ "${VERSION}" != "${CARGO_VER}" || "${VERSION}" != "${HDR_VER}" ]]; then
    echo "error: version ${VERSION} does not match Cargo.toml (${CARGO_VER}) or header (${HDR_VER})" >&2
    exit 1
fi

ARCH="${ARCH:-$(dpkg-architecture -qDEB_HOST_ARCH 2>/dev/null || dpkg --print-architecture)}"
MULTIARCH="${MULTIARCH:-$(dpkg-architecture -qDEB_HOST_MULTIARCH)}"
BIN="${BIN:-${CARGO_TARGET_DIR:-${ROOT}/target}/release}"
DEB_VER="${VERSION}-1"
SOMAJOR=0
MAINT="Sub-Net e.U. <info@sub-net.at>"
HOME_URL="https://git.exil.es/algo/SubRowAlign"

CLI="${BIN}/sub-rowalign"
SO="${BIN}/libsub_rowalign.so"
A="${BIN}/libsub_rowalign.a"
PC_IN="${ROOT}/crates/sub-rowalign-ffi/sub-rowalign.pc.in"

for f in "${CLI}" "${SO}" "${A}" "${HDR}" "${PC_IN}" "${ROOT}/LICENSE" "${ROOT}/README.md"; do
    [[ -f "${f}" ]] || { echo "error: missing ${f}" >&2; exit 1; }
done

SONAME="$(readelf -d "${SO}" | awk '/\(SONAME\)/ { gsub(/^\[|\]$/, "", $NF); print $NF; exit }')"
if [[ "${SONAME}" != "libsub_rowalign.so.${SOMAJOR}" ]]; then
    echo "error: SONAME is '${SONAME}', expected libsub_rowalign.so.${SOMAJOR}" >&2
    exit 1
fi

mkdir -p "${OUT}"
OUT="$(cd "${OUT}" && pwd)"
STAGE="$(mktemp -d)"
trap 'rm -rf "${STAGE}"' EXIT

size_kb() {
    du -sk --apparent-size --exclude=DEBIAN "$1" | awk '{ print $1 }'
}

shlib_depends() {
    local elf="$1"
    local fallback="libc6 (>= 2.34), libgcc-s1"
    if ! command -v dpkg-shlibdeps >/dev/null 2>&1; then
        printf '%s' "${fallback}"
        return
    fi
    local work="${STAGE}/shlib"
    mkdir -p "${work}/debian"
    cat > "${work}/debian/control" <<EOF
Source: sub-rowalign
Maintainer: ${MAINT}

Package: sub-rowalign
Architecture: ${ARCH}
EOF
    local line
    if line="$(cd "${work}" && dpkg-shlibdeps -O "${elf}" 2>/dev/null)"; then
        local deps
        deps="$(printf '%s\n' "${line}" | awk -F'^shlibs:Depends=' 'NF==2 { print $2; exit }')"
        if [[ -n "${deps}" ]]; then
            printf '%s' "${deps}"
            return
        fi
    fi
    printf '%s' "${fallback}"
}

write_copyright() {
    cat > "$1" <<'EOF'
Format: https://www.debian.org/doc/packaging-manuals/copyright-format/1.0/
Upstream-Name: SubRowAlign
Source: https://git.exil.es/algo/SubRowAlign

Files: *
Copyright: 2026 Sub-Net e.U. and SubRowAlign contributors
License: MIT
 Permission is hereby granted, free of charge, to any person obtaining a copy
 of this software and associated documentation files (the "Software"), to deal
 in the Software without restriction, including without limitation the rights
 to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 copies of the Software, and to permit persons to whom the Software is
 furnished to do so, subject to the following conditions:
 .
 The above copyright notice and this permission notice shall be included in all
 copies or substantial portions of the Software.
 .
 THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 SOFTWARE.
EOF
}

# CLI
CLI_ROOT="${STAGE}/cli"
install -d -m 0755 "${CLI_ROOT}/DEBIAN" "${CLI_ROOT}/usr/bin" "${CLI_ROOT}/usr/share/doc/sub-rowalign"
install -m 0755 "${CLI}" "${CLI_ROOT}/usr/bin/sub-rowalign"
write_copyright "${CLI_ROOT}/usr/share/doc/sub-rowalign/copyright"
install -m 0644 "${ROOT}/README.md" "${CLI_ROOT}/usr/share/doc/sub-rowalign/README.md"
CLI_DEB="${OUT}/sub-rowalign_${DEB_VER}_${ARCH}.deb"
cat > "${CLI_ROOT}/DEBIAN/control" <<EOF
Package: sub-rowalign
Version: ${DEB_VER}
Architecture: ${ARCH}
Maintainer: ${MAINT}
Installed-Size: $(size_kb "${CLI_ROOT}")
Section: utils
Priority: optional
Homepage: ${HOME_URL}
Depends: $(shlib_depends "${CLI_ROOT}/usr/bin/sub-rowalign")
Description: Orchard and row-crop trunk registration command-line tool
 SubRowAlign aligns detected tree and plant stems to surveyed planting-row
 slots using RANSAC, cascade-graph association, gap-penalized DTW, and an
 online trunk-width particle filter.
 .
 This package installs /usr/bin/sub-rowalign.
EOF
dpkg-deb --root-owner-group --build "${CLI_ROOT}" "${CLI_DEB}" >/dev/null

# Runtime library
LIB_PKG="libsubrowalign${SOMAJOR}"
LIB_ROOT="${STAGE}/lib"
install -d -m 0755 \
    "${LIB_ROOT}/DEBIAN" \
    "${LIB_ROOT}/usr/lib/${MULTIARCH}" \
    "${LIB_ROOT}/usr/share/doc/${LIB_PKG}"
install -m 0644 "${SO}" "${LIB_ROOT}/usr/lib/${MULTIARCH}/libsub_rowalign.so.${VERSION}"
ln -s "libsub_rowalign.so.${VERSION}" "${LIB_ROOT}/usr/lib/${MULTIARCH}/libsub_rowalign.so.${SOMAJOR}"
write_copyright "${LIB_ROOT}/usr/share/doc/${LIB_PKG}/copyright"
printf 'activate-noawait ldconfig\n' > "${LIB_ROOT}/DEBIAN/triggers"
printf 'libsub_rowalign %s %s (>= %s)\n' "${SOMAJOR}" "${LIB_PKG}" "${VERSION}" > "${LIB_ROOT}/DEBIAN/shlibs"
LIB_DEB="${OUT}/${LIB_PKG}_${DEB_VER}_${ARCH}.deb"
cat > "${LIB_ROOT}/DEBIAN/control" <<EOF
Package: ${LIB_PKG}
Version: ${DEB_VER}
Architecture: ${ARCH}
Multi-Arch: same
Maintainer: ${MAINT}
Installed-Size: $(size_kb "${LIB_ROOT}")
Section: libs
Priority: optional
Homepage: ${HOME_URL}
Depends: $(shlib_depends "${LIB_ROOT}/usr/lib/${MULTIARCH}/libsub_rowalign.so.${VERSION}")
Description: SubRowAlign C99 runtime library
 Shared library for gap-tolerant planting-row registration and online
 trunk-width particle filter localization.
EOF
dpkg-deb --root-owner-group --build "${LIB_ROOT}" "${LIB_DEB}" >/dev/null

# Development files
DEV_ROOT="${STAGE}/dev"
install -d -m 0755 \
    "${DEV_ROOT}/DEBIAN" \
    "${DEV_ROOT}/usr/include" \
    "${DEV_ROOT}/usr/lib/${MULTIARCH}/pkgconfig" \
    "${DEV_ROOT}/usr/share/doc/libsubrowalign-dev"
install -m 0644 "${HDR}" "${DEV_ROOT}/usr/include/sub_rowalign.h"
install -m 0644 "${A}" "${DEV_ROOT}/usr/lib/${MULTIARCH}/libsub_rowalign.a"
ln -s "libsub_rowalign.so.${SOMAJOR}" "${DEV_ROOT}/usr/lib/${MULTIARCH}/libsub_rowalign.so"
sed \
    -e "s|@PREFIX@|/usr|g" \
    -e "s|@LIBDIR@|\${exec_prefix}/lib/${MULTIARCH}|g" \
    -e "s|@INCLUDEDIR@|\${prefix}/include|g" \
    -e "s|@VERSION@|${VERSION}|g" \
    "${PC_IN}" > "${DEV_ROOT}/usr/lib/${MULTIARCH}/pkgconfig/sub-rowalign.pc"
write_copyright "${DEV_ROOT}/usr/share/doc/libsubrowalign-dev/copyright"
DEV_DEB="${OUT}/libsubrowalign-dev_${DEB_VER}_${ARCH}.deb"
cat > "${DEV_ROOT}/DEBIAN/control" <<EOF
Package: libsubrowalign-dev
Version: ${DEB_VER}
Architecture: ${ARCH}
Multi-Arch: same
Maintainer: ${MAINT}
Installed-Size: $(size_kb "${DEV_ROOT}")
Section: libdevel
Priority: optional
Homepage: ${HOME_URL}
Depends: ${LIB_PKG} (= ${DEB_VER})
Description: SubRowAlign C99 development files
 Header, static library, unversioned shared-library symlink, and pkg-config
 metadata for libsub_rowalign.
EOF
dpkg-deb --root-owner-group --build "${DEV_ROOT}" "${DEV_DEB}" >/dev/null

(
    cd "${OUT}"
    sha256sum "$(basename "${CLI_DEB}")" "$(basename "${LIB_DEB}")" "$(basename "${DEV_DEB}")" > SHA256SUMS
)

echo "Built:"
ls -l "${CLI_DEB}" "${LIB_DEB}" "${DEV_DEB}" "${OUT}/SHA256SUMS"
