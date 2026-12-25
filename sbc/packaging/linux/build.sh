#!/usr/bin/env bash
# Make the two files of SBC for Linux, from the folder dist/SBC of
# PyInstaller (sbc/packaging/SBC.spec):
#   dist/SBC-<version>-amd64.deb   for Ubuntu, Debian and Mint
#   dist/SBC-x86_64.AppImage       one file, for the other systems
# The second name has no version, because SBC replaces this file when
# it updates itself.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../.." && pwd)
dist=$root/dist
version=$(sed -n 's/^__version__ = "\(.*\)"/\1/p' \
  "$root/sbc/src/sbc/__init__.py")
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
command -v desktop-file-validate > /dev/null || {
  echo "Install desktop-file-utils first" >&2
  exit 1
}

# What both files hold: the program, its icon and its kind of file.
tree() {
  install -d "$1/usr/lib" "$1/usr/bin"
  cp -a "$dist/SBC" "$1/usr/lib/sbc"
  ln -s ../lib/sbc/SBC "$1/usr/bin/sbc"
  install -Dm644 "$here/sbc.desktop" \
    "$1/usr/share/applications/sbc.desktop"
  install -Dm644 "$here/sbc.xml" "$1/usr/share/mime/packages/sbc.xml"
  install -Dm644 "$root/sbc/design/symbol.svg" \
    "$1/usr/share/icons/hicolor/scalable/apps/sbc.svg"
  install -Dm644 "$root/sbc/LICENSE" "$1/usr/share/doc/sbc/copyright"
  install -Dm644 "$root/LICENSE" \
    "$1/usr/share/doc/sbc/LICENSE-watex"
}

package=$work/package
tree "$package"
install -d "$package/DEBIAN"
cat > "$package/DEBIAN/control" <<END
Package: sbc-geophysics
Version: $version
Architecture: amd64
Maintainer: earthai-tech <kouadio.laurent@inphb.ci>
Installed-Size: $(du -sk "$package/usr" | cut -f1)
Depends: libc6 (>= 2.35), libegl1, libgl1, libfontconfig1, libdbus-1-3, libx11-6, libxcb1
Section: science
Priority: optional
Homepage: https://watex.readthedocs.io/en/latest/app/
Description: SBC, Geophysical Imaging
 Resistivity and induced polarization surveys: soundings, profiles,
 ERT, IP, SIP and SSIP. Free for 30 days, then it needs a key.
END
dpkg-deb --root-owner-group -Zxz --build "$package" \
  "$dist/SBC-$version-amd64.deb"

# The tools that make the single file, always the same ones.
bring() {
  curl -fsSL --retry 3 -o "$work/$1" \
    "https://github.com/AppImage/$2/$1"
  echo "$3  $work/$1" | sha256sum --check --quiet
}
bring appimagetool-x86_64.AppImage \
  appimagetool/releases/download/1.9.0 \
  46fdd785094c7f6e545b61afcfb0f3d98d8eab243f644b4b17698c01d06083d1
bring runtime-x86_64 type2-runtime/releases/download/20251108 \
  2fca8b443c92510f1483a883f60061ad09b46b978b2631c807cd873a47ec260d
chmod +x "$work/appimagetool-x86_64.AppImage"

single=$work/SBC.AppDir
tree "$single"
cat > "$single/AppRun" <<'END'
#!/bin/sh
exec "$APPDIR/usr/lib/sbc/SBC" "$@"
END
chmod 755 "$single/AppRun"
cp "$here/sbc.desktop" "$single/sbc.desktop"
cp "$root/docs/source/_static/sbc/sbc-cube.png" "$single/sbc.png"
ln -s sbc.png "$single/.DirIcon"
ARCH=x86_64 "$work/appimagetool-x86_64.AppImage" \
  --appimage-extract-and-run --no-appstream \
  --runtime-file "$work/runtime-x86_64" \
  "$single" "$dist/SBC-x86_64.AppImage"
ls -lh "$dist"/SBC-*
