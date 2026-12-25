#!/usr/bin/env bash
# Try the files of SBC for Linux as a person does. It needs xvfb-run.
#   try.sh deb    after the installation of the package
#   try.sh file   the single file, and its update at the next start
# The pictures go in the folder "pictures".
set -euo pipefail

file=$(cd "$(dirname "$0")/../../.." && pwd)/dist/SBC-x86_64.AppImage
# A container can not mount the single file, so it is extracted.
[ -e /dev/fuse ] || export APPIMAGE_EXTRACT_AND_RUN=1
export LC_ALL=C.UTF-8

self_test() {
  if ! timeout 300 xvfb-run -a "$1" --self-test pictures; then
    cat pictures/error.txt || true
    exit 1
  fi
  ls pictures
}

if [ "$1" = deb ]; then
  self_test sbc
  test "$(xdg-mime query default application/x-sbc-project)" \
    = sbc.desktop
  exit
fi

chmod +x "$file"
self_test "$file"

# A new version waits. SBC must take its place and open again.
export HOME
HOME=$(mktemp -d)
export XDG_DATA_HOME=$HOME/data XDG_CONFIG_HOME=$HOME/config
place=$HOME/SBC-x86_64.AppImage
cp "$file" "$place"
folder=$XDG_DATA_HOME/SBC/updates
mkdir -p "$folder" "$XDG_CONFIG_HOME/earthai-tech"
new=$folder/SBC-99.0.0-setup.AppImage
cp "$file" "$new"
# The end of the file is free, so this makes another good program.
echo new >> "$new"
sum=$(sha256sum "$new" | cut -d' ' -f1)
cat > "$XDG_CONFIG_HOME/earthai-tech/SBC.conf" <<END
[updates]
auto=false
ready=99.0.0
sum=$sum
END
xvfb-run -a bash -c '"$1" --no-splash; sleep 25; pgrep -x SBC \
  > "$HOME/open"; pkill -x SBC; sleep 2' try "$place" || true
echo "$sum  $place" | sha256sum --check
test -s "$HOME/open"  # It is open again.
test ! -e "$new"
echo "The update worked"
