#!/bin/bash
# Build both macOS slices and wrap the C ABI for SwiftPM. Requires Xcode and rustup.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $(uname -s) != Darwin ]]; then
    echo "Run this build on macOS with Xcode." >&2
    exit 1
fi

export MACOSX_DEPLOYMENT_TARGET=13.0
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$PWD/target}"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
output="$PWD/swift/LaceleafCore/CLaceleaf.xcframework"
framework="$tmp/CLaceleaf.framework"
version="$framework/Versions/A"
mkdir -p "$version"/{Headers,Modules,Resources}
ln -s A "$framework/Versions/Current"
for item in CLaceleaf Headers Modules Resources; do
    ln -s "Versions/Current/$item" "$framework/$item"
done
cp crates/laceleaf-ffi/include/laceleaf.h "$version/Headers/"
cat > "$version/Modules/module.modulemap" <<'MAP'
framework module CLaceleaf {
    umbrella header "laceleaf.h"
    export *
}
MAP
plist="$version/Resources/Info.plist"
plutil -create xml1 "$plist"
plutil -insert CFBundleIdentifier -string org.laceleaf.CLaceleaf "$plist"
plutil -insert CFBundleName -string CLaceleaf "$plist"
plutil -insert CFBundleExecutable -string CLaceleaf "$plist"
plutil -insert CFBundlePackageType -string FMWK "$plist"
plutil -insert CFBundleVersion -string 1 "$plist"
plutil -insert CFBundleShortVersionString -string 1.0 "$plist"
plutil -insert CFBundleSupportedPlatforms -json '["MacOSX"]' "$plist"

export LC_ALL=C
printf '%s\n' _ll_open _ll_close _ll_call _ll_query_open _ll_query_next_ipc \
    _ll_query_close _ll_free_str _ll_free_bytes | sort > "$tmp/expected"
slices=()
for arch in aarch64 x86_64; do
    target="$arch-apple-darwin"
    rustup target add "$target"
    cargo rustc --locked --release --target "$target" -p laceleaf-ffi --lib -- \
        -C link-arg=-Wl,-install_name,@rpath/CLaceleaf.framework/Versions/A/CLaceleaf
    slice="$CARGO_TARGET_DIR/$target/release/liblaceleaf_core.dylib"
    xcrun nm -gUj "$slice" | sort > "$tmp/actual"
    diff -u "$tmp/expected" "$tmp/actual"
    slices+=("$slice")
done

lib="$version/CLaceleaf"
xcrun lipo -create "${slices[@]}" -output "$lib"
xcrun lipo "$lib" -verify_arch arm64 x86_64
xcrun strip -x "$lib"
codesign --force --sign - "$framework"
codesign --verify --all-architectures "$framework"
echo "Stripped universal framework binary size in bytes"
wc -c < "$lib"
xcrun clang -std=c11 -I "$version/Headers" crates/laceleaf-ffi/smoke/smoke.c \
    -F "$tmp" -framework CLaceleaf -Wl,-rpath,@executable_path -o "$tmp/smoke"
"$tmp/smoke" "$tmp/bucket"

xcodebuild -create-xcframework -framework "$framework" \
    -output "$tmp/CLaceleaf.xcframework"
# Only replace a previous generated bundle after the new one has passed the checks.
if [[ -e "$output" ]]; then
    mv "$output" "$tmp/previous.xcframework"
fi
mv "$tmp/CLaceleaf.xcframework" "$output"
