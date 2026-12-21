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
mkdir "$tmp/Headers"
cp crates/laceleaf-ffi/include/laceleaf.h "$tmp/Headers/"
cat > "$tmp/Headers/module.modulemap" <<'MAP'
module CLaceleaf {
    header "laceleaf.h"
    export *
}
MAP

export LC_ALL=C
printf '%s\n' _ll_open _ll_close _ll_call _ll_query_open _ll_query_next_ipc \
    _ll_query_close _ll_free_str _ll_free_bytes | sort > "$tmp/expected"
slices=()
for arch in aarch64 x86_64; do
    target="$arch-apple-darwin"
    rustup target add "$target"
    cargo rustc --locked --release --target "$target" -p laceleaf-ffi --lib -- \
        -C link-arg=-Wl,-install_name,@rpath/libCLaceleaf.dylib
    slice="$CARGO_TARGET_DIR/$target/release/liblaceleaf_core.dylib"
    xcrun nm -gUj "$slice" | sort > "$tmp/actual"
    diff -u "$tmp/expected" "$tmp/actual"
    slices+=("$slice")
done

lib="$tmp/libCLaceleaf.dylib"
xcrun lipo -create "${slices[@]}" -output "$lib"
xcrun lipo "$lib" -verify_arch arm64 x86_64
xcrun strip -x "$lib"
codesign --force --sign - "$lib"
codesign --verify --all-architectures "$lib"
echo "Stripped universal dylib size in bytes"
wc -c < "$lib"
xcrun clang -std=c11 -I "$tmp/Headers" crates/laceleaf-ffi/smoke/smoke.c \
    -L "$tmp" -lCLaceleaf -Wl,-rpath,@executable_path -o "$tmp/smoke"
"$tmp/smoke" "$tmp/bucket"

xcodebuild -create-xcframework -library "$lib" -headers "$tmp/Headers" \
    -output "$tmp/CLaceleaf.xcframework"
# Only replace a previous generated bundle after the new one has passed the checks.
if [[ -e "$output" ]]; then
    mv "$output" "$tmp/previous.xcframework"
fi
mv "$tmp/CLaceleaf.xcframework" "$output"
