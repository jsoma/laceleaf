# Core v1 proving workflow

Run from the repository root with pytest, PyArrow and DuckDB installed. The file is named
`proving.py` so the Python-only suite can still run without compiled Rust artifacts.

```sh
cargo build --release --features query -p laceleaf-core --example proving
cargo build --release -p laceleaf-ffi
export LACELEAF_PROBE="$PWD/target/release/examples/proving"
export LACELEAF_LIB="$PWD/target/release/liblaceleaf_core.so"
python -m pytest -q tests/core_v1/proving.py --durations=0
```

On macOS use the corresponding `.dylib`. Each test runs once through Rust and once
through ctypes. Each client is a separate process. A reply to the query-open command
is the synchronization point for concurrent writes. No sleeps are needed. The IPC
file lives inside the temporary bucket and is read only after the stream closes.
The storage crate's unit tests cover the private stage/publish compaction race.
Pytest durations include process startup, fixture setup and assertions.
