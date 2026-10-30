@echo off
setlocal enabledelayedexpansion

echo Building Rust core...
cargo build -p swopp3_performance_model --release

echo Building C ABI...
cargo build -p swopp3_performance_model_ffi --release

echo Building Python wheel...
cd py
maturin build --release
cd ..
echo Done.
