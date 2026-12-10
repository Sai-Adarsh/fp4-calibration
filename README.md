# FP4 and INT4 calibration

## What it is

Compare E2M1 FP4 and INT4 on a byte model, or measure perplexity and throughput for quantized GGUF checkpoints.

## How to run

Run from the repo root with CMake 3.24+, a C++20 compiler, and OpenSSL development files.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
./build/quant_calibrate
```

## Reference

[Calibration, GGUF setup, and TinyStories results](docs/reference.md)
