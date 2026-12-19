# VoxTrace Day 15: ONNX Export Parity & Latency Report

- **Generated:** 2026-12-19 16:20:57
- **Overall Status:** PASS
- **Combined ONNX Size:** 5.228 MB (target `< 12 MB`)
- **Worst Max Divergence:** 0.00000024 (target `< 0.00001`)
- **Worst Mean CPU Latency (1 thread):** 0.062 ms (target `< 45 ms`)

## Per-Expert Benchmark Summary

| Expert | ONNX File | Features | Scaler Fused | Size (MB) | Max Divergence | Mean Latency (ms) | p50 / p95 / p99 (ms) | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| English Expert (80k) | `models\voxtrace_english.onnx` | 314 | Yes | 4.444 | 0.00000024 | 0.062 | 0.061 / 0.067 / 0.070 | PASS |
| Malayalam Expert | `models\voxtrace_malayalam.onnx` | 314 | Yes | 0.784 | 0.00000006 | 0.024 | 0.024 / 0.025 / 0.027 | PASS |
