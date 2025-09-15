# GPU Shared Memory Bank Conflict Benchmark

Demonstrates the performance impact of shared memory bank conflicts on GPU execution time.

## What It Does

Tests three memory access patterns:
- **No conflicts**: Consecutive access (optimal)
- **Partial conflicts**: Stride-2 access (moderate impact)  
- **Severe conflicts**: All threads access same bank (worst case)

## Requirements

- NVIDIA GPU with CUDA support
- CUDA Toolkit installed

## Usage

```bash
./run_benchmark.sh
```

## Expected Results

- **500%+ performance degradation** for severe bank conflicts
- **~2% degradation** for partial conflicts
- Clear evidence that bank conflicts significantly impact GPU performance

## Files

- `bank_conflict_benchmark.cu` - Source code
- `run_benchmark.sh` - Run script (handles CUDA paths automatically)
- `reviewer_response_with_results.md` - Complete results for journal submission

## Purpose

Provides experimental evidence that shared memory bank conflict modeling is critical for accurate GPU performance simulation, addressing reviewer concerns about modeling complexity vs. accuracy.