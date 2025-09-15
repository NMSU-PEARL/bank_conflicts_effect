#!/bin/bash

echo "GPU Shared Memory Bank Conflict Benchmark"
echo "=========================================="

# Compile
echo "Compiling..."
make clean > /dev/null 2>&1
make

# Run benchmark
echo "Running benchmark..."
./bank_conflict_benchmark