# Bank Conflict Benchmark Makefile

# CUDA compiler
NVCC = nvcc

# Compiler flags
NVCC_FLAGS = -O3 -arch=sm_80 -lcuda

# Target executable
TARGET = bank_conflict_benchmark

# Source file
SOURCE = bank_conflict_benchmark.cu

# Default target
all: $(TARGET)

# Compile the benchmark
$(TARGET): $(SOURCE)
	$(NVCC) $(NVCC_FLAGS) -o $(TARGET) $(SOURCE)

# Run the benchmark
run: $(TARGET)
	./$(TARGET)

# Clean build artifacts
clean:
	rm -f $(TARGET)

# Help target
help:
	@echo "Bank Conflict Benchmark Build System"
	@echo "====================================="
	@echo "Available targets:"
	@echo "  all     - Build the benchmark (default)"
	@echo "  run     - Build and run the benchmark"
	@echo "  clean   - Remove build artifacts"
	@echo "  help    - Show this help message"
	@echo ""
	@echo "Requirements:"
	@echo "  - NVIDIA GPU with compute capability 7.0+"
	@echo "  - CUDA toolkit installed"
	@echo "  - nvcc compiler in PATH"

.PHONY: all run clean help
