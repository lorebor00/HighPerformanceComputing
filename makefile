###############################################################################
#
# SUFFIX ARRAY - Sequential, CUDA and OpenMP Implementation
# High Performance Computing Project
#
###############################################################################

# Compiler settings
NVCC = nvcc
NVCC_FLAGS = -Xcompiler -fopenmp
NVCC_ARCH = -arch=sm_86  # 3060 Ti
CC = gcc
CXX = g++
CC_FLAGS = -fopenmp -Wall -Wextra -std=c11
LDFLAGS = -lm

# Test parameters
MEMORY_SIZES_MB := 1 50 100 200 500
OPT_LEVELS := 0 1 2 3
OMP_THREADS := 1 2 4 8 16
NUM_ARRAYS := 8       # Number of main data structures in Manber-Myers
ONE_MB := 1048576     # 1024 * 1024
SIZE_OF_INT := 4      # sizeof(int) in bytes
ITERATIONS := 3       # Number of test iterations
SEED := 42            # Random seed

# Test execution parameters
TIMEOUT_SECONDS := 600
CUDA_DEVICE := 0

# Directory structure
TEST_DATA_DIR := test_data
BUILD_DIR := build

# Source files
SOURCE_CUDA := suffix_array_cuda.cu
SOURCE_OMP := suffix_array_omp.c
SOURCE_SEQ := suffix_array_seq.c
EXECUTABLE_CUDA := sa_cuda
EXECUTABLE_OMP := sa_omp
EXECUTABLE_SEQ := sa_seq

# Python scripts
PLOT_CUDA := plot_cuda_performance.py
PLOT_OMP := plot_omp_performance.py

###############################################################################
# MAIN TARGETS
###############################################################################

.PHONY: all clean test help setup compile_all test_all analysis

# Default target
all: setup compile_all

# Help target
help:
	@echo "====================================================================="
	@echo "Suffix Array - Sequential, CUDA and OpenMP Implementation"
	@echo "====================================================================="
	@echo "Main targets:"
	@echo "  make all           	- Setup and compile all versions"
	@echo "  make setup          	- Create directories and test data"
	@echo "  make compile_all   	- Compile all implementations"
	@echo "  make test         		- Run all tests"
	@echo "  make analysis          - Aggregates results, analysis and plots"
	@echo "  make clean             - Remove all generated files"
	@echo "====================================================================="

# Setup directories and test data
setup: create_directories generate_test_data

# Compile all versions
compile_all: compile_seq_all compile_cuda_all compile_omp_all 

# Run all tests
test: test_seq_all test_cuda_all test_omp_all


analysis: 
	@echo "Running analysis pipeline..."
	@python3 $(PLOT_OMP) 2>/dev/null || echo "OpenMP plots failed"
	@python3 $(PLOT_CUDA) 2>/dev/null || echo "CUDA plots failed"
	@echo "Analysis complete! Check Plots/ and Tables/ directories"


# Clean everything
clean:
	@echo "Cleaning all generated files..."
	@rm -rf $(BUILD_DIR) $(TEST_DATA_DIR)
	@rm -rf Informations Data_Output Plots Tables
	@echo "Clean complete!"

###############################################################################
# DIRECTORY CREATION
###############################################################################

create_directories:
	@echo "Creating directory structure..."
	
	# Build and test
	@mkdir -p $(BUILD_DIR) $(TEST_DATA_DIR)
	
	# CUDA directories
	@for opt in $(OPT_LEVELS); do \
		mkdir -p Informations/CUDA_SA/ManberMyers_CUDA/opt$$opt; \
		mkdir -p Data_Output/CUDA_SA/ManberMyers_CUDA/opt$$opt; \
	done
	
	# OpenMP directories with threads
	@for opt in $(OPT_LEVELS); do \
		for threads in $(OMP_THREADS); do \
			mkdir -p Informations/OMP_SA/ManberMyers_OMP/opt$$opt/threads$$threads; \
			mkdir -p Data_Output/OMP_SA/ManberMyers_OMP/opt$$opt/threads$$threads; \
		done; \
	done
	
	# Sequential directories
	@for opt in $(OPT_LEVELS); do \
		mkdir -p Informations/SEQUENTIAL/opt$$opt; \
		mkdir -p Data_Output/SEQUENTIAL/opt$$opt; \
	done
	
	# Plot and table directories
	@mkdir -p Plots/CUDA_SA Plots/OMP_SA
	@mkdir -p Tables

###############################################################################
# TEST DATA GENERATION
###############################################################################

generate_test_data:
	@echo "Generating test data..."
	@mkdir -p $(TEST_DATA_DIR)
	
	# Generate files with RANDOM content
	@for size_mb in $(MEMORY_SIZES_MB); do \
		output_file=$(TEST_DATA_DIR)/input_$${size_mb}MB.txt; \
		if [ ! -f $$output_file ]; then \
			echo "  Creating $$output_file..."; \
			string_size_bytes=$$((size_mb * $(ONE_MB) / $(NUM_ARRAYS))); \
			num_chars=$$((string_size_bytes / $(SIZE_OF_INT))); \
			python3 -c "import random; import string; \
				chars = string.ascii_lowercase; \
				text = ''.join(random.choice(chars) for _ in range($$num_chars)); \
				open('$$output_file', 'w').write(text)" 2>/dev/null || \
			dd if=/dev/urandom bs=1024 count=$$((size_mb * 128)) 2>/dev/null | \
				tr -dc 'a-z' | head -c $$num_chars > $$output_file; \
		fi; \
	done


###############################################################################
# SEQUENTIAL COMPILATION
###############################################################################

compile_seq_all: $(foreach opt,$(OPT_LEVELS),compile_seq_opt$(opt))

compile_seq_opt%:
	@if [ -f $(SOURCE_SEQ) ]; then \
		echo "Compiling Sequential with -O$*..."; \
		$(CC) -O$* -o $(BUILD_DIR)/$(EXECUTABLE_SEQ)_opt$*.exe \
			$(SOURCE_SEQ) sa_utils.c $(LDFLAGS) || echo "Sequential compilation failed"; \
	else \
		echo "Sequential source not found: $(SOURCE_SEQ)"; \
	fi

###############################################################################
# CUDA COMPILATION
###############################################################################

compile_cuda_all: $(foreach opt,$(OPT_LEVELS),compile_cuda_opt$(opt))

compile_cuda_opt%:
	@echo "Compiling CUDA with -O$*..."
	@$(NVCC) -O$* $(NVCC_ARCH) $(NVCC_FLAGS) \
		-o $(BUILD_DIR)/$(EXECUTABLE_CUDA)_opt$*.exe \
		$(SOURCE_CUDA) sa_utils.c $(LDFLAGS) || echo "CUDA compilation failed"; \

###############################################################################
# OPENMP COMPILATION
###############################################################################

compile_omp_all: $(foreach opt,$(OPT_LEVELS),compile_omp_opt$(opt))

compile_omp_opt%:
	@echo "Compiling OpenMP with -O$*..."
	@$(CC) -O$* $(CC_FLAGS) \
		-o $(BUILD_DIR)/$(EXECUTABLE_OMP)_opt$*.exe \
		$(SOURCE_OMP) sa_utils.c $(LDFLAGS) || echo "OpenMP compilation failed"; \

###############################################################################
# SEQUENTIAL TESTING
###############################################################################

test_seq_all: $(foreach opt,$(OPT_LEVELS),test_seq_opt$(opt))

test_seq_opt%:
	@if [ -f $(BUILD_DIR)/$(EXECUTABLE_SEQ)_opt$*.exe ]; then \
		echo ""; \
		echo "=== Testing Sequential with -O$* ==="; \
		for size_mb in $(MEMORY_SIZES_MB); do \
			input_file=$(TEST_DATA_DIR)/input_$${size_mb}MB.txt; \
			if [ -f $$input_file ]; then \
				echo "  Testing $${size_mb}MB..."; \
				echo "    Command: $(BUILD_DIR)/$(EXECUTABLE_SEQ)_opt$*.exe $$input_file $*"; \
				timeout $(TIMEOUT_SECONDS)s \
					$(BUILD_DIR)/$(EXECUTABLE_SEQ)_opt$*.exe $$input_file $* 2>&1 | \
					tee /dev/tty | grep -E "(Longest|Time|repeated)" >/dev/null || \
					echo "    Timeout/Error occurred"; \
				echo ""; \
			fi; \
		done; \
	else \
		echo "Sequential executable not found for -O$*"; \
	fi

###############################################################################
# CUDA TESTING
###############################################################################

test_cuda_all: $(foreach opt,$(OPT_LEVELS),test_cuda_opt$(opt))

test_cuda_opt%:
	@echo ""
	@echo "=== Testing CUDA with -O$* ==="
	@for size_mb in $(MEMORY_SIZES_MB); do \
		input_file=$(TEST_DATA_DIR)/input_$${size_mb}MB.txt; \
		if [ -f $$input_file ]; then \
			echo "  Testing $${size_mb}MB..."; \
			echo "    Command: CUDA_VISIBLE_DEVICES=$(CUDA_DEVICE) $(BUILD_DIR)/$(EXECUTABLE_CUDA)_opt$*.exe $$input_file $*"; \
			CUDA_VISIBLE_DEVICES=$(CUDA_DEVICE) timeout $(TIMEOUT_SECONDS)s \
				$(BUILD_DIR)/$(EXECUTABLE_CUDA)_opt$*.exe $$input_file $* 2>&1 | \
				tee /dev/tty | grep -E "(Longest|Creation|Execution|Total)" >/dev/null || \
				echo "    Timeout/Error occurred"; \
			echo ""; \
		fi; \
	done

###############################################################################
# OPENMP TESTING
###############################################################################

test_omp_all: $(foreach opt,$(OPT_LEVELS),test_omp_opt$(opt))

test_omp_opt%:
	@echo ""
	@echo "=== Testing OpenMP with -O$* ==="
	@for threads in $(OMP_THREADS); do \
		echo "  With $$threads threads:"; \
		for size_mb in $(MEMORY_SIZES_MB); do \
			input_file=$(TEST_DATA_DIR)/input_$${size_mb}MB.txt; \
			if [ -f $$input_file ]; then \
				echo "    Testing $${size_mb}MB..."; \
				echo "      Command: OMP_NUM_THREADS=$$threads $(BUILD_DIR)/$(EXECUTABLE_OMP)_opt$*.exe $$input_file $$threads $*"; \
				timeout $(TIMEOUT_SECONDS)s \
					$(BUILD_DIR)/$(EXECUTABLE_OMP)_opt$*.exe \
					$$input_file $$threads $* 2>&1 | \
					tee /dev/tty | grep -E "(Longest|Creation|Execution|Total)" >/dev/null || \
					echo "      Timeout/Error occurred"; \
				echo ""; \
			fi; \
		done; \
	done

###############################################################################
# DEPENDENCIES
###############################################################################

install_dependencies:
	@echo "Installing Python dependencies..."
	@pip3 install --user matplotlib pandas numpy scipy
	@echo "Done!"