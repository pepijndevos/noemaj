CXX       ?= g++
NVCC      ?= /opt/cuda/bin/nvcc
HIPCC     ?= /opt/rocm/bin/hipcc
CXXFLAGS  := -std=c++20 -O3 -Wall -Wextra -mavx512f -mavx512bw -mavx512vnni -ffp-contract=off -fno-fast-math -fno-associative-math -fwrapv -Iinclude
NVCCFLAGS := -std=c++20 -O3 -arch=sm_75 --fmad=false -ftz=false --prec-div=true --prec-sqrt=true -Iinclude -Xcompiler "-ffp-contract=off,-fno-fast-math,-fno-associative-math,-fwrapv"
HIPFLAGS  := -std=c++20 -O3 --offload-arch=gfx1102 -ffp-contract=off -fno-fast-math -fno-associative-math -mno-unsafe-fp-atomics -fwrapv -Iinclude -Isrc
LDFLAGS   := -pthread
CUDA_LDFLAGS := -L/opt/cuda/lib64 -lcudart -Wl,-rpath,/opt/cuda/lib64
HIP_LDFLAGS  := -L/opt/rocm/lib -lamdhip64 -Wl,-rpath,/opt/rocm/lib

.PHONY: all test cuda test-cuda hip test-hip clean

all: build/test_determinism build/detzip

cuda: build/test_cuda_parity build/detzip_cuda

hip: build/test_hip_parity build/detzip_hip

build/detzip_hip: src/detzip.cpp build/det_oracle.o build/det_hip.o include/det_tokenizer.hpp include/det_container.hpp include/det_hip.hpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -DDET_ENABLE_HIP src/detzip.cpp build/det_oracle.o build/det_hip.o $(LDFLAGS) $(HIP_LDFLAGS) -o $@

build/det_oracle.o: src/det_oracle.cpp include/det_model.hpp include/det_math.hpp include/det_gguf.hpp include/det_cdf_rans.hpp include/det_sha256.hpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -c src/det_oracle.cpp -o $@

build/det_cuda.o: src/det_cuda.cu include/det_cuda.hpp include/det_math.hpp include/det_cdf_rans.hpp include/det_gguf.hpp include/det_sha256.hpp
	@mkdir -p build
	$(NVCC) $(NVCCFLAGS) -c src/det_cuda.cu -o $@

build/det_hip.o: src/det_hip.hip src/det_cuda.cu include/det_hip.hpp include/det_math.hpp include/det_cdf_rans.hpp include/det_gguf.hpp include/det_sha256.hpp
	@mkdir -p build
	$(HIPCC) $(HIPFLAGS) -c src/det_hip.hip -o $@

build/test_determinism: tests/test_determinism.cpp build/det_oracle.o
	@mkdir -p build
	$(CXX) $(CXXFLAGS) tests/test_determinism.cpp build/det_oracle.o $(LDFLAGS) -o $@

build/detzip: src/detzip.cpp build/det_oracle.o include/det_tokenizer.hpp include/det_container.hpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) src/detzip.cpp build/det_oracle.o $(LDFLAGS) -o $@

build/test_cuda_parity: tests/test_cuda_parity.cpp build/det_oracle.o build/det_cuda.o
	@mkdir -p build
	$(CXX) $(CXXFLAGS) tests/test_cuda_parity.cpp build/det_oracle.o build/det_cuda.o $(LDFLAGS) $(CUDA_LDFLAGS) -o $@

build/detzip_cuda: src/detzip.cpp build/det_oracle.o build/det_cuda.o include/det_tokenizer.hpp include/det_container.hpp include/det_cuda.hpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -DDET_ENABLE_CUDA src/detzip.cpp build/det_oracle.o build/det_cuda.o $(LDFLAGS) $(CUDA_LDFLAGS) -o $@

build/test_hip_parity: tests/test_hip_parity.cpp build/det_oracle.o build/det_hip.o
	@mkdir -p build
	$(CXX) $(CXXFLAGS) tests/test_hip_parity.cpp build/det_oracle.o build/det_hip.o $(LDFLAGS) $(HIP_LDFLAGS) -o $@

test: build/test_determinism
	./build/test_determinism ../../models/compressor/SmolLM2-135M.Q8_0.gguf

test-cuda: build/test_cuda_parity
	./build/test_cuda_parity ../../models/compressor/SmolLM2-135M.Q8_0.gguf
	./build/test_cuda_parity ../../models/compressor/Qwen3-0.6B-Base.Q8_0.gguf

test-hip: build/test_hip_parity build/detzip_hip

build/detzip_hip: src/detzip.cpp build/det_oracle.o build/det_hip.o include/det_tokenizer.hpp include/det_container.hpp include/det_hip.hpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -DDET_ENABLE_HIP src/detzip.cpp build/det_oracle.o build/det_hip.o $(LDFLAGS) $(HIP_LDFLAGS) -o $@
	./build/test_hip_parity ../../models/compressor/SmolLM2-135M.Q8_0.gguf
	./build/test_hip_parity ../../models/compressor/Qwen3-0.6B-Base.Q8_0.gguf

clean:
	rm -rf build
