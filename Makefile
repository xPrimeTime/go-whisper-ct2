# go-whisper-ct2 Makefile
# Build orchestration for C++ library and Go bindings

.PHONY: all build build-cpp build-go build-cli build-benchmark clean test test-cpp test-go install-cpp deps-ct2 deps-onednn deps-onnx clean-deps help

# Configuration
BUILD_DIR := csrc/build
BIN_DIR := bin
INSTALL_PREFIX ?= /usr/local
CMAKE_BUILD_TYPE ?= Release
NPROC := $(shell nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)

# Pinned CTranslate2 dependency (CPU-only)
CT2_VERSION ?= 4.7.1
CT2_TAG := v$(CT2_VERSION)
DEPS_DIR := .deps
CT2_SRC_DIR := $(DEPS_DIR)/src/CTranslate2-$(CT2_VERSION)
CT2_BUILD_DIR := $(DEPS_DIR)/build/ctranslate2-$(CT2_VERSION)

# CPU math backend of CTranslate2:
#   onednn    float32 and int8; the fastest on x86-64, and what faster-whisper's
#             x86-64 wheels use
#   openblas  OpenBLAS for float32 (needs the system package) and Ruy for int8
# oneDNN's optimized kernels target x86-64, so other CPUs default to openblas.
ifneq ($(filter x86_64 amd64,$(shell uname -m)),)
CT2_BACKEND ?= onednn
else
CT2_BACKEND ?= openblas
endif

# Pinned oneDNN, linked statically into CTranslate2. Same version and options as
# CTranslate2's own builds.
ONEDNN_VERSION ?= 3.10.2
ONEDNN_PREFIX := $(abspath $(DEPS_DIR)/onednn-$(ONEDNN_VERSION))
ONEDNN_SRC_DIR := $(DEPS_DIR)/src/onednn-$(ONEDNN_VERSION)
ONEDNN_BUILD_DIR := $(DEPS_DIR)/build/onednn-$(ONEDNN_VERSION)
ONEDNN_STAMP := $(ONEDNN_PREFIX)/.installed
ONEDNN_URL := https://github.com/uxlfoundation/oneDNN/archive/refs/tags/v$(ONEDNN_VERSION).tar.gz

ifeq ($(CT2_BACKEND),onednn)
CT2_BACKEND_ID := onednn-$(ONEDNN_VERSION)
CT2_BACKEND_DEPS := $(ONEDNN_STAMP)
CT2_BACKEND_FLAGS := -DWITH_DNNL=ON -DWITH_OPENBLAS=OFF -DWITH_RUY=OFF -DCMAKE_PREFIX_PATH=$(ONEDNN_PREFIX)
else ifeq ($(CT2_BACKEND),openblas)
CT2_BACKEND_ID := openblas-ruy
CT2_BACKEND_DEPS :=
CT2_BACKEND_FLAGS := -DWITH_DNNL=OFF -DWITH_OPENBLAS=ON -DWITH_RUY=ON
else
$(error CT2_BACKEND must be onednn or openblas, not '$(CT2_BACKEND)')
endif
CT2_PREFIX := $(abspath $(DEPS_DIR)/ctranslate2-$(CT2_VERSION))
CT2_CURRENT_LINK := $(abspath $(DEPS_DIR)/ctranslate2-current)
CT2_CMAKE_DIR := $(CT2_PREFIX)/lib/cmake/ctranslate2
CT2_LIB_DIR := $(CT2_CURRENT_LINK)/lib
# The backend is part of the stamp name so changing it triggers a rebuild.
CT2_STAMP := $(CT2_PREFIX)/.installed-$(CT2_BACKEND_ID)

# Pinned onnxruntime dependency (for Silero VAD). Prebuilt CPU release.
WITH_SILERO_VAD ?= ON
ORT_VERSION ?= 1.20.1
ifeq ($(shell uname -s),Darwin)
ORT_PLATFORM ?= $(if $(filter arm64,$(shell uname -m)),osx-arm64,osx-x86_64)
else
ORT_PLATFORM ?= $(if $(filter aarch64 arm64,$(shell uname -m)),linux-aarch64,linux-x64)
endif
ORT_DIST := onnxruntime-$(ORT_PLATFORM)-$(ORT_VERSION)
ORT_PREFIX := $(abspath $(DEPS_DIR)/$(ORT_DIST))
ORT_CURRENT_LINK := $(abspath $(DEPS_DIR)/onnxruntime-current)
ORT_LIB_DIR := $(ORT_CURRENT_LINK)/lib
ORT_STAMP := $(ORT_PREFIX)/.installed
ORT_URL := https://github.com/microsoft/onnxruntime/releases/download/v$(ORT_VERSION)/$(ORT_DIST).tgz

CGO_CFLAGS_BASE := -I$(PWD)/csrc/include
CGO_LDFLAGS_BASE := -L$(PWD)/$(BUILD_DIR) -lwhisper_ct2 -Wl,-rpath,$(PWD)/$(BUILD_DIR) -Wl,-rpath,$(CT2_LIB_DIR)
TEST_LD_LIBRARY_PATH := $(PWD)/$(BUILD_DIR):$(CT2_LIB_DIR):$(ORT_LIB_DIR):$(LD_LIBRARY_PATH)

# Default target
all: build

# Create build directories
$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BIN_DIR):
	mkdir -p $(BIN_DIR)

# Fetch/build/install pinned CTranslate2 locally (no Python dependency)
deps-ct2: $(CT2_STAMP) $(CT2_CURRENT_LINK)

$(CT2_CURRENT_LINK): $(CT2_STAMP)
	ln -sfn ctranslate2-$(CT2_VERSION) $(DEPS_DIR)/ctranslate2-current

$(CT2_SRC_DIR):
	@echo "==> Cloning CTranslate2 $(CT2_TAG)..."
	mkdir -p $(dir $(CT2_SRC_DIR))
	git clone --depth 1 --branch $(CT2_TAG) --recursive https://github.com/OpenNMT/CTranslate2.git $(CT2_SRC_DIR)

# Fetch and build pinned oneDNN locally
deps-onednn: $(ONEDNN_STAMP)

$(ONEDNN_STAMP):
	@echo "==> Building pinned oneDNN $(ONEDNN_VERSION)..."
	rm -rf $(ONEDNN_SRC_DIR) $(ONEDNN_BUILD_DIR)
	mkdir -p $(ONEDNN_SRC_DIR)
	curl -sSfL -o $(ONEDNN_SRC_DIR).tar.gz $(ONEDNN_URL)
	tar xzf $(ONEDNN_SRC_DIR).tar.gz -C $(ONEDNN_SRC_DIR) --strip-components=1
	rm -f $(ONEDNN_SRC_DIR).tar.gz
	cmake -S $(ONEDNN_SRC_DIR) -B $(ONEDNN_BUILD_DIR) \
		-DCMAKE_BUILD_TYPE=Release \
		-DCMAKE_INSTALL_PREFIX=$(ONEDNN_PREFIX) \
		-DCMAKE_INSTALL_LIBDIR=lib \
		-DCMAKE_POSITION_INDEPENDENT_CODE=ON \
		-DONEDNN_LIBRARY_TYPE=STATIC \
		-DONEDNN_BUILD_EXAMPLES=OFF \
		-DONEDNN_BUILD_TESTS=OFF \
		-DONEDNN_BUILD_GRAPH=OFF \
		-DONEDNN_ENABLE_WORKLOAD=INFERENCE \
		-DONEDNN_ENABLE_PRIMITIVE="CONVOLUTION;REORDER"
	$(MAKE) -C $(ONEDNN_BUILD_DIR) -j$(NPROC)
	$(MAKE) -C $(ONEDNN_BUILD_DIR) install
	touch $(ONEDNN_STAMP)
	@echo "==> Pinned oneDNN installed at $(ONEDNN_PREFIX)"

$(CT2_STAMP): $(CT2_BACKEND_DEPS) | $(CT2_SRC_DIR)
	@echo "==> Building pinned CTranslate2 $(CT2_VERSION) ($(CT2_BACKEND))..."
	rm -rf $(CT2_BUILD_DIR)
	mkdir -p $(CT2_BUILD_DIR) $(CT2_PREFIX)
	cd $(CT2_BUILD_DIR) && cmake $(abspath $(CT2_SRC_DIR)) \
		-DCMAKE_BUILD_TYPE=Release \
		-DCMAKE_INSTALL_PREFIX=$(CT2_PREFIX) \
		-DCMAKE_INSTALL_LIBDIR=lib \
		-DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
		-DBUILD_SHARED_LIBS=ON \
		-DBUILD_CLI=OFF \
		-DWITH_MKL=OFF \
		$(CT2_BACKEND_FLAGS) \
		-DOPENMP_RUNTIME=COMP \
		-DWITH_CUDA=OFF
	$(MAKE) -C $(CT2_BUILD_DIR) -j$(NPROC)
	$(MAKE) -C $(CT2_BUILD_DIR) install
	rm -f $(CT2_PREFIX)/.installed*
	touch $(CT2_STAMP)
	@echo "==> Pinned CTranslate2 installed at $(CT2_PREFIX)"

# Fetch the prebuilt onnxruntime release locally (for Silero VAD)
deps-onnx: $(if $(filter ON,$(WITH_SILERO_VAD)),$(ORT_STAMP) $(ORT_CURRENT_LINK))

$(ORT_CURRENT_LINK): $(ORT_STAMP)
	ln -sfn $(ORT_DIST) $(DEPS_DIR)/onnxruntime-current

$(ORT_STAMP):
	@echo "==> Fetching onnxruntime $(ORT_VERSION) ($(ORT_PLATFORM))..."
	mkdir -p $(DEPS_DIR)
	curl -sSfL -o $(DEPS_DIR)/$(ORT_DIST).tgz $(ORT_URL)
	tar xzf $(DEPS_DIR)/$(ORT_DIST).tgz -C $(DEPS_DIR)
	rm -f $(DEPS_DIR)/$(ORT_DIST).tgz
	touch $(ORT_STAMP)
	@echo "==> onnxruntime installed at $(ORT_PREFIX)"

# Build C++ library
build-cpp: deps-ct2 deps-onnx $(BUILD_DIR)
	@echo "==> Building C++ library..."
	cd $(BUILD_DIR) && cmake .. \
		-DCMAKE_BUILD_TYPE=$(CMAKE_BUILD_TYPE) \
		-DCMAKE_INSTALL_PREFIX=$(INSTALL_PREFIX) \
		-DWHISPER_CT2_CTRANSLATE2_VERSION=$(CT2_VERSION) \
		-Dctranslate2_DIR=$(CT2_CMAKE_DIR) \
		-DWITH_SILERO_VAD=$(WITH_SILERO_VAD) \
		-DONNXRUNTIME_ROOT=$(ORT_CURRENT_LINK) \
		-DBUILD_SHARED_LIBS=ON
	$(MAKE) -C $(BUILD_DIR) -j$(NPROC)
	@echo "==> C++ library built successfully"

# Build Go package (requires C++ library)
build-go: build-cpp
	@echo "==> Building Go package..."
	CGO_CFLAGS="$(CGO_CFLAGS_BASE)" \
	CGO_LDFLAGS="$(CGO_LDFLAGS_BASE)" \
	go build ./pkg/whisper/...
	@echo "==> Go package built successfully"

# Build CLI application
build-cli: build-go $(BIN_DIR)
	@echo "==> Building CLI..."
	CGO_CFLAGS="$(CGO_CFLAGS_BASE)" \
	CGO_LDFLAGS="$(CGO_LDFLAGS_BASE)" \
	go build -o $(BIN_DIR)/whisper-ct2 ./cmd/whisper-ct2
	@echo "==> CLI built: $(BIN_DIR)/whisper-ct2"

# Build benchmark tool
build-benchmark: build-go $(BIN_DIR)
	@echo "==> Building benchmark tool..."
	CGO_CFLAGS="$(CGO_CFLAGS_BASE)" \
	CGO_LDFLAGS="$(CGO_LDFLAGS_BASE)" \
	go build -o $(BIN_DIR)/whisper-benchmark ./cmd/benchmark
	@echo "==> Benchmark tool built: $(BIN_DIR)/whisper-benchmark"

# Build everything
build: build-cli build-benchmark

# Run C++ tests
test-cpp: build-cpp
	@echo "==> Running C++ tests..."
	cd $(BUILD_DIR) && ctest --output-on-failure

# Run Go tests
test-go: build-cpp
	@echo "==> Running Go tests..."
	CGO_CFLAGS="$(CGO_CFLAGS_BASE)" \
	CGO_LDFLAGS="$(CGO_LDFLAGS_BASE)" \
	LD_LIBRARY_PATH=$(TEST_LD_LIBRARY_PATH) \
	go test -v ./pkg/whisper/...

# Run all tests
test: test-go

# Install C++ library system-wide (requires sudo)
install-cpp: build-cpp
	@echo "==> Installing C++ library to $(INSTALL_PREFIX)..."
	$(MAKE) -C $(BUILD_DIR) install
	ldconfig 2>/dev/null || true
	@echo "==> Installation complete"

# Install CLI to GOPATH/bin
install: build-cli
	@echo "==> Installing CLI..."
	cp $(BIN_DIR)/whisper-ct2 $(GOPATH)/bin/ 2>/dev/null || \
	cp $(BIN_DIR)/whisper-ct2 ~/go/bin/ 2>/dev/null || \
	cp $(BIN_DIR)/whisper-ct2 /usr/local/bin/
	@echo "==> CLI installed"

# Clean build artifacts
clean:
	@echo "==> Cleaning..."
	rm -rf $(BUILD_DIR)
	rm -rf $(BIN_DIR)
	go clean ./...
	@echo "==> Clean complete"

# Clean pinned dependencies
clean-deps:
	@echo "==> Cleaning local dependencies..."
	rm -rf $(DEPS_DIR)
	@echo "==> Dependency clean complete"

# Deep clean including Go cache and local dependencies
distclean: clean clean-deps
	go clean -cache ./...

# Format code
fmt:
	go fmt ./...

# Lint code
lint:
	golangci-lint run ./...

# Generate documentation
docs:
	godoc -http=:6060 &
	@echo "Documentation available at http://localhost:6060/pkg/github.com/xPrimeTime/go-whisper-ct2/"

# Help
help:
	@echo "go-whisper-ct2 build targets:"
	@echo ""
	@echo "  make              - Build everything (default)"
	@echo "  make build        - Build C++ library, Go package, CLI, and benchmark tool"
	@echo "  make build-cpp    - Build C++ library only"
	@echo "  make build-go     - Build Go package only"
	@echo "  make build-cli    - Build CLI application"
	@echo "  make build-benchmark - Build benchmark tool"
	@echo ""
	@echo "  make test         - Run all tests"
	@echo "  make test-cpp     - Run C++ tests"
	@echo "  make test-go      - Run Go tests"
	@echo ""
	@echo "  make install-cpp  - Install C++ library system-wide (requires sudo)"
	@echo "  make install      - Install CLI to GOPATH/bin"
	@echo "  make deps-ct2     - Build pinned CTranslate2 $(CT2_VERSION) locally"
	@echo "  make deps-onednn  - Build pinned oneDNN $(ONEDNN_VERSION) locally"
	@echo "  make deps-onnx    - Fetch onnxruntime $(ORT_VERSION) for Silero VAD"
	@echo ""
	@echo "  make clean        - Remove build artifacts"
	@echo "  make clean-deps   - Remove local dependency builds"
	@echo "  make distclean    - Deep clean including Go cache"
	@echo ""
	@echo "  make fmt          - Format Go code"
	@echo "  make lint         - Lint Go code"
	@echo "  make docs         - Start local documentation server"
	@echo ""
	@echo "Configuration variables:"
	@echo "  CMAKE_BUILD_TYPE  - CMake build type (default: Release)"
	@echo "  INSTALL_PREFIX    - Installation prefix (default: /usr/local)"
	@echo "  CT2_VERSION       - Pinned CTranslate2 version (default: 4.7.1)"
	@echo "  CT2_BACKEND       - CPU backend: onednn (x86-64 default) or openblas"
	@echo "  ONEDNN_VERSION    - Pinned oneDNN version (default: 3.10.2)"
	@echo "  WITH_SILERO_VAD   - Build Silero ONNX VAD support (default: ON)"
	@echo "  ORT_VERSION       - Pinned onnxruntime version (default: 1.20.1)"
	@echo ""
	@echo "Example:"
	@echo "  make CMAKE_BUILD_TYPE=Debug build"
