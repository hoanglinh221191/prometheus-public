ifeq ($(OS),Windows_NT)
SHELL := cmd
.SHELLFLAGS := /C
EXEEXT := .exe
THREAD_FLAGS :=
OS_LIBS := -lpsapi
native_path = $(subst /,\,$1)
define ensure_dir
if not exist "$(call native_path,$1)" mkdir "$(call native_path,$1)"
endef
define remove_dir
if exist "$(call native_path,$1)" rmdir /S /Q "$(call native_path,$1)"
endef
define run_binary
"$(call native_path,$1)"
endef
else
SHELL := /bin/sh
.SHELLFLAGS := -ec
EXEEXT :=
THREAD_FLAGS := -pthread
OS_LIBS :=
native_path = $1
define ensure_dir
mkdir -p "$1"
endef
define remove_dir
rm -rf "$1"
endef
define run_binary
"$1"
endef
endif

PROJECT := prometheus
SMOKE_PROJECT := prometheus_smoke
BUILD_DIR := build
OBJ_DIR := $(BUILD_DIR)/obj
BIN_DIR := $(BUILD_DIR)/bin

ifeq ($(origin CXX), default)
CXX := clang++
endif
CC ?= gcc
CONFIG ?= release
ENABLE_AVX512 ?= 1
ENABLE_NUMA ?= 0

COMMON_WARNINGS := -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Werror=return-type
SIMD_FLAGS := -mavx2 -mfma
AVX512_FLAGS := -mavx512f -mavx512dq -mavx512vl -mfma
DEPFLAGS := -MMD -MP

ifeq ($(CONFIG),debug)
OPT_FLAGS := -O0 -g3
else ifeq ($(CONFIG),release)
OPT_FLAGS := -O3 -DNDEBUG
else
$(error Unsupported CONFIG '$(CONFIG)'; use CONFIG=debug or CONFIG=release)
endif

CPPFLAGS += -Iinclude -Iinclude/lz4-1.10.0/lib -DHPCMD_ENABLE_AVX512_BACKEND=$(ENABLE_AVX512) -DHPCMD_ENABLE_NUMA_TUNING=$(ENABLE_NUMA)
CXXFLAGS += -std=c++23 $(COMMON_WARNINGS) $(OPT_FLAGS) $(SIMD_FLAGS) $(THREAD_FLAGS)
CFLAGS += $(COMMON_WARNINGS) $(OPT_FLAGS)
LDFLAGS += $(THREAD_FLAGS) $(OS_LIBS)

RUNTIME_SRCS := \
	src/analysis/analyze.cpp \
	src/analysis/scientific_observables.cpp \
	src/analysis/dcd_reader.cpp \
	src/analysis/mbar.cpp \
	src/app/cli.cpp \
	src/app/arguments.cpp \
	src/app/memory_guard.cpp \
	src/app/prometheus_logger.cpp \
	src/app/resource_tracker.cpp \
	src/core/cpu_features.cpp \
	src/core/pbc.cpp \
	src/core/sha256.cpp \
	src/core/soa_state.cpp \
	src/exec/placement.cpp \
	src/exec/replica_plan.cpp \
	src/exec/jthread_executor.cpp \
	src/fe/alchemical.cpp \
	src/io/dcd_writer.cpp \
	src/io/atomic_file.cpp \
	src/io/model_io.cpp \
	src/io/pstat.cpp \
	src/io/ptraj.cpp \
	src/io/restart_io.cpp \
	src/interop/openmm_bridge.cpp \
	src/interop/trajectory_export.cpp \
	src/init/forcefield_params.cpp \
	src/init/model_init.cpp \
	src/init/structure_builder.cpp \
	src/md/bond_forces.cpp \
	src/md/bond_forces_avx512.cpp \
	src/md/alchemical_forces.cpp \
	src/md/abf.cpp \
	src/md/cv.cpp \
	src/md/debye_forces.cpp \
	src/md/debye_forces_avx512.cpp \
	src/md/finite_checks.cpp \
	src/md/force_registry.cpp \
	src/md/hps_debye_fused_forces.cpp \
	src/md/hps_debye_fused_forces_avx512.cpp \
	src/md/kernel_dispatch.cpp \
	src/md/langevin_integrator.cpp \
	src/md/minimizer.cpp \
	src/md/native_pair_evaluator.cpp \
	src/md/nonbonded_forces.cpp \
	src/md/pair_enumerator.cpp \
	src/md/preview_runner.cpp \
	src/md/scaffold_forces.cpp \
	src/remd/exchange.cpp \
	src/remd/remd_manifest.cpp \
	src/remd/remd_runner.cpp

RUNTIME_C_SRCS := \
	include/lz4-1.10.0/lib/lz4.c

MAIN_SRC := src/app/main.cpp
SMOKE_SRC := tests/smoke.cpp

RUNTIME_OBJS := $(RUNTIME_SRCS:%.cpp=$(OBJ_DIR)/%.o) $(RUNTIME_C_SRCS:%.c=$(OBJ_DIR)/%.o)
AVX512_SRCS := \
	src/md/bond_forces_avx512.cpp \
	src/md/debye_forces_avx512.cpp \
	src/md/hps_debye_fused_forces_avx512.cpp
AVX512_OBJS := $(AVX512_SRCS:%.cpp=$(OBJ_DIR)/%.o)
MAIN_OBJ := $(OBJ_DIR)/$(MAIN_SRC:.cpp=.o)
SMOKE_OBJ := $(OBJ_DIR)/$(SMOKE_SRC:.cpp=.o)

APP_BIN := $(BIN_DIR)/$(PROJECT)$(EXEEXT)
SMOKE_BIN := $(BIN_DIR)/$(SMOKE_PROJECT)$(EXEEXT)

DEPS := $(RUNTIME_OBJS:.o=.d) $(MAIN_OBJ:.o=.d) $(SMOKE_OBJ:.o=.d)

.PHONY: all app smoke check clean help print-config

all: app smoke

app: $(APP_BIN)

smoke: $(SMOKE_BIN)

check: $(SMOKE_BIN)
	@$(call run_binary,$(SMOKE_BIN))

help:
	@echo Targets:
	@echo   app    - build $(APP_BIN)
	@echo   smoke  - build $(SMOKE_BIN)
	@echo   check  - run smoke tests
	@echo   clean  - remove build artifacts
	@echo   all    - build app + smoke
	@echo Variables:
	@echo   CXX=clang++        compiler override
	@echo   CONFIG=release     or CONFIG=debug
	@echo   ENABLE_AVX512=0    set to 1 to expose AVX-512 compile hooks
	@echo   ENABLE_NUMA=0      set to 1 to expose NUMA compile hooks

print-config:
	@echo PROJECT=$(PROJECT)
	@echo CXX=$(CXX)
	@echo CONFIG=$(CONFIG)
	@echo ENABLE_AVX512=$(ENABLE_AVX512)
	@echo ENABLE_NUMA=$(ENABLE_NUMA)
	@echo APP_BIN=$(APP_BIN)
	@echo SMOKE_BIN=$(SMOKE_BIN)

$(APP_BIN): $(RUNTIME_OBJS) $(MAIN_OBJ)
	@$(call ensure_dir,$(@D))
	$(CXX) $(LDFLAGS) $^ -o $@

$(SMOKE_BIN): $(RUNTIME_OBJS) $(SMOKE_OBJ)
	@$(call ensure_dir,$(@D))
	$(CXX) $(LDFLAGS) $^ -o $@

$(OBJ_DIR)/%.o: %.cpp
	@$(call ensure_dir,$(@D))
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(DEPFLAGS) -c $< -o $@

$(OBJ_DIR)/%.o: %.c
	@$(call ensure_dir,$(@D))
	$(CC) $(CPPFLAGS) $(CFLAGS) $(DEPFLAGS) -c $< -o $@

ifeq ($(ENABLE_AVX512),1)
$(AVX512_OBJS): CXXFLAGS += $(AVX512_FLAGS)
endif

clean:
	@$(call remove_dir,$(BUILD_DIR))

-include $(DEPS)
