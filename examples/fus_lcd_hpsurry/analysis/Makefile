# Builds the C++ analysis tools of the FUS LCD example. They read PROMETHEUS trajectories and statistics through the
# engine's own readers, so they link against the engine objects: build the engine first, in the repository root,
#     make app            (Windows: mingw32-make app)
# with the same compiler and BUILD_DIR as here, then run make in this directory.
#
#   zprofile     per-frame z profile and order parameter of a slab (slab system c172)
#   droplet      per-frame chain clusters and radial profile of a droplet (cubic systems)
#   remd_export  production energies and per-pair exchange counts in a time window (Gate 3, exchange checks)
#   dump_frame   last frame of one slot as CSV (illustrations)

ROOT ?= ../../..
BUILD_DIR ?= $(ROOT)/build
OBJ_DIR := $(BUILD_DIR)/obj
ifeq ($(origin CXX), default)
CXX := clang++
endif

ifeq ($(OS),Windows_NT)
EXEEXT := .exe
LIBS := -static -lpsapi
else
EXEEXT :=
LIBS := -pthread
endif

CXXFLAGS ?= -O3
CXXFLAGS += -std=c++23 -mavx2 -mfma -I$(ROOT)/include
ENGINE_OBJS := $(filter-out $(OBJ_DIR)/src/app/main.o,$(wildcard $(OBJ_DIR)/src/*/*.o)) \
               $(OBJ_DIR)/include/lz4-1.10.0/lib/lz4.o
TOOLS := zprofile droplet remd_export dump_frame

.PHONY: all clean
all: $(TOOLS:%=%$(EXEEXT))

%$(EXEEXT): %.cpp
	$(if $(ENGINE_OBJS),,$(error No engine objects in $(OBJ_DIR); build the engine first))
	$(CXX) $(CXXFLAGS) $< $(ENGINE_OBJS) $(LIBS) -o $@

clean:
	-rm -f $(TOOLS:%=%$(EXEEXT))
