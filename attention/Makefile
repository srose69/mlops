# SPDX-License-Identifier: AGPL-3.0-only WITH AdditionRef-Linking-Attribution-Exception
# Copyright (C) 2026 srose69. mlops; see NOTICE, LICENSE and LICENSE-EXCEPTION (additional terms).
# mlops-attention: FBLA compressed-KV FlashAttention prefill and decode (fbla/); targets lib, test, bench, install (described beside each).
# Toolchain, architectures and parallelism: ../build/arch.mk; no dependency besides the CUDA toolkit (the benchmark also links NVML).
# Python / PyTorch bindings: python/ (../setup.sh attention).
MLOPS_ROOT := $(abspath $(dir $(lastword $(MAKEFILE_LIST)))/..)
include $(MLOPS_ROOT)/build/arch.mk

# FBLA's integer matrix products use DP4A (introduced in sm_61).
override ARCHS := $(filter 61 62 70 72 75 80 86 87 89 90,$(ARCHS))
ifeq ($(ARCHS),)
  $(error mlops-attention needs an sm_61 or newer target (DP4A))
endif
ifeq ($(filter $(TEST_ARCH),61 62 70 72 75 80 86 87 89 90),)
  $(error mlops-attention tests need TEST_ARCH=61 or newer (DP4A))
endif

VERSION := $(shell sed -n 's/^#define MLOPS_ATTENTION_VERSION "\(.*\)"/\1/p' include/mlops_attention.h)
FLAGS   = $(if $(CCBIN),-ccbin $(CCBIN)) -O3 -std=c++17 -Xcompiler -ffp-contract=off,-fPIC -Iinclude -Ifbla/src \
          -I../positional/include -I../positional/rope/src
HDRS    = include/mlops_attention.h include/mlops_fbla.h include/mlops_fbla_items.h include/mlops_fbla_items.cuh fbla/src/common.cuh fbla/src/fbla_kernels.cuh \
          fbla/src/fbla_prefill.cuh fbla/src/tensors/mma.cuh fbla/src/tensors/transcode.cuh fbla/src/tensors/fn.cuh \
          fbla/src/tensors/prefill_tc.cuh fbla/src/fbla_qkv.cuh fbla/src/fbla_dim.h ../positional/include/mlops_rope.h ../positional/rope/src/rope.cuh
# DIMS: the head dimensions the library is built for (fbla_dim.h): the implementation compiles once per dimension, fbla_dispatch.cu has the public names
DIMS    ?= 128
OBJS    = $(foreach d,$(DIMS),fbla_d$(d) fbla_inst_3p3_d$(d) fbla_inst_4p2_d$(d)) fbla_dispatch
NVCC_THREADS := $(shell t=$$(( $(JOBS) / $(words $(OBJS)) )); [ $$t -lt 1 ] && t=1; a=$(words $(ARCHS)); [ $$t -gt $$a ] && t=$$a; echo $$t)

all: lib test-bin bench-bin

define LIBRARY_DIM  # $(1) = object dir, $(2) = architecture flags, $(3) = head dimension
$(1)/fbla_d$(3).o: fbla/src/fbla.cu $(HDRS) | $(1)
	$(NVCC) $(FLAGS) $(2) -DMLOPS_FBLA_D=$(3) -c -o $$@ $$<
$(1)/fbla_inst_3p3_d$(3).o: fbla/src/fbla_inst.cu $(HDRS) | $(1)
	$(NVCC) $(FLAGS) $(2) -DMLOPS_FBLA_D=$(3) -DMLOPS_FBLA_CB=3 -DMLOPS_FBLA_FB=3 -c -o $$@ $$<
$(1)/fbla_inst_4p2_d$(3).o: fbla/src/fbla_inst.cu $(HDRS) | $(1)
	$(NVCC) $(FLAGS) $(2) -DMLOPS_FBLA_D=$(3) -DMLOPS_FBLA_CB=4 -DMLOPS_FBLA_FB=2 -c -o $$@ $$<
endef
define LIBRARY  # $(1) = object dir, $(2) = architecture flags
# the dimensions of the dispatcher: a macro that calls X(d, ...) for each of them (nvcc splits -D at commas, so a header)
# (rewritten only when DIMS changed it: the dispatcher is rebuilt with the dimensions of the call)
$(1)/fbla_dims.h: FORCE | $(1)
	printf '#define MLOPS_FBLA_DIMS(X, ...) $(foreach d,$(DIMS),X($(d), __VA_ARGS__))\n' > $$@.new
	cmp -s $$@.new $$@ && rm -f $$@.new || mv $$@.new $$@
$(1)/fbla_dispatch.o: fbla/src/fbla_dispatch.cu $(HDRS) $(1)/fbla_dims.h | $(1)
	$(NVCC) $(FLAGS) -I$(1) $(2) -c -o $$@ $$<
$(1)/libmlops_attention.a: $(foreach o,$(OBJS),$(1)/$(o).o)
	rm -f $$@ && ar rcs $$@ $$^
$(1):
	mkdir -p $$@
endef
OBJDIR ?= out/obj
$(foreach d,$(DIMS),$(eval $(call LIBRARY_DIM,$(OBJDIR),$(GENCODE) --threads $(NVCC_THREADS),$(d))))
$(foreach d,$(DIMS),$(eval $(call LIBRARY_DIM,out/native,-arch=sm_$(TEST_ARCH),$(d))))
$(eval $(call LIBRARY,$(OBJDIR),$(GENCODE) --threads $(NVCC_THREADS)))
$(eval $(call LIBRARY,out/native,-arch=sm_$(TEST_ARCH)))
out/libmlops_attention.a: $(OBJDIR)/libmlops_attention.a
	cp $< $@
# libmlops_attention.a for $(ARCHS) (default: every architecture sm_61..sm_90)
lib: out/libmlops_attention.a

NATIVE_FLAGS = $(FLAGS) -arch=sm_$(TEST_ARCH)
# ---- tests and benchmark (local architecture) ----------------------------------------------------
# A program's object compiles beside the library's (they do not depend on each other); the link waits for both.
out/native/test_fbla.o: fbla/tests/test_fbla.cu $(HDRS) | out/native
	$(NVCC) $(NATIVE_FLAGS) -c -o $@ $<
out/native/test_items.o: fbla/tests/test_items.cu $(HDRS) | out/native
	$(NVCC) $(NATIVE_FLAGS) -DFBLA_ROOT='"$(CURDIR)"' -DFBLA_CUDA_INCLUDE='"$(CUDA_HOME)/include"' -c -o $@ $<
out/native/bench_fbla.o: fbla/bench/bench_fbla.cu fbla/bench/bench_util.h $(HDRS) | out/native
	$(NVCC) $(NATIVE_FLAGS) -c -o $@ $<
out/test_fbla: out/native/test_fbla.o out/native/libmlops_attention.a
	$(NVCC) $(NATIVE_FLAGS) -o $@ $^
out/test_items: out/native/test_items.o out/native/libmlops_attention.a
	$(NVCC) $(NATIVE_FLAGS) -o $@ $^ -lnvrtc -lcuda
out/bench_fbla: out/native/bench_fbla.o out/native/libmlops_attention.a
	$(NVCC) $(NATIVE_FLAGS) -o $@ $^ -lnvidia-ml
# the items test of every other dimension of DIMS (its plans and executor entries are those of that build, -DMLOPS_FBLA_D)
ITEMDIMS := $(filter-out 128,$(DIMS))
define ITEMS_TEST  # $(1) = dimension
out/native/test_items_d$(1).o: fbla/tests/test_items.cu $(HDRS) | out/native
	$(NVCC) $(NATIVE_FLAGS) -DMLOPS_FBLA_D=$(1) -DFBLA_ROOT='"$(CURDIR)"' -DFBLA_CUDA_INCLUDE='"$(CUDA_HOME)/include"' -c -o $$@ $$<
out/test_items_d$(1): out/native/test_items_d$(1).o out/native/libmlops_attention.a
	$(NVCC) $(NATIVE_FLAGS) -o $$@ $$^ -lnvrtc -lcuda
run-test_items_d$(1): out/test_items_d$(1)
	$(RUN) ./out/test_items_d$(1)
endef
$(foreach d,$(ITEMDIMS),$(eval $(call ITEMS_TEST,$(d))))
test-bin: out/test_fbla out/test_items $(foreach d,$(ITEMDIMS),out/test_items_d$(d))
bench-bin: out/bench_fbla
# both formats against a float64 model; GQA 1/2/4, capacity, 384 .. 256K tokens (GPU $(GPU)); the two programs run together, each one's report printed whole
MAKEFLAGS += -Otarget
test: run-test_fbla run-test_items $(foreach d,$(ITEMDIMS),run-test_items_d$(d))
run-test_fbla: out/test_fbla
	$(RUN) ./out/test_fbla
run-test_items: out/test_items
	$(RUN) ./out/test_items
# local run: 3+3 / 4+2 at 16K .. 1M; KV heads 1/8, GQA 2/4, traffic and NVML clocks (bench/run_bench.sh: controlled board run -> benches/<gpu>.md, benches/table.md)
bench: out/bench_fbla
	$(RUN) ./out/bench_fbla

# ---- install (C / C++ projects: pkg-config --cflags --libs mlops-attention) ----------------------
PREFIX ?= /usr/local
# headers, static library and pkg-config file under PREFIX
install: $(OBJDIR)/libmlops_attention.a
	install -d $(DESTDIR)$(PREFIX)/include $(DESTDIR)$(PREFIX)/lib/pkgconfig \
	  $(DESTDIR)$(PREFIX)/include/mlops/attention/include $(DESTDIR)$(PREFIX)/include/mlops/attention/fbla/src/tensors \
	  $(DESTDIR)$(PREFIX)/include/mlops/positional/include $(DESTDIR)$(PREFIX)/include/mlops/positional/rope/src
	install -m 644 include/mlops_attention.h include/mlops_fbla.h include/mlops_fbla_items.h $(DESTDIR)$(PREFIX)/include/
	install -m 644 include/*.h include/mlops_fbla_items.cuh $(DESTDIR)$(PREFIX)/include/mlops/attention/include/
	install -m 644 fbla/src/*.cuh $(DESTDIR)$(PREFIX)/include/mlops/attention/fbla/src/
	install -m 644 fbla/src/tensors/*.cuh $(DESTDIR)$(PREFIX)/include/mlops/attention/fbla/src/tensors/
	install -m 644 ../positional/include/mlops_rope.h $(DESTDIR)$(PREFIX)/include/mlops/positional/include/
	install -m 644 ../positional/rope/src/rope.cuh $(DESTDIR)$(PREFIX)/include/mlops/positional/rope/src/
	{ sed -n '1,2p' include/mlops_fbla_items.cuh; printf '#include "mlops/attention/include/mlops_fbla_items.cuh"\n'; } \
	  > $(DESTDIR)$(PREFIX)/include/mlops_fbla_items.cuh
	chmod 644 $(DESTDIR)$(PREFIX)/include/mlops_fbla_items.cuh
	install -m 644 $(OBJDIR)/libmlops_attention.a $(DESTDIR)$(PREFIX)/lib/
	printf 'prefix=%s\nincludedir=$${prefix}/include\nlibdir=$${prefix}/lib\n\nName: mlops-attention\nDescription: FBLA compressed-KV FlashAttention prefill and decode\nVersion: $(VERSION)\nCflags: -I$${includedir} -I$(CUDA_HOME)/include\nLibs: -L$${libdir} -lmlops_attention -L$(CUDA_HOME)/lib64 -lcudart -lstdc++ -lm\n' '$(PREFIX)' > $(DESTDIR)$(PREFIX)/lib/pkgconfig/mlops-attention.pc

clean:
	rm -rf out

FORCE:
.PHONY: FORCE all lib test-bin bench-bin test run-test_fbla run-test_items $(foreach d,$(ITEMDIMS),run-test_items_d$(d)) bench install clean
