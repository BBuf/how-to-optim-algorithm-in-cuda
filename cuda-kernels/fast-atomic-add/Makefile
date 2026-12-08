NVCC ?= nvcc
ARCH ?= native
NVCCFLAGS ?= -O3 -std=c++17

PROGRAMS := bin/atomic_add_half bin/atomic_add_half_pack2 bin/fast_atomic_add_half

.PHONY: all
all: $(PROGRAMS)

bin/%: %.cu | bin
	$(NVCC) $(CPPFLAGS) $(NVCCFLAGS) -arch=$(ARCH) $< -o $@

bin:
	mkdir -p $@
