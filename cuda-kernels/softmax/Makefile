NVCC ?= nvcc
ARCH ?= native
NVCCFLAGS ?= -O3 -std=c++17

PROGRAMS := bin/oneflow_softmax bin/faster_transformer_softmax

.PHONY: all
all: $(PROGRAMS)

bin/%: %.cu | bin
	$(NVCC) $(CPPFLAGS) $(NVCCFLAGS) -arch=$(ARCH) $< -o $@

bin:
	mkdir -p $@
