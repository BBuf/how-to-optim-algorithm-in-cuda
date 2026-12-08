NVCC ?= nvcc
ARCH ?= native
NVCCFLAGS ?= -O3 -std=c++17

PROGRAMS := bin/oneflow_softmax bin/faster_transformer_softmax

.PHONY: all
all: $(PROGRAMS)

# make tracks file timestamps, so record the command used for these binaries too.
export CUDA_EXAMPLE_COMMAND := $(NVCC) $(CPPFLAGS) $(NVCCFLAGS) -arch=$(ARCH)
previous_command := $(shell cat bin/.nvcc-command 2>/dev/null)
ifneq ($(CUDA_EXAMPLE_COMMAND),$(previous_command))
.PHONY: update-command
bin/.nvcc-command: update-command
endif

bin/.nvcc-command: | bin
	@set -e; tmp=$$(mktemp bin/.nvcc-command.XXXXXX); \
	  printf '%s\n' "$$CUDA_EXAMPLE_COMMAND" > "$$tmp"; mv "$$tmp" $@

bin/%: %.cu bin/.nvcc-command Makefile | bin
	$(NVCC) $(CPPFLAGS) $(NVCCFLAGS) -arch=$(ARCH) $< -o $@

bin:
	mkdir -p $@
