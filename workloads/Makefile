CUDA_PATH ?= /home/antigravity/cuda_root
NVCC := $(CUDA_PATH)/bin/nvcc

all: hpwl_harness pipeline_microbench

hpwl_harness: hpwl_harness.cu
	$(NVCC) -O2 -lineinfo --cudart shared \
		-gencode arch=compute_70,code=sm_70 \
		-gencode arch=compute_70,code=compute_70 \
		-L$(CUDA_PATH)/lib64 -lcudart \
		-o $@ $<

pipeline_microbench: pipeline_microbench.cu
	$(NVCC) -O2 -lineinfo --cudart shared \
		-gencode arch=compute_70,code=sm_70 \
		-gencode arch=compute_70,code=compute_70 \
		-L$(CUDA_PATH)/lib64 -lcudart \
		-o $@ $<

clean:
	rm -f hpwl_harness pipeline_microbench

.PHONY: all clean
