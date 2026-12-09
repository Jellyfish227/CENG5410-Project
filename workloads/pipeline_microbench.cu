#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#define CUDA_CHECK(expr)                                                  \
  do {                                                                    \
    cudaError_t err__ = (expr);                                           \
    if (err__ != cudaSuccess) {                                           \
      fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,    \
              cudaGetErrorString(err__));                                 \
      std::exit(2);                                                       \
    }                                                                     \
  } while (0)

// Case 1: Serialized RAW dependency chain (SFU + FP + INT) vs 4-way independent ILP burst
__global__ void k_dep_chain_ilp(const float* __restrict__ in,
                                float* __restrict__ out, int serial_iters,
                                int ilp_iters) {
  int tid = threadIdx.x;

  // Phase 1: Serialized dependent chain (each step waits on prior SFU / FP / ALU outputs)
  float acc = in[tid];
  int tag = tid + 1;
#pragma unroll 1
  for (int i = 0; i < serial_iters; ++i) {
    float r = rsqrtf(acc * acc + 2.0f);
    float s = __sinf(r + 0.25f);
    acc = fmaf(acc, 0.5f, fabsf(s) + 1.0f);
    tag = (tag * 33 + i) ^ (static_cast<int>(acc) & 7);
    acc = acc + static_cast<float>(tag & 3) * 0.125f;
  }

  // Phase 2: 4-way independent ILP accumulators (overlapped SFU & FP issue)
  float a0 = in[tid + 32];
  float a1 = in[tid + 64];
  float a2 = in[tid + 96];
  float a3 = in[tid + 128];
#pragma unroll 1
  for (int j = 0; j < ilp_iters; ++j) {
    float r0 = rsqrtf(a0 * a0 + 2.0f);
    float r1 = rsqrtf(a1 * a1 + 2.0f);
    float r2 = rsqrtf(a2 * a2 + 2.0f);
    float r3 = rsqrtf(a3 * a3 + 2.0f);
    a0 = fmaf(a0, 0.5f, r0 + 1.0f);
    a1 = fmaf(a1, 0.5f, r1 + 1.0f);
    a2 = fmaf(a2, 0.5f, r2 + 1.0f);
    a3 = fmaf(a3, 0.5f, r3 + 1.0f);
  }

  out[tid] = acc + a0 + a1 + a2 + a3;
}

// Case 2: Coalesced global loads (Pass 1 cold DRAM_MISS vs Pass 2 warm L1_HIT)
__global__ void k_mem_coalesced(const float* __restrict__ in,
                                float* __restrict__ out, int pass2_base,
                                int num_chunks) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  int nthreads = blockDim.x;
  float sum_cold = 0.0f;

  // Pass 1: Cold unit-stride coalesced global loads -> L1 misses / DRAM fetch
#pragma unroll 1
  for (int k = 0; k < num_chunks; ++k) {
    float v = in[tid + k * nthreads];
    sum_cold = fmaf(sum_cold, 0.9f, v);
  }

  // Pass 2: Same addresses loaded using runtime base + dependent offset -> warm L1 hits
  float sum_warm = 0.0f;
  int dyn_zero = (sum_cold > -1.0e30f) ? 0 : 1;
#pragma unroll 1
  for (int k = 0; k < num_chunks; ++k) {
    float v = in[pass2_base + dyn_zero + tid + k * nthreads];
    sum_warm = fmaf(sum_warm, 0.9f, v);
  }

  out[tid] = sum_cold + sum_warm;
}

// Case 3: Uncoalesced 32B-strided gather (COAL_STALL / 32 sectors/load / cold DRAM_MISS)
__global__ void k_mem_strided_gather(const float* __restrict__ in,
                                     float* __restrict__ out, int stride,
                                     int step, int iters) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  float sum = 0.0f;
#pragma unroll 1
  for (int k = 0; k < iters; ++k) {
    int idx = tid * stride + k * step;
    float v = in[idx];
    sum = fmaf(sum, 0.95f, v);
  }
  out[tid] = sum;
}

// Case 4: Shared memory 32-way bank conflicts vs conflict-free + asymmetric __syncthreads() barrier
__global__ void k_smem_bank_barrier(const float* __restrict__ in,
                                    float* __restrict__ out, int bank_stride,
                                    int unit_stride, int barrier_work_iters,
                                    int smem_iters) {
  __shared__ float smem[1024];
  int tid = threadIdx.x;
  int lane = tid & 31;
  int warp_id = tid >> 5;

  // Initialize 1024 floats in shared memory cleanly (no bank conflict on unit stride)
#pragma unroll 1
  for (int k = 0; k < 8; ++k) {
    smem[tid + k * 128] = in[tid + k * 128];
  }
  __syncthreads();

  // Asymmetric work: ONLY Warp 3 executes a long SFU/FP loop before the barrier,
  // forcing Warps 0..2 to wait in DEP_BARRIER (STL_BAR) at __syncthreads().
  float pre = in[tid];
  if (warp_id == 3) {
#pragma unroll 1
    for (int i = 0; i < barrier_work_iters; ++i) {
      float r = rsqrtf(pre * pre + 2.0f);
      pre = fmaf(pre, 0.5f, r + 1.0f);
    }
    smem[tid] = pre;
  }
  __syncthreads();

  // Phase 2: 32-way shared memory bank conflict (stride=32 keeps all 32 lanes in bank (k & 31))
  float conf_acc = 0.0f;
#pragma unroll 1
  for (int k = 0; k < smem_iters; ++k) {
    int dep_zero = (conf_acc > -1.0e30f) ? 0 : 1;
    float s = smem[((lane * bank_stride) + k + dep_zero) & 1023];
    conf_acc = fmaf(conf_acc, 0.875f, s);
  }

  // Phase 3: Conflict-free shared memory loads (unit stride=1 across lanes)
  float clean_acc = 0.0f;
#pragma unroll 1
  for (int k = 0; k < smem_iters; ++k) {
    int dep_zero = (clean_acc > -1.0e30f) ? 0 : 1;
    float s = smem[((lane * unit_stride) + k * 32 + dep_zero) & 1023];
    clean_acc = fmaf(clean_acc, 0.875f, s);
  }

  out[tid] = pre + conf_acc + clean_acc;
}

namespace {

void write_manifest(const std::string& path, const std::string& case_name,
                    const std::string& desc, int grid_dim, int block_dim,
                    float max_abs_err, int mismatches, int extra_count) {
  if (path.empty()) return;
  std::ofstream ofs(path);
  if (!ofs) {
    fprintf(stderr, "Failed to write manifest: %s\n", path.c_str());
    std::exit(2);
  }
  ofs << "{\n"
      << "  \"workload\": \"tc_" << case_name << "\",\n"
      << "  \"order\": \"microbench\",\n"
      << "  \"case_type\": \"" << case_name << "\",\n"
      << "  \"axes\": \"n/a\",\n"
      << "  \"preprocess_us\": 0.0,\n"
      << "  \"description\": \"" << desc << "\",\n"
      << "  \"num_nets\": 0,\n"
      << "  \"num_pins\": " << extra_count << ",\n"
      << "  \"grid_dim\": " << grid_dim << ",\n"
      << "  \"block_dim\": " << block_dim << ",\n"
      << "  \"max_abs_err\": " << max_abs_err << ",\n"
      << "  \"mismatches\": " << mismatches << ",\n"
      << "  \"nets\": []\n"
      << "}\n";
}

}  // namespace

int main(int argc, char** argv) {
  std::string case_name;
  std::string manifest_out;

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--case" && i + 1 < argc) {
      case_name = argv[++i];
    } else if (arg == "--manifest-out" && i + 1 < argc) {
      manifest_out = argv[++i];
    } else if (arg == "--help" || arg == "-h") {
      printf(
          "Usage: %s --case <dep_chain_ilp|mem_coalesced|mem_strided_gather|smem_bank_barrier> "
          "[--manifest-out <path.json>]\n",
          argv[0]);
      return 0;
    } else {
      fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
      return 1;
    }
  }

  if (case_name.empty()) {
    fprintf(stderr, "Error: --case is required\n");
    return 1;
  }

  float max_abs_err = 0.0f;
  int mismatches = 0;
  int grid_dim = 1;
  int block_dim = 32;
  std::string desc;
  int extra_count = 0;

  if (case_name == "dep_chain_ilp") {
    grid_dim = 1;
    block_dim = 32;
    desc = "Serialized SFU/FP/ALU dependency chain vs 4-way independent ILP burst (1 warp)";
    const int n_in = 160;
    const int serial_iters = 6;
    const int ilp_iters = 4;
    extra_count = serial_iters + ilp_iters;
    std::vector<float> h_in(n_in);
    for (int i = 0; i < n_in; ++i) h_in[i] = 1.0f + 0.05f * (i % 19);

    float* d_in = nullptr;
    float* d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, n_in * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, block_dim * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), n_in * sizeof(float), cudaMemcpyHostToDevice));

    k_dep_chain_ilp<<<grid_dim, block_dim>>>(d_in, d_out, serial_iters, ilp_iters);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> h_out(block_dim, 0.0f);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, block_dim * sizeof(float), cudaMemcpyDeviceToHost));

    for (int tid = 0; tid < block_dim; ++tid) {
      float acc = h_in[tid];
      int tag = tid + 1;
      for (int i = 0; i < serial_iters; ++i) {
        float r = 1.0f / std::sqrt(acc * acc + 2.0f);
        float s = std::sin(r + 0.25f);
        acc = acc * 0.5f + (std::fabs(s) + 1.0f);
        tag = (tag * 33 + i) ^ (static_cast<int>(acc) & 7);
        acc = acc + static_cast<float>(tag & 3) * 0.125f;
      }
      float a0 = h_in[tid + 32];
      float a1 = h_in[tid + 64];
      float a2 = h_in[tid + 96];
      float a3 = h_in[tid + 128];
      for (int j = 0; j < ilp_iters; ++j) {
        float r0 = 1.0f / std::sqrt(a0 * a0 + 2.0f);
        float r1 = 1.0f / std::sqrt(a1 * a1 + 2.0f);
        float r2 = 1.0f / std::sqrt(a2 * a2 + 2.0f);
        float r3 = 1.0f / std::sqrt(a3 * a3 + 2.0f);
        a0 = a0 * 0.5f + (r0 + 1.0f);
        a1 = a1 * 0.5f + (r1 + 1.0f);
        a2 = a2 * 0.5f + (r2 + 1.0f);
        a3 = a3 * 0.5f + (r3 + 1.0f);
      }
      float ref = acc + a0 + a1 + a2 + a3;
      float err = std::fabs(h_out[tid] - ref);
      if (err > max_abs_err) max_abs_err = err;
      if (err > 1e-4f) ++mismatches;
    }
    cudaFree(d_in);
    cudaFree(d_out);
  } else if (case_name == "mem_coalesced") {
    grid_dim = 1;
    block_dim = 64;
    desc = "Unit-stride coalesced global loads: Pass 1 cold DRAM_MISS vs Pass 2 warm L1_HIT (2 warps)";
    const int n_in = 1024;
    const int num_chunks = 6;
    extra_count = block_dim * num_chunks * 2;
    std::vector<float> h_in(n_in);
    for (int i = 0; i < n_in; ++i) h_in[i] = 1.0f + 0.01f * (i % 97);

    float* d_in = nullptr;
    float* d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, n_in * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, block_dim * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), n_in * sizeof(float), cudaMemcpyHostToDevice));

    k_mem_coalesced<<<grid_dim, block_dim>>>(d_in, d_out, 0, num_chunks);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> h_out(block_dim, 0.0f);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, block_dim * sizeof(float), cudaMemcpyDeviceToHost));

    for (int tid = 0; tid < block_dim; ++tid) {
      float s1 = 0.0f;
      for (int k = 0; k < num_chunks; ++k) s1 = s1 * 0.9f + h_in[tid + k * block_dim];
      float s2 = 0.0f;
      for (int k = 0; k < num_chunks; ++k) s2 = s2 * 0.9f + h_in[tid + k * block_dim];
      float ref = s1 + s2;
      float err = std::fabs(h_out[tid] - ref);
      if (err > max_abs_err) max_abs_err = err;
      if (err > 1e-4f) ++mismatches;
    }
    cudaFree(d_in);
    cudaFree(d_out);
  } else if (case_name == "mem_strided_gather") {
    grid_dim = 1;
    block_dim = 64;
    desc = "Uncoalesced 32B-strided global gather causing 32 sectors/load, COAL_STALL bursts, and cold DRAM_MISS (2 warps)";
    const int stride = 8;
    const int step = 512;
    const int iters = 6;
    const int n_in = 4096;
    extra_count = block_dim * iters;
    std::vector<float> h_in(n_in);
    for (int i = 0; i < n_in; ++i) h_in[i] = 0.5f + 0.02f * (i % 61);

    float* d_in = nullptr;
    float* d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, n_in * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, block_dim * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), n_in * sizeof(float), cudaMemcpyHostToDevice));

    k_mem_strided_gather<<<grid_dim, block_dim>>>(d_in, d_out, stride, step, iters);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> h_out(block_dim, 0.0f);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, block_dim * sizeof(float), cudaMemcpyDeviceToHost));

    for (int tid = 0; tid < block_dim; ++tid) {
      float s = 0.0f;
      for (int k = 0; k < iters; ++k) s = s * 0.95f + h_in[tid * stride + k * step];
      float err = std::fabs(h_out[tid] - s);
      if (err > max_abs_err) max_abs_err = err;
      if (err > 1e-4f) ++mismatches;
    }
    cudaFree(d_in);
    cudaFree(d_out);
  } else if (case_name == "smem_bank_barrier") {
    grid_dim = 1;
    block_dim = 128;
    desc = "Asymmetric __syncthreads() barrier wait (Warps 0..2 wait on Warp 3) + 32-way shared bank conflicts";
    const int n_in = 1024;
    const int bank_stride = 32;
    const int unit_stride = 1;
    const int barrier_work_iters = 12;
    const int smem_iters = 8;
    extra_count = n_in;
    std::vector<float> h_in(n_in);
    for (int i = 0; i < n_in; ++i) h_in[i] = 1.0f + 0.01f * (i % 53);

    float* d_in = nullptr;
    float* d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, n_in * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, block_dim * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), n_in * sizeof(float), cudaMemcpyHostToDevice));

    k_smem_bank_barrier<<<grid_dim, block_dim>>>(
        d_in, d_out, bank_stride, unit_stride, barrier_work_iters, smem_iters);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> h_out(block_dim, 0.0f);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, block_dim * sizeof(float), cudaMemcpyDeviceToHost));

    std::vector<float> smem_ref = h_in;
    std::vector<float> pre_ref(block_dim, 0.0f);
    for (int tid = 0; tid < block_dim; ++tid) {
      float pre = h_in[tid];
      if ((tid >> 5) == 3) {
        for (int i = 0; i < barrier_work_iters; ++i) {
          float r = 1.0f / std::sqrt(pre * pre + 2.0f);
          pre = pre * 0.5f + (r + 1.0f);
        }
        smem_ref[tid] = pre;
      }
      pre_ref[tid] = pre;
    }
    for (int tid = 0; tid < block_dim; ++tid) {
      int lane = tid & 31;
      float conf_acc = 0.0f;
      for (int k = 0; k < smem_iters; ++k) {
        conf_acc = conf_acc * 0.875f + smem_ref[((lane * bank_stride) + k) & 1023];
      }
      float clean_acc = 0.0f;
      for (int k = 0; k < smem_iters; ++k) {
        clean_acc = clean_acc * 0.875f + smem_ref[((lane * unit_stride) + k * 32) & 1023];
      }
      float ref = pre_ref[tid] + conf_acc + clean_acc;
      float err = std::fabs(h_out[tid] - ref);
      if (err > max_abs_err) max_abs_err = err;
      if (err > 1e-4f) ++mismatches;
    }
    cudaFree(d_in);
    cudaFree(d_out);
  } else {
    fprintf(stderr, "Error: unknown --case '%s'\n", case_name.c_str());
    return 1;
  }

  write_manifest(manifest_out, case_name, desc, grid_dim, block_dim, max_abs_err,
                 mismatches, extra_count);

  printf(
      "MICROBENCH_RESULT case=%s grid=%d block=%d max_abs_err=%.6g "
      "mismatches=%d status=%s\n",
      case_name.c_str(), grid_dim, block_dim, max_abs_err, mismatches,
      (mismatches == 0 ? "PASS" : "FAIL"));
  return mismatches == 0 ? 0 : 3;
}
