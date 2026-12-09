#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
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

// Exact net-by-net computeHPWL kernel matching DREAMPlace
// (dreamplace/ops/hpwl/src/hpwl_cuda_kernel.cu)
template <typename T>
__global__ void computeHPWL(const T* x, const int* flat_netpin,
                            const int* netpin_start,
                            const unsigned char* net_mask, int num_nets,
                            T* partial_hpwl) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < num_nets) {
    if (net_mask[i]) {
      T max_x = -FLT_MAX;
      T min_x = FLT_MAX;
      for (int j = netpin_start[i]; j < netpin_start[i + 1]; ++j) {
        T xx = x[flat_netpin[j]];
        if (xx < min_x) min_x = xx;
        if (xx > max_x) max_x = xx;
      }
      partial_hpwl[i] = max_x - min_x;
    } else {
      partial_hpwl[i] = T(0);
    }
  }
}

namespace {

struct NetlistData {
  std::string name;
  int num_nets = 0;
  int num_nodes = 0;
  int num_pins = 0;
  std::vector<int> degrees;
  std::vector<int> netpin_start;
  std::vector<int> flat_netpin;
  std::vector<unsigned char> net_mask;
  std::vector<float> x;
  std::vector<float> y;
};

void skip_ws(const std::string& s, size_t& pos) {
  while (pos < s.size() && std::isspace(static_cast<unsigned char>(s[pos]))) {
    ++pos;
  }
}

std::string parse_json_string(const std::string& s, size_t& pos) {
  skip_ws(s, pos);
  if (pos >= s.size() || s[pos] != '"') {
    throw std::runtime_error("Expected JSON string");
  }
  ++pos;
  std::string out;
  while (pos < s.size() && s[pos] != '"') {
    if (s[pos] == '\\' && pos + 1 < s.size()) {
      ++pos;
    }
    out.push_back(s[pos++]);
  }
  if (pos >= s.size() || s[pos] != '"') {
    throw std::runtime_error("Unterminated JSON string");
  }
  ++pos;
  return out;
}

double parse_json_number(const std::string& s, size_t& pos) {
  skip_ws(s, pos);
  size_t start = pos;
  while (pos < s.size()) {
    char c = s[pos];
    if (std::isdigit(static_cast<unsigned char>(c)) || c == '-' || c == '+' ||
        c == '.' || c == 'e' || c == 'E') {
      ++pos;
    } else {
      break;
    }
  }
  if (pos == start) {
    throw std::runtime_error("Expected JSON number");
  }
  return std::stod(s.substr(start, pos - start));
}

template <typename T>
std::vector<T> parse_json_array(const std::string& s, size_t& pos) {
  skip_ws(s, pos);
  if (pos >= s.size() || s[pos] != '[') {
    throw std::runtime_error("Expected JSON array");
  }
  ++pos;
  std::vector<T> out;
  skip_ws(s, pos);
  if (pos < s.size() && s[pos] == ']') {
    ++pos;
    return out;
  }
  while (pos < s.size()) {
    out.push_back(static_cast<T>(parse_json_number(s, pos)));
    skip_ws(s, pos);
    if (pos < s.size() && s[pos] == ',') {
      ++pos;
      continue;
    }
    if (pos < s.size() && s[pos] == ']') {
      ++pos;
      return out;
    }
    throw std::runtime_error("Malformed JSON array");
  }
  throw std::runtime_error("Unterminated JSON array");
}

void skip_json_value(const std::string& s, size_t& pos) {
  skip_ws(s, pos);
  if (pos >= s.size()) return;
  if (s[pos] == '"') {
    (void)parse_json_string(s, pos);
  } else if (s[pos] == '[') {
    int depth = 0;
    while (pos < s.size()) {
      if (s[pos] == '"') {
        (void)parse_json_string(s, pos);
        continue;
      }
      if (s[pos] == '[') ++depth;
      if (s[pos] == ']') {
        --depth;
        ++pos;
        if (depth == 0) break;
        continue;
      }
      ++pos;
    }
  } else if (s[pos] == '{') {
    int depth = 0;
    while (pos < s.size()) {
      if (s[pos] == '"') {
        (void)parse_json_string(s, pos);
        continue;
      }
      if (s[pos] == '{') ++depth;
      if (s[pos] == '}') {
        --depth;
        ++pos;
        if (depth == 0) break;
        continue;
      }
      ++pos;
    }
  } else {
    while (pos < s.size() && s[pos] != ',' && s[pos] != '}') {
      ++pos;
    }
  }
}

NetlistData load_netlist_json(const std::string& path) {
  std::ifstream ifs(path);
  if (!ifs) {
    throw std::runtime_error("Failed to open netlist JSON: " + path);
  }
  std::ostringstream oss;
  oss << ifs.rdbuf();
  const std::string s = oss.str();

  NetlistData data;
  size_t pos = 0;
  skip_ws(s, pos);
  if (pos >= s.size() || s[pos] != '{') {
    throw std::runtime_error("Netlist JSON must start with '{'");
  }
  ++pos;
  while (pos < s.size()) {
    skip_ws(s, pos);
    if (pos < s.size() && s[pos] == '}') {
      ++pos;
      break;
    }
    std::string key = parse_json_string(s, pos);
    skip_ws(s, pos);
    if (pos >= s.size() || s[pos] != ':') {
      throw std::runtime_error("Expected ':' after key " + key);
    }
    ++pos;
    if (key == "name") {
      data.name = parse_json_string(s, pos);
    } else if (key == "num_nets") {
      data.num_nets = static_cast<int>(parse_json_number(s, pos));
    } else if (key == "num_nodes") {
      data.num_nodes = static_cast<int>(parse_json_number(s, pos));
    } else if (key == "num_pins") {
      data.num_pins = static_cast<int>(parse_json_number(s, pos));
    } else if (key == "degrees") {
      data.degrees = parse_json_array<int>(s, pos);
    } else if (key == "netpin_start") {
      data.netpin_start = parse_json_array<int>(s, pos);
    } else if (key == "flat_netpin") {
      data.flat_netpin = parse_json_array<int>(s, pos);
    } else if (key == "net_mask") {
      auto tmp = parse_json_array<int>(s, pos);
      data.net_mask.resize(tmp.size());
      for (size_t i = 0; i < tmp.size(); ++i) {
        data.net_mask[i] = static_cast<unsigned char>(tmp[i] != 0 ? 1 : 0);
      }
    } else if (key == "x") {
      data.x = parse_json_array<float>(s, pos);
    } else if (key == "y") {
      data.y = parse_json_array<float>(s, pos);
    } else {
      skip_json_value(s, pos);
    }
    skip_ws(s, pos);
    if (pos < s.size() && s[pos] == ',') {
      ++pos;
    }
  }

  if (data.num_nets <= 0 ||
      static_cast<int>(data.netpin_start.size()) != data.num_nets + 1 ||
      static_cast<int>(data.net_mask.size()) != data.num_nets ||
      static_cast<int>(data.x.size()) != data.num_nodes ||
      static_cast<int>(data.y.size()) != data.num_nodes) {
    throw std::runtime_error("Invalid array sizes in netlist JSON: " + path);
  }
  if (data.degrees.empty()) {
    data.degrees.resize(data.num_nets);
    for (int i = 0; i < data.num_nets; ++i) {
      data.degrees[i] = data.netpin_start[i + 1] - data.netpin_start[i];
    }
  }
  return data;
}

void cpu_reference_hpwl(const NetlistData& data, std::vector<float>& ref_x,
                        std::vector<float>& ref_y) {
  ref_x.assign(data.num_nets, 0.0f);
  ref_y.assign(data.num_nets, 0.0f);
  for (int i = 0; i < data.num_nets; ++i) {
    if (!data.net_mask[i]) continue;
    float min_x = FLT_MAX;
    float max_x = -FLT_MAX;
    float min_y = FLT_MAX;
    float max_y = -FLT_MAX;
    for (int j = data.netpin_start[i]; j < data.netpin_start[i + 1]; ++j) {
      int pin = data.flat_netpin[j];
      float xv = data.x[pin];
      float yv = data.y[pin];
      if (xv < min_x) min_x = xv;
      if (xv > max_x) max_x = xv;
      if (yv < min_y) min_y = yv;
      if (yv > max_y) max_y = yv;
    }
    ref_x[i] = max_x - min_x;
    ref_y[i] = max_y - min_y;
  }
}

}  // namespace

int main(int argc, char** argv) {
  std::string netlist_path;
  std::string order = "original";
  std::string axes = "xy";
  std::string manifest_out;
  int block_size = 512;

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--netlist" && i + 1 < argc) {
      netlist_path = argv[++i];
    } else if (arg == "--order" && i + 1 < argc) {
      order = argv[++i];
    } else if (arg == "--axes" && i + 1 < argc) {
      axes = argv[++i];
    } else if (arg == "--block-size" && i + 1 < argc) {
      block_size = std::atoi(argv[++i]);
    } else if (arg == "--manifest-out" && i + 1 < argc) {
      manifest_out = argv[++i];
    } else if (arg == "--help" || arg == "-h") {
      printf(
          "Usage: %s --netlist <path.json> [--order original|degree_grouped|degree_desc|degree_asc] "
          "[--axes x|xy] [--block-size 512] [--manifest-out <manifest.json>]\n",
          argv[0]);
      return 0;
    } else {
      fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
      return 1;
    }
  }

  if (netlist_path.empty()) {
    fprintf(stderr, "Error: --netlist is required\n");
    return 1;
  }
  if (block_size <= 0) {
    fprintf(stderr, "Error: --block-size must be positive\n");
    return 1;
  }
  if (axes != "x" && axes != "xy") {
    fprintf(stderr, "Error: --axes must be 'x' or 'xy'\n");
    return 1;
  }

  NetlistData orig = load_netlist_json(netlist_path);

  // Measure host permutation + CSR reordering preprocessing cost separately.
  std::vector<int> perm(orig.num_nets);
  std::iota(perm.begin(), perm.end(), 0);
  std::vector<int> re_netpin_start(orig.num_nets + 1, 0);
  std::vector<int> re_flat_netpin(orig.flat_netpin.size());
  std::vector<unsigned char> re_net_mask(orig.num_nets);
  std::vector<int> re_degrees(orig.num_nets);

  double preprocess_us = 0.0;
  auto t_pre_start = std::chrono::steady_clock::now();
  if (order == "original") {
    re_netpin_start = orig.netpin_start;
    re_flat_netpin = orig.flat_netpin;
    re_net_mask = orig.net_mask;
    re_degrees = orig.degrees;
  } else if (order == "degree_grouped" || order == "degree_desc" ||
             order == "degree_asc") {
    bool descending = (order != "degree_asc");
    std::stable_sort(perm.begin(), perm.end(), [&](int a, int b) {
      int da = orig.degrees[a];
      int db = orig.degrees[b];
      if (da != db) return descending ? (da > db) : (da < db);
      return a < b;
    });
    int cursor = 0;
    re_netpin_start[0] = 0;
    for (int new_i = 0; new_i < orig.num_nets; ++new_i) {
      int old_i = perm[new_i];
      int s = orig.netpin_start[old_i];
      int e = orig.netpin_start[old_i + 1];
      int deg = e - s;
      for (int k = 0; k < deg; ++k) {
        re_flat_netpin[cursor + k] = orig.flat_netpin[s + k];
      }
      cursor += deg;
      re_netpin_start[new_i + 1] = cursor;
      re_net_mask[new_i] = orig.net_mask[old_i];
      re_degrees[new_i] = deg;
    }
  } else {
    fprintf(stderr, "Error: unsupported --order '%s'\n", order.c_str());
    return 1;
  }
  auto t_pre_end = std::chrono::steady_clock::now();
  if (order != "original") {
    preprocess_us =
        std::chrono::duration<double, std::micro>(t_pre_end - t_pre_start)
            .count();
  }

  float* d_x = nullptr;
  float* d_y = nullptr;
  int* d_flat_netpin = nullptr;
  int* d_netpin_start = nullptr;
  unsigned char* d_net_mask = nullptr;
  float* d_partial_x = nullptr;
  float* d_partial_y = nullptr;

  CUDA_CHECK(cudaMalloc(&d_x, orig.num_nodes * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_flat_netpin, re_flat_netpin.size() * sizeof(int)));
  CUDA_CHECK(
      cudaMalloc(&d_netpin_start, re_netpin_start.size() * sizeof(int)));
  CUDA_CHECK(
      cudaMalloc(&d_net_mask, re_net_mask.size() * sizeof(unsigned char)));
  CUDA_CHECK(cudaMalloc(&d_partial_x, orig.num_nets * sizeof(float)));

  CUDA_CHECK(cudaMemcpy(d_x, orig.x.data(), orig.num_nodes * sizeof(float),
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_flat_netpin, re_flat_netpin.data(),
                        re_flat_netpin.size() * sizeof(int),
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_netpin_start, re_netpin_start.data(),
                        re_netpin_start.size() * sizeof(int),
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_net_mask, re_net_mask.data(),
                        re_net_mask.size() * sizeof(unsigned char),
                        cudaMemcpyHostToDevice));

  if (axes == "xy") {
    CUDA_CHECK(cudaMalloc(&d_y, orig.num_nodes * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_partial_y, orig.num_nets * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_y, orig.y.data(), orig.num_nodes * sizeof(float),
                          cudaMemcpyHostToDevice));
  }

  int grid_dim = (orig.num_nets + block_size - 1) / block_size;
  computeHPWL<float><<<grid_dim, block_size>>>(
      d_x, d_flat_netpin, d_netpin_start, d_net_mask, orig.num_nets,
      d_partial_x);
  CUDA_CHECK(cudaGetLastError());
  if (axes == "xy") {
    computeHPWL<float><<<grid_dim, block_size>>>(
        d_y, d_flat_netpin, d_netpin_start, d_net_mask, orig.num_nets,
        d_partial_y);
    CUDA_CHECK(cudaGetLastError());
  }
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<float> gpu_re_x(orig.num_nets, 0.0f);
  std::vector<float> gpu_re_y(orig.num_nets, 0.0f);
  CUDA_CHECK(cudaMemcpy(gpu_re_x.data(), d_partial_x,
                        orig.num_nets * sizeof(float), cudaMemcpyDeviceToHost));
  if (axes == "xy") {
    CUDA_CHECK(cudaMemcpy(gpu_re_y.data(), d_partial_y,
                          orig.num_nets * sizeof(float),
                          cudaMemcpyDeviceToHost));
  }

  std::vector<float> ref_x, ref_y;
  cpu_reference_hpwl(orig, ref_x, ref_y);

  double total_gpu = 0.0;
  double total_cpu = 0.0;
  float max_abs_err = 0.0f;
  int mismatches = 0;

  for (int new_i = 0; new_i < orig.num_nets; ++new_i) {
    int old_i = perm[new_i];
    float err_x = std::fabs(gpu_re_x[new_i] - ref_x[old_i]);
    if (err_x > max_abs_err) max_abs_err = err_x;
    if (err_x > 1e-4f) ++mismatches;
    total_gpu += gpu_re_x[new_i];
    total_cpu += ref_x[old_i];
    if (axes == "xy") {
      float err_y = std::fabs(gpu_re_y[new_i] - ref_y[old_i]);
      if (err_y > max_abs_err) max_abs_err = err_y;
      if (err_y > 1e-4f) ++mismatches;
      total_gpu += gpu_re_y[new_i];
      total_cpu += ref_y[old_i];
    }
  }

  if (!manifest_out.empty()) {
    std::ofstream mfs(manifest_out);
    if (!mfs) {
      fprintf(stderr, "Failed to write manifest: %s\n", manifest_out.c_str());
      return 2;
    }
    mfs << "{\n"
        << "  \"workload\": \"" << orig.name << "\",\n"
        << "  \"order\": \"" << order << "\",\n"
        << "  \"axes\": \"" << axes << "\",\n"
        << "  \"preprocess_us\": " << preprocess_us << ",\n"
        << "  \"num_nets\": " << orig.num_nets << ",\n"
        << "  \"num_nodes\": " << orig.num_nodes << ",\n"
        << "  \"num_pins\": " << re_flat_netpin.size() << ",\n"
        << "  \"grid_dim\": " << grid_dim << ",\n"
        << "  \"block_dim\": " << block_size << ",\n"
        << "  \"total_hpwl_gpu\": " << total_gpu << ",\n"
        << "  \"total_hpwl_cpu\": " << total_cpu << ",\n"
        << "  \"max_abs_err\": " << max_abs_err << ",\n"
        << "  \"mismatches\": " << mismatches << ",\n"
        << "  \"nets\": [\n";
    for (int new_i = 0; new_i < orig.num_nets; ++new_i) {
      mfs << "    {\"slot\": " << new_i << ", \"orig_net_id\": " << perm[new_i]
          << ", \"degree\": " << re_degrees[new_i]
          << ", \"logical_cta_id\": " << (new_i / block_size)
          << ", \"cta_warp_id\": " << ((new_i % block_size) / 32)
          << ", \"global_warp_id\": " << (new_i / 32)
          << ", \"lane_id\": " << (new_i % 32) << "}"
          << (new_i + 1 < orig.num_nets ? "," : "") << "\n";
    }
    mfs << "  ]\n}\n";
  }

  printf(
      "HPWL_RESULT workload=%s order=%s axes=%s nets=%d pins=%zu grid=%d block=%d "
      "preprocess_us=%.3f gpu_total=%.4f cpu_total=%.4f max_abs_err=%.6g "
      "mismatches=%d status=%s\n",
      orig.name.c_str(), order.c_str(), axes.c_str(), orig.num_nets,
      re_flat_netpin.size(), grid_dim, block_size, preprocess_us, total_gpu,
      total_cpu, max_abs_err, mismatches, (mismatches == 0 ? "PASS" : "FAIL"));

  cudaFree(d_x);
  cudaFree(d_flat_netpin);
  cudaFree(d_netpin_start);
  cudaFree(d_net_mask);
  cudaFree(d_partial_x);
  if (axes == "xy") {
    cudaFree(d_y);
    cudaFree(d_partial_y);
  }
  return mismatches == 0 ? 0 : 3;
}
