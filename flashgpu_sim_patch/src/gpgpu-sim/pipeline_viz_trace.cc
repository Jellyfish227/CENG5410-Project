#include "pipeline_viz_trace.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "../../libcuda/gpgpu_context.h"
#include "../abstract_hardware_model.h"
#include "../cuda-sim/cuda-sim.h"
#include "../cuda-sim/ptx_ir.h"
#include "gpu-sim.h"
#include "mem_fetch.h"
#include "scoreboard.h"
#include "shader.h"

namespace pipeline_viz_trace {

bool g_active = false;

namespace {

struct WarpMeta {
  bool valid = false;
  unsigned kernel_uid = 0;
  unsigned hw_cta_id = 0;
  int logical_cta_id = -1;
  int cta_warp_id = -1;
  unsigned dyn_warp_id = 0;
};

struct UidInfo {
  uint64_t seq = 0;
  unsigned kernel_uid = 0;
  unsigned warp_id = 0;
  address_type pc = 0;
  std::string op_name;
  bool is_load = false;
};

struct PcMeta {
  bool valid = false;
  std::string ptx_text;
  std::string src_file;
  unsigned src_line = 0;
  std::string op_name;
  std::string space_name;
};

struct WarpSummary {
  unsigned kernel_uid = 0;
  unsigned sm_id = 0;
  unsigned warp_id = 0;
  unsigned hw_cta_id = 0;
  int logical_cta_id = -1;
  int cta_warp_id = -1;
  unsigned dyn_warp_id = 0;
  uint64_t first_cycle = UINT64_MAX;
  uint64_t last_cycle = 0;
  uint64_t issue_cycles = 0;
  uint64_t issued_insts = 0;
  uint64_t active_lane_slots_issued = 0;
  uint64_t inactive_lane_slots_issued = 0;
  uint64_t exited_lane_slots_issued = 0;
  uint64_t stall_dep_gmem_cycles = 0;
  uint64_t stall_dep_shared_cycles = 0;
  uint64_t stall_dep_alu_cycles = 0;
  uint64_t stall_dep_sfu_cycles = 0;
  uint64_t stall_dep_other_cycles = 0;
  uint64_t stall_dep_barrier_cycles = 0;
  uint64_t stall_res_pipe_cycles = 0;
  uint64_t stall_res_rf_cycles = 0;
  uint64_t stall_not_selected_cycles = 0;
  uint64_t stall_ibuf_empty_cycles = 0;
  uint64_t stall_live_lane_slots = 0;
  uint64_t stall_exited_lane_slots = 0;
  uint64_t ldst_coal_stall_cycles = 0;
  uint64_t ldst_bk_conf_cycles = 0;
  uint64_t ldst_mshr_stall_cycles = 0;
  uint64_t ldst_icnt_stall_cycles = 0;
  uint64_t ldst_other_stall_cycles = 0;
  uint64_t gmem_load_insts = 0;
  uint64_t gmem_load_sectors = 0;
  uint64_t gmem_l1_hits = 0;
  uint64_t gmem_l1_misses = 0;
  uint64_t gmem_l1_hit_reserved = 0;
  uint64_t gmem_bypass_reqs = 0;
};

struct PcSummary {
  unsigned kernel_uid = 0;
  address_type pc = 0;
  std::string op_name;
  std::string space_name;
  std::string ptx_text;
  std::string src_file;
  unsigned src_line = 0;
  uint64_t issue_count = 0;
  uint64_t active_lanes_sum = 0;
  uint64_t inactive_lanes_sum = 0;
  uint64_t stall_dep_gmem_cycles = 0;
  uint64_t stall_dep_alu_cycles = 0;
  uint64_t stall_dep_other_cycles = 0;
  uint64_t stall_res_cycles = 0;
  uint64_t stall_not_selected_cycles = 0;
  uint64_t ldst_stall_cycles = 0;
  uint64_t gmem_load_sectors = 0;
  uint64_t gmem_l1_hits = 0;
  uint64_t gmem_l1_misses = 0;
  uint64_t gmem_l1_hit_reserved = 0;
  uint64_t exec_latency_sum = 0;
  uint64_t completed_count = 0;
};

struct StallEdgeKey {
  unsigned kernel_uid = 0;
  address_type prod_pc = 0;
  address_type cons_pc = 0;
  std::string prod_type;
  bool operator<(const StallEdgeKey &o) const {
    if (kernel_uid != o.kernel_uid) return kernel_uid < o.kernel_uid;
    if (prod_pc != o.prod_pc) return prod_pc < o.prod_pc;
    if (cons_pc != o.cons_pc) return cons_pc < o.cons_pc;
    return prod_type < o.prod_type;
  }
};

struct PendingWbMf {
  unsigned mf_uid = 0;
  unsigned long long addr = 0;
};

struct SmTraceState {
  uint64_t ibuf_seq[MAX_WARP_PER_SM][2] = {{0}};
  address_type ibuf_pc[MAX_WARP_PER_SM][2] = {{0}};
  WarpMeta warp_meta[MAX_WARP_PER_SM];
  std::unordered_map<unsigned, UidInfo> uid_info;
  std::unordered_map<unsigned, uint64_t> uid_issue_cycle;
  std::unordered_map<address_type, PcMeta> pc_meta;
  PendingWbMf pending_wb_mf;

  // Key: (uint64_t(kernel_uid) << 32) | warp_id (per-SM, so unique per dyn warp too if we key by dyn_warp_id)
  std::map<std::pair<unsigned, unsigned>, WarpSummary> warp_summaries;
  std::map<std::pair<unsigned, address_type>, PcSummary> pc_summaries;
  std::map<StallEdgeKey, uint64_t> stall_edges;
};

struct KernelRecord {
  unsigned kernel_uid = 0;
  std::string name;
  dim3 grid_dim{1, 1, 1};
  dim3 block_dim{1, 1, 1};
  unsigned long long start_cycle = 0;
  unsigned long long end_cycle = 0;
  unsigned long long sim_insn = 0;
  unsigned long long tot_insn = 0;
  bool ended = false;
};

std::once_flag g_init_flag;
std::mutex g_io_mutex;
std::mutex g_kernel_mutex;
std::atomic<uint64_t> g_next_seq{1};

bool g_has_trace_file = false;
bool g_has_summary_file = false;
std::string g_trace_path;
std::string g_summary_path;
FILE *g_trace_fp = nullptr;
bool g_summary_written = false;

int g_target_kernel = 1;  // 1-based kernel UID, -1 for all
int g_target_sm = 0;      // -1 for all
bool g_all_warps = true;
std::unordered_set<unsigned> g_target_warps;
unsigned long long g_cycle_start = 0;
unsigned long long g_cycle_end = 0;  // 0 = unbounded

std::vector<SmTraceState> g_sm_states;
std::unordered_map<unsigned, KernelRecord> g_kernels;
std::atomic<unsigned long long> g_primary_kernel_start_cycle{0};
std::atomic<unsigned> g_primary_kernel_uid{0};

std::string sanitize_text(const std::string &in) {
  std::string out;
  out.reserve(in.size());
  bool prev_space = false;
  for (char ch : in) {
    if (ch == '\t' || ch == '\r' || ch == '\n') {
      if (!prev_space) {
        out.push_back(' ');
        prev_space = true;
      }
    } else if (ch == ' ') {
      if (!prev_space) {
        out.push_back(' ');
        prev_space = true;
      }
    } else {
      out.push_back(ch);
      prev_space = false;
    }
  }
  while (!out.empty() && out.back() == ' ') out.pop_back();
  size_t start = 0;
  while (start < out.size() && out[start] == ' ') ++start;
  return start > 0 ? out.substr(start) : out;
}

std::string json_escape(const std::string &s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (unsigned char c : s) {
    switch (c) {
      case '"':  out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) {
          char buf[8];
          snprintf(buf, sizeof(buf), "\\u%04x", c);
          out += buf;
        } else {
          out.push_back(static_cast<char>(c));
        }
    }
  }
  return out;
}

const char *op_name_str(int op) {
  switch (op) {
    case SP_OP: return "SP";
    case SFU_OP: return "SFU";
    case ALU_SFU_OP: return "ALU_SFU";
    case DP_OP: return "DP";
    case INTP_OP: return "INT";
    case ALU_OP: return "ALU";
    case LOAD_OP: return "LD";
    case STORE_OP: return "ST";
    case BRANCH_OP: return "BRANCH";
    case BARRIER_OP: return "BARRIER";
    case MBARRIER_OP: return "MBARRIER";
    case MEMORY_BARRIER_OP: return "MEMBAR";
    case CALL_OPS: return "CALL";
    case RET_OPS: return "RET";
    case EXIT_OPS: return "EXIT";
    case TENSOR_CORE_LOAD_OP: return "LDSM";
    case TENSOR_CORE_STORE_OP: return "STMATRIX";
    case TENSOR_CORE_OP: return "MMA";
    case TENSOR_MEMORY_ACCELERATOR_OP: return "TMA";
    case ASYNC_COPY_OP: return "CP_ASYNC";
    case TENSOR_MAP_OP: return "TENSOR_MAP";
    case NO_OP: return "NOP";
    default: return "OTHER";
  }
}

const char *space_name_str(enum _memory_space_t sp) {
  switch (sp) {
    case undefined_space: return "NONE";
    case reg_space: return "REG";
    case local_space: return "LOCAL";
    case shared_space: return "SHARED";
    case sstarr_space: return "SSTARR";
    case param_space_unclassified: return "PARAM";
    case param_space_kernel: return "PARAM_K";
    case param_space_local: return "PARAM_L";
    case const_space: return "CONST";
    case tex_space: return "TEX";
    case surf_space: return "SURF";
    case global_space: return "GLOBAL";
    case generic_space: return "GENERIC";
    case instruction_space: return "INST";
    default: return "OTHER";
  }
}

const char *producer_name_str(reg_producer_t p) {
  switch (p) {
    case PROD_MEM_GLOBAL: return "MEM_GLOBAL";
    case PROD_MEM_SHARED: return "MEM_SHARED";
    case PROD_TENSOR_CORE: return "TENSOR";
    case PROD_SP_INT: return "SP_INT";
    case PROD_SFU: return "SFU";
    case PROD_TMA: return "TMA";
    case PROD_TENSOR_MAP: return "TENSOR_MAP";
    default: return "OTHER";
  }
}

int producer_severity_rank(reg_producer_t p) {
  switch (p) {
    case PROD_MEM_GLOBAL: return 6;
    case PROD_TMA: return 5;
    case PROD_TENSOR_CORE: return 4;
    case PROD_SFU: return 3;
    case PROD_MEM_SHARED: return 2;
    case PROD_SP_INT: return 1;
    default: return 0;
  }
}

bool kernel_matches(unsigned kernel_uid) {
  if (g_target_kernel < 0) return true;
  return static_cast<int>(kernel_uid) == g_target_kernel;
}

bool detail_trace_matches(unsigned kernel_uid, unsigned sm_id, unsigned warp_id,
                          unsigned long long cycle) {
  if (!g_has_trace_file || g_trace_fp == nullptr) return false;
  if (kernel_uid != 0 && !kernel_matches(kernel_uid)) return false;
  if (g_target_sm >= 0 && static_cast<int>(sm_id) != g_target_sm) return false;
  if (!g_all_warps && g_target_warps.find(warp_id) == g_target_warps.end())
    return false;
  unsigned long long kstart = g_primary_kernel_start_cycle.load(std::memory_order_relaxed);
  if (g_cycle_start > 0 && cycle < kstart + g_cycle_start) return false;
  if (g_cycle_end > 0 && cycle > kstart + g_cycle_end) return false;
  return true;
}

PcMeta extract_pc_meta(const shader_core_ctx *shader, const warp_inst_t *inst,
                       address_type pc) {
  PcMeta meta;
  meta.valid = true;
  if (inst != nullptr) {
    meta.op_name = op_name_str(inst->op);
    meta.space_name = space_name_str(inst->space.get_type());
    const ptx_instruction *ptx_inst =
        dynamic_cast<const ptx_instruction *>(inst);
    if (ptx_inst != nullptr) {
      meta.src_file = ptx_inst->source_file() ? ptx_inst->source_file() : "";
      meta.src_line = ptx_inst->source_line();
      const char *src = ptx_inst->get_source();
      meta.ptx_text = sanitize_text(src ? src : ptx_inst->to_string());
    }
  } else {
    meta.op_name = "OTHER";
    meta.space_name = "NONE";
  }
  if (meta.ptx_text.empty() && shader != nullptr) {
    std::string raw =
        shader->get_config()->gpgpu_ctx->func_sim->ptx_get_insn_str(pc);
    meta.ptx_text = sanitize_text(raw);
  }
  return meta;
}

const PcMeta &ensure_pc_meta(SmTraceState &st, const shader_core_ctx *shader,
                             const warp_inst_t *inst, address_type pc) {
  auto it = st.pc_meta.find(pc);
  if (it != st.pc_meta.end() && it->second.valid) return it->second;
  PcMeta meta = extract_pc_meta(shader, inst, pc);
  auto res = st.pc_meta.emplace(pc, std::move(meta));
  return res.first->second;
}

std::string format_reg_list(const warp_inst_t *inst, bool outputs) {
  if (inst == nullptr) return "";
  std::vector<unsigned> regs;
  if (outputs) {
    for (unsigned r = 0; r < MAX_OUTPUT_VALUES; ++r) {
      if (inst->out[r] > 0) regs.push_back(inst->out[r]);
    }
    for (unsigned r : inst->extra_out) {
      if (r > 0) regs.push_back(r);
    }
  } else {
    for (unsigned i = 0; i < inst->incount && i < 24; ++i) {
      if (inst->in[i] > 0) regs.push_back(inst->in[i]);
    }
    for (unsigned r : inst->extra_in) {
      if (r > 0) regs.push_back(r);
    }
    if (inst->pred > 0) regs.push_back(static_cast<unsigned>(inst->pred));
    if (inst->ar1 > 0) regs.push_back(static_cast<unsigned>(inst->ar1));
    if (inst->ar2 > 0) regs.push_back(static_cast<unsigned>(inst->ar2));
  }
  std::ostringstream oss;
  for (size_t i = 0; i < regs.size(); ++i) {
    if (i > 0) oss << ',';
    oss << 'r' << regs[i];
  }
  return oss.str();
}

void write_trace_line(const char *event, unsigned long long cycle, int sm,
                      int warp, uint64_t seq, unsigned long long uid,
                      unsigned long long pc, const std::string &a1,
                      const std::string &a2, const std::string &a3,
                      const std::string &a4, const std::string &extra) {
  if (g_trace_fp == nullptr) return;
  std::lock_guard<std::mutex> lock(g_io_mutex);
  if (g_trace_fp == nullptr) return;
  fprintf(g_trace_fp,
          "%s\t%llu\t%d\t%d\t%llu\t%llu\t0x%llx\t%s\t%s\t%s\t%s\t%s\n",
          event, cycle, sm, warp, static_cast<unsigned long long>(seq), uid, pc,
          a1.empty() ? "-" : a1.c_str(), a2.empty() ? "-" : a2.c_str(),
          a3.empty() ? "-" : a3.c_str(), a4.empty() ? "-" : a4.c_str(),
          extra.empty() ? "-" : extra.c_str());
}

WarpSummary &get_warp_summary(SmTraceState &st, unsigned kernel_uid,
                              unsigned sm_id, unsigned warp_id) {
  const WarpMeta &wm = st.warp_meta[warp_id];
  unsigned dyn_id = wm.valid ? wm.dyn_warp_id : warp_id;
  auto key = std::make_pair(kernel_uid, dyn_id);
  auto it = st.warp_summaries.find(key);
  if (it != st.warp_summaries.end()) return it->second;
  WarpSummary ws;
  ws.kernel_uid = kernel_uid;
  ws.sm_id = sm_id;
  ws.warp_id = warp_id;
  ws.hw_cta_id = wm.valid ? wm.hw_cta_id : 0;
  ws.logical_cta_id = wm.valid ? wm.logical_cta_id : -1;
  ws.cta_warp_id = wm.valid ? wm.cta_warp_id : -1;
  ws.dyn_warp_id = dyn_id;
  return st.warp_summaries.emplace(key, ws).first->second;
}

PcSummary &get_pc_summary(SmTraceState &st, unsigned kernel_uid,
                          address_type pc, const PcMeta &pm) {
  auto key = std::make_pair(kernel_uid, pc);
  auto it = st.pc_summaries.find(key);
  if (it != st.pc_summaries.end()) return it->second;
  PcSummary ps;
  ps.kernel_uid = kernel_uid;
  ps.pc = pc;
  ps.op_name = pm.op_name;
  ps.space_name = pm.space_name;
  ps.ptx_text = pm.ptx_text;
  ps.src_file = pm.src_file;
  ps.src_line = pm.src_line;
  return st.pc_summaries.emplace(key, ps).first->second;
}

void write_summary_json() {
  if (!g_has_summary_file || g_summary_path.empty()) return;
  std::lock_guard<std::mutex> lock(g_io_mutex);
  if (g_summary_written) return;
  g_summary_written = true;

  FILE *fp = fopen(g_summary_path.c_str(), "w");
  if (!fp) {
    fprintf(stderr,
            "FlashGPU-Sim pipeline_viz_trace: failed to open summary file '%s'\n",
            g_summary_path.c_str());
    return;
  }

  std::vector<WarpSummary> all_warps;
  std::map<std::pair<unsigned, address_type>, PcSummary> merged_pcs;
  std::map<StallEdgeKey, uint64_t> merged_edges;

  for (unsigned sm = 0; sm < MAX_STREAMING_MULTIPROCESSORS; ++sm) {
    const SmTraceState &st = g_sm_states[sm];
    for (const auto &kv : st.warp_summaries) {
      all_warps.push_back(kv.second);
    }
    for (const auto &kv : st.pc_summaries) {
      auto it = merged_pcs.find(kv.first);
      if (it == merged_pcs.end()) {
        merged_pcs.emplace(kv.first, kv.second);
      } else {
        PcSummary &dst = it->second;
        const PcSummary &src = kv.second;
        if (dst.ptx_text.empty() && !src.ptx_text.empty())
          dst.ptx_text = src.ptx_text;
        if (dst.src_file.empty() && !src.src_file.empty()) {
          dst.src_file = src.src_file;
          dst.src_line = src.src_line;
        }
        dst.issue_count += src.issue_count;
        dst.active_lanes_sum += src.active_lanes_sum;
        dst.inactive_lanes_sum += src.inactive_lanes_sum;
        dst.stall_dep_gmem_cycles += src.stall_dep_gmem_cycles;
        dst.stall_dep_alu_cycles += src.stall_dep_alu_cycles;
        dst.stall_dep_other_cycles += src.stall_dep_other_cycles;
        dst.stall_res_cycles += src.stall_res_cycles;
        dst.stall_not_selected_cycles += src.stall_not_selected_cycles;
        dst.ldst_stall_cycles += src.ldst_stall_cycles;
        dst.gmem_load_sectors += src.gmem_load_sectors;
        dst.gmem_l1_hits += src.gmem_l1_hits;
        dst.gmem_l1_misses += src.gmem_l1_misses;
        dst.gmem_l1_hit_reserved += src.gmem_l1_hit_reserved;
        dst.exec_latency_sum += src.exec_latency_sum;
        dst.completed_count += src.completed_count;
      }
    }
    for (const auto &kv : st.stall_edges) {
      merged_edges[kv.first] += kv.second;
    }
  }

  std::sort(all_warps.begin(), all_warps.end(),
            [](const WarpSummary &a, const WarpSummary &b) {
              if (a.kernel_uid != b.kernel_uid) return a.kernel_uid < b.kernel_uid;
              if (a.logical_cta_id != b.logical_cta_id)
                return a.logical_cta_id < b.logical_cta_id;
              if (a.cta_warp_id != b.cta_warp_id)
                return a.cta_warp_id < b.cta_warp_id;
              if (a.sm_id != b.sm_id) return a.sm_id < b.sm_id;
              return a.dyn_warp_id < b.dyn_warp_id;
            });

  fprintf(fp, "{\n");
  fprintf(fp, "  \"target_kernel\": %d,\n", g_target_kernel);
  fprintf(fp, "  \"kernels\": [\n");
  {
    std::lock_guard<std::mutex> klock(g_kernel_mutex);
    std::vector<KernelRecord> klist;
    for (const auto &kv : g_kernels) klist.push_back(kv.second);
    std::sort(klist.begin(), klist.end(),
              [](const KernelRecord &a, const KernelRecord &b) {
                return a.kernel_uid < b.kernel_uid;
              });
    for (size_t i = 0; i < klist.size(); ++i) {
      const KernelRecord &k = klist[i];
      fprintf(fp,
              "    {\"kernel_uid\": %u, \"name\": \"%s\", "
              "\"grid_dim\": [%u, %u, %u], \"block_dim\": [%u, %u, %u], "
              "\"start_cycle\": %llu, \"end_cycle\": %llu, "
              "\"kernel_cycles\": %llu, \"sim_insn\": %llu, \"tot_insn\": %llu}%s\n",
              k.kernel_uid, json_escape(k.name).c_str(),
              k.grid_dim.x, k.grid_dim.y, k.grid_dim.z,
              k.block_dim.x, k.block_dim.y, k.block_dim.z,
              k.start_cycle, k.end_cycle,
              (k.end_cycle >= k.start_cycle ? (k.end_cycle - k.start_cycle) : 0ULL),
              k.sim_insn, k.tot_insn, (i + 1 < klist.size()) ? "," : "");
    }
  }
  fprintf(fp, "  ],\n");

  fprintf(fp, "  \"warps\": [\n");
  for (size_t i = 0; i < all_warps.size(); ++i) {
    const WarpSummary &w = all_warps[i];
    uint64_t fc = (w.first_cycle == UINT64_MAX) ? 0 : w.first_cycle;
    uint64_t span = (w.last_cycle >= fc && w.first_cycle != UINT64_MAX)
                        ? (w.last_cycle - fc + 1)
                        : 0;
    fprintf(fp,
            "    {\"kernel_uid\": %u, \"sm_id\": %u, \"warp_id\": %u, "
            "\"hw_cta_id\": %u, \"logical_cta_id\": %d, \"cta_warp_id\": %d, "
            "\"dyn_warp_id\": %u, \"first_cycle\": %llu, \"last_cycle\": %llu, "
            "\"lifetime_cycles\": %llu, \"issue_cycles\": %llu, "
            "\"issued_insts\": %llu, \"active_lane_slots_issued\": %llu, "
            "\"inactive_lane_slots_issued\": %llu, "
            "\"exited_lane_slots_issued\": %llu, "
            "\"stall_dep_gmem_cycles\": %llu, \"stall_dep_shared_cycles\": %llu, "
            "\"stall_dep_alu_cycles\": %llu, \"stall_dep_sfu_cycles\": %llu, "
            "\"stall_dep_other_cycles\": %llu, \"stall_dep_barrier_cycles\": %llu, "
            "\"stall_res_pipe_cycles\": %llu, \"stall_res_rf_cycles\": %llu, "
            "\"stall_not_selected_cycles\": %llu, \"stall_ibuf_empty_cycles\": %llu, "
            "\"stall_live_lane_slots\": %llu, \"stall_exited_lane_slots\": %llu, "
            "\"ldst_coal_stall_cycles\": %llu, \"ldst_bk_conf_cycles\": %llu, "
            "\"ldst_mshr_stall_cycles\": %llu, \"ldst_icnt_stall_cycles\": %llu, "
            "\"ldst_other_stall_cycles\": %llu, \"gmem_load_insts\": %llu, "
            "\"gmem_load_sectors\": %llu, \"gmem_l1_hits\": %llu, "
            "\"gmem_l1_misses\": %llu, \"gmem_l1_hit_reserved\": %llu, "
            "\"gmem_bypass_reqs\": %llu}%s\n",
            w.kernel_uid, w.sm_id, w.warp_id, w.hw_cta_id, w.logical_cta_id,
            w.cta_warp_id, w.dyn_warp_id,
            static_cast<unsigned long long>(fc),
            static_cast<unsigned long long>(w.last_cycle),
            static_cast<unsigned long long>(span),
            static_cast<unsigned long long>(w.issue_cycles),
            static_cast<unsigned long long>(w.issued_insts),
            static_cast<unsigned long long>(w.active_lane_slots_issued),
            static_cast<unsigned long long>(w.inactive_lane_slots_issued),
            static_cast<unsigned long long>(w.exited_lane_slots_issued),
            static_cast<unsigned long long>(w.stall_dep_gmem_cycles),
            static_cast<unsigned long long>(w.stall_dep_shared_cycles),
            static_cast<unsigned long long>(w.stall_dep_alu_cycles),
            static_cast<unsigned long long>(w.stall_dep_sfu_cycles),
            static_cast<unsigned long long>(w.stall_dep_other_cycles),
            static_cast<unsigned long long>(w.stall_dep_barrier_cycles),
            static_cast<unsigned long long>(w.stall_res_pipe_cycles),
            static_cast<unsigned long long>(w.stall_res_rf_cycles),
            static_cast<unsigned long long>(w.stall_not_selected_cycles),
            static_cast<unsigned long long>(w.stall_ibuf_empty_cycles),
            static_cast<unsigned long long>(w.stall_live_lane_slots),
            static_cast<unsigned long long>(w.stall_exited_lane_slots),
            static_cast<unsigned long long>(w.ldst_coal_stall_cycles),
            static_cast<unsigned long long>(w.ldst_bk_conf_cycles),
            static_cast<unsigned long long>(w.ldst_mshr_stall_cycles),
            static_cast<unsigned long long>(w.ldst_icnt_stall_cycles),
            static_cast<unsigned long long>(w.ldst_other_stall_cycles),
            static_cast<unsigned long long>(w.gmem_load_insts),
            static_cast<unsigned long long>(w.gmem_load_sectors),
            static_cast<unsigned long long>(w.gmem_l1_hits),
            static_cast<unsigned long long>(w.gmem_l1_misses),
            static_cast<unsigned long long>(w.gmem_l1_hit_reserved),
            static_cast<unsigned long long>(w.gmem_bypass_reqs),
            (i + 1 < all_warps.size()) ? "," : "");
  }
  fprintf(fp, "  ],\n");

  fprintf(fp, "  \"pcs\": [\n");
  {
    size_t idx = 0;
    size_t total = merged_pcs.size();
    for (const auto &kv : merged_pcs) {
      const PcSummary &p = kv.second;
      fprintf(fp,
              "    {\"kernel_uid\": %u, \"pc\": \"0x%llx\", \"op\": \"%s\", "
              "\"space\": \"%s\", \"src_file\": \"%s\", \"src_line\": %u, "
              "\"ptx\": \"%s\", \"issue_count\": %llu, \"active_lanes_sum\": %llu, "
              "\"inactive_lanes_sum\": %llu, \"stall_dep_gmem_cycles\": %llu, "
              "\"stall_dep_alu_cycles\": %llu, \"stall_dep_other_cycles\": %llu, "
              "\"stall_res_cycles\": %llu, \"stall_not_selected_cycles\": %llu, "
              "\"ldst_stall_cycles\": %llu, \"gmem_load_sectors\": %llu, "
              "\"gmem_l1_hits\": %llu, \"gmem_l1_misses\": %llu, "
              "\"gmem_l1_hit_reserved\": %llu, \"exec_latency_sum\": %llu, "
              "\"completed_count\": %llu}%s\n",
              p.kernel_uid, static_cast<unsigned long long>(p.pc),
              json_escape(p.op_name).c_str(), json_escape(p.space_name).c_str(),
              json_escape(p.src_file).c_str(), p.src_line,
              json_escape(p.ptx_text).c_str(),
              static_cast<unsigned long long>(p.issue_count),
              static_cast<unsigned long long>(p.active_lanes_sum),
              static_cast<unsigned long long>(p.inactive_lanes_sum),
              static_cast<unsigned long long>(p.stall_dep_gmem_cycles),
              static_cast<unsigned long long>(p.stall_dep_alu_cycles),
              static_cast<unsigned long long>(p.stall_dep_other_cycles),
              static_cast<unsigned long long>(p.stall_res_cycles),
              static_cast<unsigned long long>(p.stall_not_selected_cycles),
              static_cast<unsigned long long>(p.ldst_stall_cycles),
              static_cast<unsigned long long>(p.gmem_load_sectors),
              static_cast<unsigned long long>(p.gmem_l1_hits),
              static_cast<unsigned long long>(p.gmem_l1_misses),
              static_cast<unsigned long long>(p.gmem_l1_hit_reserved),
              static_cast<unsigned long long>(p.exec_latency_sum),
              static_cast<unsigned long long>(p.completed_count),
              (++idx < total) ? "," : "");
    }
  }
  fprintf(fp, "  ],\n");

  fprintf(fp, "  \"stall_edges\": [\n");
  {
    size_t idx = 0;
    size_t total = merged_edges.size();
    for (const auto &kv : merged_edges) {
      const StallEdgeKey &ek = kv.first;
      fprintf(fp,
              "    {\"kernel_uid\": %u, \"producer_pc\": \"0x%llx\", "
              "\"consumer_pc\": \"0x%llx\", \"producer_type\": \"%s\", "
              "\"stall_cycles\": %llu}%s\n",
              ek.kernel_uid, static_cast<unsigned long long>(ek.prod_pc),
              static_cast<unsigned long long>(ek.cons_pc),
              json_escape(ek.prod_type).c_str(),
              static_cast<unsigned long long>(kv.second),
              (++idx < total) ? "," : "");
    }
  }
  fprintf(fp, "  ]\n");
  fprintf(fp, "}\n");
  fclose(fp);
}

}  // namespace

void init_from_env() {
  std::call_once(g_init_flag, []() {
    const char *trace_env = std::getenv("FGSIM_PIPE_TRACE_FILE");
    const char *sum_env = std::getenv("FGSIM_PIPE_SUMMARY_FILE");
    if (trace_env && trace_env[0] != '\0') {
      g_has_trace_file = true;
      g_trace_path = trace_env;
    }
    if (sum_env && sum_env[0] != '\0') {
      g_has_summary_file = true;
      g_summary_path = sum_env;
    }
    if (!g_has_trace_file && !g_has_summary_file) {
      g_active = false;
      return;
    }

    if (const char *k_env = std::getenv("FGSIM_PIPE_TRACE_KERNEL")) {
      if (k_env[0] != '\0') g_target_kernel = std::atoi(k_env);
    }
    if (const char *sm_env = std::getenv("FGSIM_PIPE_TRACE_SM")) {
      if (sm_env[0] != '\0') g_target_sm = std::atoi(sm_env);
    }
    if (const char *w_env = std::getenv("FGSIM_PIPE_TRACE_WARPS")) {
      if (w_env[0] != '\0' && std::strcmp(w_env, "-1") != 0) {
        std::istringstream iss(w_env);
        std::string tok;
        while (std::getline(iss, tok, ',')) {
          if (!tok.empty()) {
            g_target_warps.insert(
                static_cast<unsigned>(std::strtoul(tok.c_str(), nullptr, 10)));
            g_all_warps = false;
          }
        }
      }
    }
    if (const char *cs_env = std::getenv("FGSIM_PIPE_TRACE_CYCLE_START")) {
      if (cs_env[0] != '\0')
        g_cycle_start = std::strtoull(cs_env, nullptr, 10);
    }
    if (const char *ce_env = std::getenv("FGSIM_PIPE_TRACE_CYCLE_END")) {
      if (ce_env[0] != '\0') g_cycle_end = std::strtoull(ce_env, nullptr, 10);
    }

    g_sm_states.resize(MAX_STREAMING_MULTIPROCESSORS);

    if (g_has_trace_file) {
      g_trace_fp = fopen(g_trace_path.c_str(), "w");
      if (!g_trace_fp) {
        fprintf(stderr,
                "FlashGPU-Sim pipeline_viz_trace: failed to open '%s'\n",
                g_trace_path.c_str());
        g_has_trace_file = false;
      } else {
        fprintf(g_trace_fp,
                "# event\tcycle\tsm\twarp\tseq\tuid\tpc\ta1\ta2\ta3\ta4\textra\n");
        fflush(g_trace_fp);
      }
    }

    g_active = g_has_trace_file || g_has_summary_file;
    if (g_active) {
      std::atexit(shutdown);
    }
  });
}

void shutdown() {
  write_summary_json();
  std::lock_guard<std::mutex> lock(g_io_mutex);
  if (g_trace_fp) {
    fflush(g_trace_fp);
    fclose(g_trace_fp);
    g_trace_fp = nullptr;
  }
}

void on_kernel_start(const kernel_info_t *kernel, unsigned long long cycle) {
  if (!g_active || !kernel) return;
  unsigned kuid = kernel->get_uid();
  if (!kernel_matches(kuid)) return;

  {
    std::lock_guard<std::mutex> lock(g_kernel_mutex);
    KernelRecord rec;
    rec.kernel_uid = kuid;
    rec.name = kernel->name();
    rec.grid_dim = kernel->get_grid_dim();
    rec.block_dim = kernel->get_cta_dim();
    rec.start_cycle = cycle;
    g_kernels[kuid] = rec;
    if (g_primary_kernel_uid.load(std::memory_order_relaxed) == 0) {
      g_primary_kernel_uid.store(kuid, std::memory_order_relaxed);
      g_primary_kernel_start_cycle.store(cycle, std::memory_order_relaxed);
    }
  }

  if (g_has_trace_file && g_trace_fp != nullptr) {
    char grid_buf[64], block_buf[64];
    dim3 gd = kernel->get_grid_dim();
    dim3 bd = kernel->get_cta_dim();
    snprintf(grid_buf, sizeof(grid_buf), "%ux%ux%u", gd.x, gd.y, gd.z);
    snprintf(block_buf, sizeof(block_buf), "%ux%ux%u", bd.x, bd.y, bd.z);
    write_trace_line("KERNEL_START", cycle, -1, -1, 0, kuid, 0, grid_buf,
                     block_buf, sanitize_text(kernel->name()), "-", "-");
  }
}

void on_kernel_end(const kernel_info_t *kernel, unsigned long long cycle,
                   unsigned long long gpu_sim_insn,
                   unsigned long long gpu_tot_sim_insn) {
  if (!g_active || !kernel) return;
  unsigned kuid = kernel->get_uid();
  if (!kernel_matches(kuid)) return;

  {
    std::lock_guard<std::mutex> lock(g_kernel_mutex);
    auto it = g_kernels.find(kuid);
    if (it != g_kernels.end()) {
      it->second.end_cycle = cycle;
      it->second.sim_insn = gpu_sim_insn;
      it->second.tot_insn = gpu_tot_sim_insn;
      it->second.ended = true;
    }
  }

  if (g_has_trace_file && g_trace_fp != nullptr) {
    write_trace_line("KERNEL_END", cycle, -1, -1, 0, kuid, 0,
                     std::to_string(gpu_sim_insn),
                     std::to_string(gpu_tot_sim_insn),
                     sanitize_text(kernel->name()), "-", "-");
    std::lock_guard<std::mutex> lock(g_io_mutex);
    if (g_trace_fp) fflush(g_trace_fp);
  }

  if (g_target_kernel > 0 && static_cast<int>(kuid) == g_target_kernel) {
    write_summary_json();
  }
}

void on_warp_init(unsigned sm_id, unsigned warp_id, unsigned hw_cta_id,
                  int logical_cta_id, int cta_warp_id, unsigned dyn_warp_id,
                  unsigned kernel_uid) {
  if (!g_active || sm_id >= MAX_STREAMING_MULTIPROCESSORS ||
      warp_id >= MAX_WARP_PER_SM)
    return;
  if (!kernel_matches(kernel_uid)) return;

  SmTraceState &st = g_sm_states[sm_id];
  WarpMeta &wm = st.warp_meta[warp_id];
  wm.valid = true;
  wm.kernel_uid = kernel_uid;
  wm.hw_cta_id = hw_cta_id;
  wm.logical_cta_id = logical_cta_id;
  wm.cta_warp_id = cta_warp_id;
  wm.dyn_warp_id = dyn_warp_id;
  st.ibuf_seq[warp_id][0] = 0;
  st.ibuf_seq[warp_id][1] = 0;
  st.ibuf_pc[warp_id][0] = 0;
  st.ibuf_pc[warp_id][1] = 0;

  if (g_has_summary_file) {
    get_warp_summary(st, kernel_uid, sm_id, warp_id);
  }
  if (g_has_trace_file && g_trace_fp != nullptr && kernel_matches(kernel_uid) &&
      (g_target_sm < 0 || static_cast<int>(sm_id) == g_target_sm) &&
      (g_all_warps || g_target_warps.find(warp_id) != g_target_warps.end())) {
    write_trace_line("WARP_INIT", 0, static_cast<int>(sm_id),
                     static_cast<int>(warp_id), 0, kernel_uid, 0,
                     std::to_string(hw_cta_id), std::to_string(logical_cta_id),
                     std::to_string(cta_warp_id), std::to_string(dyn_warp_id),
                     "-");
  }
}

void on_ifetch(unsigned sm_id, unsigned warp_id, unsigned long long cycle,
               unsigned long long pc, const char *status) {
  if (!g_active || sm_id >= MAX_STREAMING_MULTIPROCESSORS ||
      warp_id >= MAX_WARP_PER_SM)
    return;
  const WarpMeta &wm = g_sm_states[sm_id].warp_meta[warp_id];
  if (!wm.valid || !kernel_matches(wm.kernel_uid)) return;
  if (detail_trace_matches(wm.kernel_uid, sm_id, warp_id, cycle)) {
    write_trace_line("IFETCH", cycle, static_cast<int>(sm_id),
                     static_cast<int>(warp_id), 0, 0, pc, status ? status : "-",
                     "-", "-", "-", "-");
  }
}

void on_ifetch_done(unsigned sm_id, unsigned warp_id, unsigned long long cycle,
                    unsigned long long pc) {
  if (!g_active || sm_id >= MAX_STREAMING_MULTIPROCESSORS ||
      warp_id >= MAX_WARP_PER_SM)
    return;
  const WarpMeta &wm = g_sm_states[sm_id].warp_meta[warp_id];
  if (!wm.valid || !kernel_matches(wm.kernel_uid)) return;
  if (detail_trace_matches(wm.kernel_uid, sm_id, warp_id, cycle)) {
    write_trace_line("IFETCH_DONE", cycle, static_cast<int>(sm_id),
                     static_cast<int>(warp_id), 0, 0, pc, "-", "-", "-", "-",
                     "-");
  }
}

void on_decode_slot(const shader_core_ctx *shader, unsigned sm_id,
                    unsigned warp_id, unsigned slot, unsigned long long cycle,
                    const warp_inst_t *inst) {
  if (!g_active || !inst || sm_id >= MAX_STREAMING_MULTIPROCESSORS ||
      warp_id >= MAX_WARP_PER_SM || slot >= 2)
    return;
  SmTraceState &st = g_sm_states[sm_id];
  const WarpMeta &wm = st.warp_meta[warp_id];
  if (!wm.valid || !kernel_matches(wm.kernel_uid)) return;

  uint64_t seq = g_next_seq.fetch_add(1, std::memory_order_relaxed);
  st.ibuf_seq[warp_id][slot] = seq;
  st.ibuf_pc[warp_id][slot] = inst->pc;

  const PcMeta &pm = ensure_pc_meta(st, shader, inst, inst->pc);
  if (g_has_summary_file) {
    get_pc_summary(st, wm.kernel_uid, inst->pc, pm);
  }

  if (detail_trace_matches(wm.kernel_uid, sm_id, warp_id, cycle)) {
    std::string out_regs = format_reg_list(inst, true);
    std::string in_regs = format_reg_list(inst, false);
    std::ostringstream extra;
    extra << "out=" << (out_regs.empty() ? "-" : out_regs)
          << ";in=" << (in_regs.empty() ? "-" : in_regs)
          << ";src=" << (pm.src_file.empty() ? "-" : pm.src_file) << ":"
          << pm.src_line << ";ptx=" << pm.ptx_text;
    write_trace_line("DECODE", cycle, static_cast<int>(sm_id),
                     static_cast<int>(warp_id), seq, 0, inst->pc,
                     std::to_string(slot), pm.op_name, pm.space_name,
                     std::to_string(inst->latency), extra.str());
  }
}

void on_ibuffer_flush(unsigned sm_id, unsigned warp_id,
                      unsigned long long cycle, const char *reason) {
  if (!g_active || sm_id >= MAX_STREAMING_MULTIPROCESSORS ||
      warp_id >= MAX_WARP_PER_SM)
    return;
  SmTraceState &st = g_sm_states[sm_id];
  const WarpMeta &wm = st.warp_meta[warp_id];
  for (unsigned slot = 0; slot < 2; ++slot) {
    uint64_t seq = st.ibuf_seq[warp_id][slot];
    address_type pc = st.ibuf_pc[warp_id][slot];
    if (seq != 0) {
      if (wm.valid && detail_trace_matches(wm.kernel_uid, sm_id, warp_id, cycle)) {
        write_trace_line("IBUF_FLUSH", cycle, static_cast<int>(sm_id),
                         static_cast<int>(warp_id), seq, 0, pc,
                         std::to_string(slot), reason ? reason : "FLUSH", "-",
                         "-", "-");
      }
      st.ibuf_seq[warp_id][slot] = 0;
      st.ibuf_pc[warp_id][slot] = 0;
    }
  }
}

void on_warp_ibuffer_flush(const shader_core_ctx *shader, unsigned warp_id,
                           const char *reason) {
  if (!g_active || shader == nullptr) return;
  shader_core_ctx *mutable_shader = const_cast<shader_core_ctx *>(shader);
  gpgpu_sim *gpu = mutable_shader->get_gpu();
  unsigned long long cycle =
      gpu ? (gpu->gpu_sim_cycle + gpu->gpu_tot_sim_cycle) : 0ULL;
  on_ibuffer_flush(shader->get_sid(), warp_id, cycle, reason);
}

void on_warp_stall(const shader_core_ctx *shader, unsigned sm_id,
                   unsigned sched_id, unsigned warp_id, unsigned dyn_warp_id,
                   unsigned long long cycle, const warp_inst_t *inst,
                   unsigned long long pc, const char *category,
                   const char *reason,
                   const std::vector<scoreboard_collision_t> *collisions,
                   unsigned live_cnt, unsigned long long live_mask) {
  if (!g_active || sm_id >= MAX_STREAMING_MULTIPROCESSORS ||
      warp_id >= MAX_WARP_PER_SM)
    return;
  SmTraceState &st = g_sm_states[sm_id];
  const WarpMeta &wm = st.warp_meta[warp_id];
  if (!wm.valid || !kernel_matches(wm.kernel_uid)) return;
  (void)dyn_warp_id;

  uint64_t seq = 0;
  if (shader != nullptr) {
    const shd_warp_t *w =
        const_cast<shader_core_ctx *>(shader)->get_shd_warp(warp_id);
    if (w != nullptr) {
      unsigned slot = w->get_ibuffer_next_slot();
      if (slot < 2 && w->is_ibuffer_slot_valid(slot)) {
        seq = st.ibuf_seq[warp_id][slot];
        if (pc == 0 && inst != nullptr) pc = inst->pc;
      }
    }
  }

  std::string dep_str;
  if (collisions != nullptr && !collisions->empty()) {
    std::ostringstream oss;
    for (size_t i = 0; i < collisions->size(); ++i) {
      const scoreboard_collision_t &c = (*collisions)[i];
      uint64_t pseq = 0;
      auto uit = st.uid_info.find(c.producer_uid);
      if (uit != st.uid_info.end()) pseq = uit->second.seq;
      if (i > 0) oss << ',';
      oss << 'r' << c.regnum << ":uid" << c.producer_uid << ":seq" << pseq
          << ':' << producer_name_str(c.producer_type);
    }
    dep_str = oss.str();
  }

  if (g_has_summary_file) {
    WarpSummary &ws = get_warp_summary(st, wm.kernel_uid, sm_id, warp_id);
    ws.first_cycle = std::min<uint64_t>(ws.first_cycle, cycle);
    ws.last_cycle = std::max<uint64_t>(ws.last_cycle, cycle);
    ws.stall_live_lane_slots += live_cnt;
    ws.stall_exited_lane_slots += (32u > live_cnt ? 32u - live_cnt : 0u);

    const std::string cat_s = category ? category : "";
    const std::string rsn_s = reason ? reason : "";
    if (cat_s == "DEP_SCOREBOARD") {
      if (rsn_s == "MEM_GLOBAL") ws.stall_dep_gmem_cycles++;
      else if (rsn_s == "MEM_SHARED") ws.stall_dep_shared_cycles++;
      else if (rsn_s == "SP_INT") ws.stall_dep_alu_cycles++;
      else if (rsn_s == "SFU") ws.stall_dep_sfu_cycles++;
      else ws.stall_dep_other_cycles++;
    } else if (cat_s == "DEP_BARRIER") {
      ws.stall_dep_barrier_cycles++;
    } else if (cat_s == "RES_PIPE") {
      ws.stall_res_pipe_cycles++;
    } else if (cat_s == "RES_RF") {
      ws.stall_res_rf_cycles++;
    } else if (cat_s == "NOT_SELECTED") {
      ws.stall_not_selected_cycles++;
    } else if (cat_s == "IBUF_EMPTY") {
      ws.stall_ibuf_empty_cycles++;
    }

    if (pc != 0) {
      const PcMeta &pm = ensure_pc_meta(st, shader, inst, pc);
      PcSummary &ps = get_pc_summary(st, wm.kernel_uid, pc, pm);
      if (cat_s == "DEP_SCOREBOARD") {
        if (rsn_s == "MEM_GLOBAL") ps.stall_dep_gmem_cycles++;
        else if (rsn_s == "SP_INT") ps.stall_dep_alu_cycles++;
        else ps.stall_dep_other_cycles++;
      } else if (cat_s == "DEP_BARRIER") {
        ps.stall_dep_other_cycles++;
      } else if (cat_s == "RES_PIPE" || cat_s == "RES_RF") {
        ps.stall_res_cycles++;
      } else if (cat_s == "NOT_SELECTED") {
        ps.stall_not_selected_cycles++;
      }

      if (cat_s == "DEP_SCOREBOARD" && collisions != nullptr &&
          !collisions->empty()) {
        const scoreboard_collision_t *worst = &(*collisions)[0];
        for (size_t i = 1; i < collisions->size(); ++i) {
          if (producer_severity_rank((*collisions)[i].producer_type) >
              producer_severity_rank(worst->producer_type)) {
            worst = &(*collisions)[i];
          }
        }
        auto uit = st.uid_info.find(worst->producer_uid);
        address_type prod_pc = (uit != st.uid_info.end()) ? uit->second.pc : 0;
        StallEdgeKey ek{wm.kernel_uid, prod_pc, pc,
                        producer_name_str(worst->producer_type)};
        st.stall_edges[ek] += 1;
      }
    }
  }

  if (detail_trace_matches(wm.kernel_uid, sm_id, warp_id, cycle)) {
    char mask_buf[32];
    snprintf(mask_buf, sizeof(mask_buf), "0x%08llx", live_mask & 0xffffffffULL);
    write_trace_line("STALL", cycle, static_cast<int>(sm_id),
                     static_cast<int>(warp_id), seq, sched_id, pc,
                     category ? category : "-", reason ? reason : "-",
                     std::to_string(live_cnt), mask_buf,
                     dep_str.empty() ? "-" : dep_str);
  }
}

void on_warp_issue(const shader_core_ctx *shader, unsigned sm_id,
                   unsigned sched_id, unsigned warp_id, unsigned ibuf_slot,
                   unsigned long long cycle, const warp_inst_t *inst,
                   const char *pipe_name, unsigned long long active_mask,
                   unsigned active_cnt, unsigned live_cnt) {
  if (!g_active || !inst || sm_id >= MAX_STREAMING_MULTIPROCESSORS ||
      warp_id >= MAX_WARP_PER_SM)
    return;
  SmTraceState &st = g_sm_states[sm_id];
  const WarpMeta &wm = st.warp_meta[warp_id];
  if (!wm.valid || !kernel_matches(wm.kernel_uid)) return;

  uint64_t seq = 0;
  if (ibuf_slot < 2) {
    seq = st.ibuf_seq[warp_id][ibuf_slot];
    st.ibuf_seq[warp_id][ibuf_slot] = 0;
    st.ibuf_pc[warp_id][ibuf_slot] = 0;
  }
  if (seq == 0) {
    seq = g_next_seq.fetch_add(1, std::memory_order_relaxed);
  }

  const PcMeta &pm = ensure_pc_meta(st, shader, inst, inst->pc);
  UidInfo ui;
  ui.seq = seq;
  ui.kernel_uid = wm.kernel_uid;
  ui.warp_id = warp_id;
  ui.pc = inst->pc;
  ui.op_name = pm.op_name;
  ui.is_load = inst->is_load();
  st.uid_info[inst->get_uid()] = ui;
  st.uid_issue_cycle[inst->get_uid()] = cycle;

  if (g_has_summary_file) {
    WarpSummary &ws = get_warp_summary(st, wm.kernel_uid, sm_id, warp_id);
    ws.first_cycle = std::min<uint64_t>(ws.first_cycle, cycle);
    ws.last_cycle = std::max<uint64_t>(ws.last_cycle, cycle);
    ws.issue_cycles++;
    ws.issued_insts++;
    ws.active_lane_slots_issued += active_cnt;
    unsigned inactive_cnt = 32u > active_cnt ? (32u - active_cnt) : 0u;
    ws.inactive_lane_slots_issued += inactive_cnt;
    unsigned exited_cnt = 32u > live_cnt ? (32u - live_cnt) : 0u;
    ws.exited_lane_slots_issued += exited_cnt;

    PcSummary &ps = get_pc_summary(st, wm.kernel_uid, inst->pc, pm);
    ps.issue_count++;
    ps.active_lanes_sum += active_cnt;
    ps.inactive_lanes_sum += inactive_cnt;
  }

  if (detail_trace_matches(wm.kernel_uid, sm_id, warp_id, cycle)) {
    char mask_buf[32];
    snprintf(mask_buf, sizeof(mask_buf), "0x%08llx",
             active_mask & 0xffffffffULL);
    std::ostringstream extra;
    extra << "lcta=" << wm.logical_cta_id << ";cwarp=" << wm.cta_warp_id
          << ";dyn=" << wm.dyn_warp_id << ";live=" << live_cnt
          << ";op=" << pm.op_name << ";space=" << pm.space_name;
    write_trace_line("ISSUE", cycle, static_cast<int>(sm_id),
                     static_cast<int>(warp_id), seq, inst->get_uid(), inst->pc,
                     std::to_string(sched_id), pipe_name ? pipe_name : "-",
                     std::to_string(active_cnt), mask_buf, extra.str());
  }
}

void on_oc_ready(unsigned sm_id, unsigned warp_id, unsigned long long cycle,
                 const warp_inst_t *inst) {
  if (!g_active || !inst || sm_id >= MAX_STREAMING_MULTIPROCESSORS) return;
  SmTraceState &st = g_sm_states[sm_id];
  auto uit = st.uid_info.find(inst->get_uid());
  if (uit == st.uid_info.end()) return;
  const UidInfo &ui = uit->second;
  if (detail_trace_matches(ui.kernel_uid, sm_id, warp_id, cycle)) {
    write_trace_line("OC_READY", cycle, static_cast<int>(sm_id),
                     static_cast<int>(warp_id), ui.seq, inst->get_uid(),
                     inst->pc, "-", "-", "-", "-", "-");
  }
}

void on_exec_start(unsigned sm_id, unsigned warp_id, unsigned long long cycle,
                   const warp_inst_t *inst, const char *unit_name,
                   unsigned access_count) {
  if (!g_active || !inst || sm_id >= MAX_STREAMING_MULTIPROCESSORS) return;
  SmTraceState &st = g_sm_states[sm_id];
  auto uit = st.uid_info.find(inst->get_uid());
  if (uit == st.uid_info.end()) return;
  const UidInfo &ui = uit->second;

  if (g_has_summary_file && unit_name &&
      (std::strcmp(unit_name, "LDST") == 0 ||
       std::strcmp(unit_name, "X_MEM") == 0) &&
      ui.is_load && inst->space.get_type() != shared_space &&
      inst->space.get_type() != const_space) {
    WarpSummary &ws = get_warp_summary(st, ui.kernel_uid, sm_id, warp_id);
    ws.gmem_load_insts++;
    ws.gmem_load_sectors += access_count;
    const PcMeta &pm = st.pc_meta[ui.pc];
    PcSummary &ps = get_pc_summary(st, ui.kernel_uid, ui.pc, pm);
    ps.gmem_load_sectors += access_count;
  }

  if (detail_trace_matches(ui.kernel_uid, sm_id, warp_id, cycle)) {
    write_trace_line("EXEC_START", cycle, static_cast<int>(sm_id),
                     static_cast<int>(warp_id), ui.seq, inst->get_uid(),
                     inst->pc, unit_name ? unit_name : "-",
                     std::to_string(access_count), "-", "-", "-");
  }
}

void on_ldst_stall(unsigned sm_id, unsigned warp_id, unsigned long long cycle,
                   const warp_inst_t *inst, const char *reason) {
  if (!g_active || !inst || inst->empty() ||
      sm_id >= MAX_STREAMING_MULTIPROCESSORS)
    return;
  SmTraceState &st = g_sm_states[sm_id];
  auto uit = st.uid_info.find(inst->get_uid());
  if (uit == st.uid_info.end()) return;
  const UidInfo &ui = uit->second;

  if (g_has_summary_file) {
    WarpSummary &ws = get_warp_summary(st, ui.kernel_uid, sm_id, warp_id);
    ws.last_cycle = std::max<uint64_t>(ws.last_cycle, cycle);
    const std::string r = reason ? reason : "";
    if (r == "COAL_STALL") ws.ldst_coal_stall_cycles++;
    else if (r == "BK_CONF") ws.ldst_bk_conf_cycles++;
    else if (r == "MSHR_RC_FAIL") ws.ldst_mshr_stall_cycles++;
    else if (r == "ICNT_RC_FAIL" || r == "WB_ICNT_RC_FAIL")
      ws.ldst_icnt_stall_cycles++;
    else ws.ldst_other_stall_cycles++;

    const PcMeta &pm = st.pc_meta[ui.pc];
    PcSummary &ps = get_pc_summary(st, ui.kernel_uid, ui.pc, pm);
    ps.ldst_stall_cycles++;
  }

  if (detail_trace_matches(ui.kernel_uid, sm_id, warp_id, cycle)) {
    write_trace_line("LDST_STALL", cycle, static_cast<int>(sm_id),
                     static_cast<int>(warp_id), ui.seq, inst->get_uid(),
                     inst->pc, reason ? reason : "OTHER",
                     std::to_string(inst->accessq_count()), "-", "-", "-");
  }
}

void on_gmem_req(unsigned sm_id, unsigned warp_id, unsigned long long cycle,
                 const warp_inst_t *inst, const mem_fetch *mf,
                 const char *status) {
  if (!g_active || !inst || !mf || sm_id >= MAX_STREAMING_MULTIPROCESSORS)
    return;
  SmTraceState &st = g_sm_states[sm_id];
  auto uit = st.uid_info.find(inst->get_uid());
  if (uit == st.uid_info.end()) return;
  const UidInfo &ui = uit->second;

  if (g_has_summary_file && ui.is_load) {
    WarpSummary &ws = get_warp_summary(st, ui.kernel_uid, sm_id, warp_id);
    const PcMeta &pm = st.pc_meta[ui.pc];
    PcSummary &ps = get_pc_summary(st, ui.kernel_uid, ui.pc, pm);
    const std::string s = status ? status : "";
    if (s == "HIT" || s == "L1_HIT") {
      ws.gmem_l1_hits++;
      ps.gmem_l1_hits++;
    } else if (s == "MISS" || s == "L1_MISS") {
      ws.gmem_l1_misses++;
      ps.gmem_l1_misses++;
    } else if (s == "HIT_RESERVED" || s == "L1_HIT_RESERVED") {
      ws.gmem_l1_hit_reserved++;
      ps.gmem_l1_hit_reserved++;
    } else if (s == "BYPASS_ICNT") {
      ws.gmem_bypass_reqs++;
    }
  }

  if (detail_trace_matches(ui.kernel_uid, sm_id, warp_id, cycle)) {
    char addr_buf[32], lane_buf[32], sec_buf[32];
    snprintf(addr_buf, sizeof(addr_buf), "0x%llx",
             static_cast<unsigned long long>(mf->get_addr()));
    snprintf(lane_buf, sizeof(lane_buf), "0x%08lx",
             mf->get_access_warp_mask().to_ulong() & 0xffffffffUL);
    snprintf(sec_buf, sizeof(sec_buf), "0x%lx",
             mf->get_access_sector_mask().to_ulong());
    std::ostringstream extra;
    extra << "lane=" << lane_buf << ";sec=" << sec_buf;
    write_trace_line("GMEM_REQ", cycle, static_cast<int>(sm_id),
                     static_cast<int>(warp_id), ui.seq, inst->get_uid(),
                     inst->pc, std::to_string(mf->get_request_uid()), addr_buf,
                     std::to_string(mf->get_access_size()),
                     status ? status : "-", extra.str());
  }
}

void on_gmem_l1_probe(unsigned sm_id, unsigned long long cycle,
                      const mem_fetch *mf, const char *status) {
  if (!g_active || !mf || sm_id >= MAX_STREAMING_MULTIPROCESSORS) return;
  const warp_inst_t &inst = const_cast<mem_fetch *>(mf)->get_inst();
  SmTraceState &st = g_sm_states[sm_id];
  auto uit = st.uid_info.find(inst.get_uid());
  if (uit == st.uid_info.end()) return;
  const UidInfo &ui = uit->second;

  if (g_has_summary_file && ui.is_load) {
    WarpSummary &ws = get_warp_summary(st, ui.kernel_uid, sm_id, ui.warp_id);
    const PcMeta &pm = st.pc_meta[ui.pc];
    PcSummary &ps = get_pc_summary(st, ui.kernel_uid, ui.pc, pm);
    const std::string s = status ? status : "";
    if (s == "HIT") {
      ws.gmem_l1_hits++;
      ps.gmem_l1_hits++;
    } else if (s == "MISS") {
      ws.gmem_l1_misses++;
      ps.gmem_l1_misses++;
    } else if (s == "HIT_RESERVED") {
      ws.gmem_l1_hit_reserved++;
      ps.gmem_l1_hit_reserved++;
    }
  }

  if (detail_trace_matches(ui.kernel_uid, sm_id, ui.warp_id, cycle)) {
    char addr_buf[32];
    snprintf(addr_buf, sizeof(addr_buf), "0x%llx",
             static_cast<unsigned long long>(mf->get_addr()));
    write_trace_line("GMEM_L1_PROBE", cycle, static_cast<int>(sm_id),
                     static_cast<int>(ui.warp_id), ui.seq, inst.get_uid(),
                     inst.pc, std::to_string(mf->get_request_uid()), addr_buf,
                     status ? status : "-", "-", "-");
  }
}

void on_ldst_wb_select(unsigned sm_id, unsigned mf_uid,
                       unsigned long long addr) {
  if (!g_active || sm_id >= MAX_STREAMING_MULTIPROCESSORS) return;
  g_sm_states[sm_id].pending_wb_mf = PendingWbMf{mf_uid, addr};
}

void on_gmem_resp(unsigned sm_id, unsigned warp_id, unsigned long long cycle,
                  unsigned inst_uid, unsigned long long pc, unsigned mf_uid,
                  unsigned long long addr, unsigned rem_pending,
                  const char *src) {
  if (!g_active || sm_id >= MAX_STREAMING_MULTIPROCESSORS) return;
  SmTraceState &st = g_sm_states[sm_id];
  if (mf_uid == 0 && st.pending_wb_mf.mf_uid != 0) {
    mf_uid = st.pending_wb_mf.mf_uid;
    addr = st.pending_wb_mf.addr;
    st.pending_wb_mf = PendingWbMf{};
  }
  auto uit = st.uid_info.find(inst_uid);
  if (uit == st.uid_info.end()) return;
  const UidInfo &ui = uit->second;
  if (detail_trace_matches(ui.kernel_uid, sm_id, warp_id, cycle)) {
    char addr_buf[32];
    snprintf(addr_buf, sizeof(addr_buf), "0x%llx", addr);
    write_trace_line("GMEM_RESP", cycle, static_cast<int>(sm_id),
                     static_cast<int>(warp_id), ui.seq, inst_uid, pc,
                     std::to_string(mf_uid), addr_buf,
                     std::to_string(rem_pending), src ? src : "-", "-");
  }
}

void on_inst_complete(unsigned sm_id, unsigned warp_id,
                      unsigned long long cycle, const warp_inst_t *inst) {
  if (!g_active || !inst || sm_id >= MAX_STREAMING_MULTIPROCESSORS) return;
  SmTraceState &st = g_sm_states[sm_id];
  auto uit = st.uid_info.find(inst->get_uid());
  if (uit == st.uid_info.end()) return;
  const UidInfo &ui = uit->second;

  if (g_has_summary_file) {
    WarpSummary &ws = get_warp_summary(st, ui.kernel_uid, sm_id, warp_id);
    ws.last_cycle = std::max<uint64_t>(ws.last_cycle, cycle);
    const PcMeta &pm = st.pc_meta[ui.pc];
    PcSummary &ps = get_pc_summary(st, ui.kernel_uid, ui.pc, pm);
    auto cit = st.uid_issue_cycle.find(inst->get_uid());
    if (cit != st.uid_issue_cycle.end() && cycle >= cit->second) {
      ps.exec_latency_sum += (cycle - cit->second);
      ps.completed_count++;
    }
  }

  if (detail_trace_matches(ui.kernel_uid, sm_id, warp_id, cycle)) {
    write_trace_line("COMPLETE", cycle, static_cast<int>(sm_id),
                     static_cast<int>(warp_id), ui.seq, inst->get_uid(),
                     inst->pc, "-", "-", "-", "-", "-");
  }
}

}  // namespace pipeline_viz_trace
