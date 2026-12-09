#ifndef PIPELINE_VIZ_TRACE_H_
#define PIPELINE_VIZ_TRACE_H_

#include <cstdint>
#include <vector>

class inst_t;
class kernel_info_t;
class mem_fetch;
class shader_core_ctx;
class warp_inst_t;
struct scoreboard_collision_t;

namespace pipeline_viz_trace {

// Fast inline gate so tracing-disabled execution pays only one branch check.
extern bool g_active;
inline bool is_active() { return g_active; }

void init_from_env();
void shutdown();

void on_kernel_start(const kernel_info_t *kernel, unsigned long long cycle);
void on_kernel_end(const kernel_info_t *kernel, unsigned long long cycle,
                   unsigned long long gpu_sim_insn,
                   unsigned long long gpu_tot_sim_insn);

void on_warp_init(unsigned sm_id, unsigned warp_id, unsigned hw_cta_id,
                  int logical_cta_id, int cta_warp_id, unsigned dyn_warp_id,
                  unsigned kernel_uid);

void on_ifetch(unsigned sm_id, unsigned warp_id, unsigned long long cycle,
               unsigned long long pc, const char *status);
void on_ifetch_done(unsigned sm_id, unsigned warp_id, unsigned long long cycle,
                    unsigned long long pc);

void on_decode_slot(const shader_core_ctx *shader, unsigned sm_id,
                    unsigned warp_id, unsigned slot, unsigned long long cycle,
                    const warp_inst_t *inst);
void on_ibuffer_flush(unsigned sm_id, unsigned warp_id,
                      unsigned long long cycle, const char *reason);
void on_warp_ibuffer_flush(const shader_core_ctx *shader, unsigned warp_id,
                           const char *reason);

void on_warp_stall(const shader_core_ctx *shader, unsigned sm_id,
                   unsigned sched_id, unsigned warp_id, unsigned dyn_warp_id,
                   unsigned long long cycle, const warp_inst_t *inst,
                   unsigned long long pc, const char *category,
                   const char *reason,
                   const std::vector<scoreboard_collision_t> *collisions,
                   unsigned live_cnt, unsigned long long live_mask);

void on_warp_issue(const shader_core_ctx *shader, unsigned sm_id,
                   unsigned sched_id, unsigned warp_id, unsigned ibuf_slot,
                   unsigned long long cycle, const warp_inst_t *inst,
                   const char *pipe_name, unsigned long long active_mask,
                   unsigned active_cnt, unsigned live_cnt);

void on_oc_ready(unsigned sm_id, unsigned warp_id, unsigned long long cycle,
                 const warp_inst_t *inst);

void on_exec_start(unsigned sm_id, unsigned warp_id, unsigned long long cycle,
                   const warp_inst_t *inst, const char *unit_name,
                   unsigned access_count);

void on_ldst_stall(unsigned sm_id, unsigned warp_id, unsigned long long cycle,
                   const warp_inst_t *inst, const char *reason);

void on_gmem_req(unsigned sm_id, unsigned warp_id, unsigned long long cycle,
                 const warp_inst_t *inst, const mem_fetch *mf,
                 const char *status);

void on_gmem_l1_probe(unsigned sm_id, unsigned long long cycle,
                      const mem_fetch *mf, const char *status);

void on_ldst_wb_select(unsigned sm_id, unsigned mf_uid,
                       unsigned long long addr);

void on_gmem_resp(unsigned sm_id, unsigned warp_id, unsigned long long cycle,
                  unsigned inst_uid, unsigned long long pc, unsigned mf_uid,
                  unsigned long long addr, unsigned rem_pending,
                  const char *src);

void on_inst_complete(unsigned sm_id, unsigned warp_id,
                      unsigned long long cycle, const warp_inst_t *inst);

}  // namespace pipeline_viz_trace

#endif  // PIPELINE_VIZ_TRACE_H_
