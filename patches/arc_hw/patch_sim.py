import pathlib, shutil
root=pathlib.Path(__file__).resolve().parents[1];d=root/'FlashGPU-Sim/src/gpgpu-sim'
shutil.copyfile(root/'patches/arc_trace.h',d/'arc_trace.h')
p=d/'shader.cc';s=p.read_text()
if '#include "arc_trace.h"' not in s:
 s=s.replace('#include "shader.h"','#include "shader.h"\n#include "arc_trace.h"',1)
 old='  func_exec_inst(**pipe_reg);\n  m_warp[warp_id]->instruction_dependency_issue('
 new='  func_exec_inst(**pipe_reg);'+'''\n  if (arc::trace().f) {
    auto *thread = m_thread[warp_id * m_config->warp_size];
    arc::trace().issue(m_gpu->gpu_tot_sim_cycle + m_gpu->gpu_sim_cycle,
      m_sid, get_kernel()->get_uid(), **pipe_reg, thread->get_ctaid().x, thread->get_tid().x);
  }\n  m_warp[warp_id]->instruction_dependency_issue('''
 assert s.count(old)==1;s=s.replace(old,new)
 old='    m_stats->warp_stall_counts[reason]++;'
 new=old+'''\n    if (arc::trace().f && m_shader->get_kernel())
      arc::trace().row(m_shader->m_gpu->gpu_tot_sim_cycle + m_shader->m_gpu->gpu_sim_cycle,
        "WARP_STATE",m_shader->get_sid(),wid,warp(wid).get_dynamic_warp_id(),0,0,0,
        reason,0,m_shader->get_kernel()->get_uid());'''
 assert s.count(old)==1;s=s.replace(old,new)
 old='void shader_core_ctx::warp_inst_complete(const warp_inst_t &inst) {'
 s=s.replace(old,old+'\n  arc::trace().inst(m_gpu->gpu_tot_sim_cycle + m_gpu->gpu_sim_cycle,"COMPLETE",m_sid,inst);',1)
 p.write_text(s)
p=d/'mem_fetch.cc';s=p.read_text()
if '#include "arc_trace.h"' not in s:
 s=s.replace('#include "mem_fetch.h"','#include "mem_fetch.h"\n#include "arc_trace.h"',1)
 old='  m_timestamp = cycle;';s=s.replace(old,old+'\n  if(inst && inst->is_load() && inst->space.get_type()==global_space) arc::trace().inst(cycle,"MEM_ALLOC",sid,*inst,m_request_uid,access.get_addr());',1)
 old='  m_status_change = cycle;\n}'
 assert s.count(old)==1
 s=s.replace(old,'  m_status_change = cycle;\n  if(!m_inst.empty() && m_inst.is_load() && m_inst.space.get_type()==global_space) arc::trace().inst(cycle,"MEM_STATUS",m_requester_sm_id,m_inst,m_request_uid,status);\n}',1)
 p.write_text(s)
print('Applied observer-only ARC trace patch')
p=d/'shader.cc';s=p.read_text()
if '// ARC memory request/response observation' not in s:
 def event(event,ptr):
  return f'if ({ptr}->get_inst().is_load() && {ptr}->get_inst().space.get_type()==global_space) arc::trace().inst(m_gpu->gpu_tot_sim_cycle+m_gpu->gpu_sim_cycle,"{event}",m_sid,{ptr}->get_inst(),{ptr}->get_request_uid(),{ptr}->get_addr());'
 anchor='        l1_latency_queue[bank_id][m_config->m_L1D_config.l1_latency - 1] = mf;'
 assert s.count(anchor)==1;s=s.replace(anchor,anchor+'\n        // ARC memory request/response observation\n        '+event('MEM_REQUEST','mf'))
 anchor='        l1_latency_queue[j][0] = NULL;\n        if (mf_next->get_inst().is_load()) {'
 assert s.count(anchor)==1;s=s.replace(anchor,'        '+event('MEM_RESPONSE','mf_next')+'\n'+anchor)
 anchor='          mem_fetch *mf = m_L1D->next_access();'
 assert s.count(anchor)==1;s=s.replace(anchor,anchor+'\n          '+event('MEM_RESPONSE','mf'))
 anchor='      m_icnt->push(mf);\n      inst.accessq_pop_back();'
 assert s.count(anchor)==1;s=s.replace(anchor,'      '+event('MEM_REQUEST','mf')+'\n'+anchor)
 # bypass responses at LD/ST FIFO entry; cached responses are recorded at next_access instead
 anchor='void ldst_unit::fill(mem_fetch *mf) {'
 s=s.replace(anchor,anchor+'\n  if (mf->get_inst().cache_op==CACHE_GLOBAL || m_L1D==NULL || (m_core->get_config()->gmem_skip_L1D && mf->get_inst().cache_op!=CACHE_L1)) { '+event('MEM_RESPONSE','mf')+' }')
 # Zero-latency cache configuration support
 anchor='  bool read_sent = was_read_sent(events);'
 start=s.index('mem_stage_stall_type ldst_unit::process_cache_access(');idx=s.index(anchor,start)
 insert='\n  if (status != RESERVATION_FAIL) { '+event('MEM_REQUEST','mf')+' }\n  if (status == HIT) { '+event('MEM_RESPONSE','mf')+' }\n'
 s=s[:idx]+insert+s[idx:]
 p.write_text(s)
print('Memory acceptance/response probes applied')
