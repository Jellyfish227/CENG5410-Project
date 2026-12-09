// Extracted verbatim from XPlace; BSD-3-Clause, see licenses/XPlace-LICENSE.
__global__ void wa_wirelength_masked_scale_hpwl_kernel(
    const torch::PackedTensorAccessor32<float, 2, torch::RestrictPtrTraits> pin_pos,
    const torch::PackedTensorAccessor32<int64_t, 1, torch::RestrictPtrTraits> hyperedge_list,
    const torch::PackedTensorAccessor32<int64_t, 1, torch::RestrictPtrTraits> hyperedge_list_end,
    const torch::PackedTensorAccessor32<bool, 1, torch::RestrictPtrTraits> net_mask,
    const torch::PackedTensorAccessor32<float, 1, torch::RestrictPtrTraits> hpwl_scale,
    torch::PackedTensorAccessor32<float, 2, torch::RestrictPtrTraits> partial_wa_wl,
    torch::PackedTensorAccessor32<float, 2, torch::RestrictPtrTraits> partial_hpwl,
    torch::PackedTensorAccessor32<float, 2, torch::RestrictPtrTraits> pin_grad,
    int num_nets,
    float inv_gamma) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int i = index >> 1;  // net index
    if (i < num_nets && net_mask[i]) {
        const int c = index & 1;  // channel index
        int64_t start_idx = 0;
        if (i != 0) {
            start_idx = hyperedge_list_end[i - 1];
        }
        int64_t end_idx = hyperedge_list_end[i];
        if (end_idx != start_idx) {
            int64_t pin_id = hyperedge_list[start_idx];
            float x_min = pin_pos[pin_id][c];
            float x_max = pin_pos[pin_id][c];
            for (int64_t idx = start_idx + 1; idx < end_idx; idx++) {
                float cur_x = pin_pos[hyperedge_list[idx]][c];
                x_min = min(cur_x, x_min);
                x_max = max(cur_x, x_max);
            }
            partial_hpwl[i][c] = round((x_max - x_min) * hpwl_scale[c]);
            // partial_hpwl[i][c] = round(abs(x_max - x_min) * hpwl_scale[c]);

            float sum_x_exp_x = 0;
            float sum_x_exp_nx = 0;
            float sum_exp_x = 0;
            float sum_exp_nx = 0;

            for (int64_t idx = start_idx; idx < end_idx; idx++) {
                float cur_x = pin_pos[hyperedge_list[idx]][c];
                float recenter_exp_x = exp((cur_x - x_max) * inv_gamma);
                float recenter_exp_nx = exp((x_min - cur_x) * inv_gamma);

                sum_x_exp_x += cur_x * recenter_exp_x;
                sum_x_exp_nx += cur_x * recenter_exp_nx;
                sum_exp_x += recenter_exp_x;
                sum_exp_nx += recenter_exp_nx;
            }
            float inv_sum_exp_x = 1 / sum_exp_x;
            float inv_sum_exp_nx = 1 / sum_exp_nx;

            float s_x = sum_x_exp_x * inv_sum_exp_x;
            float ns_nx = sum_x_exp_nx * inv_sum_exp_nx;
            partial_wa_wl[i][c] = s_x - ns_nx;
            float x_coeff = inv_gamma * inv_sum_exp_x;
            float nx_coeff = -inv_gamma * inv_sum_exp_nx;
            float grad_const = (1 - inv_gamma * s_x) * inv_sum_exp_x;
            float grad_nconst = (1 + inv_gamma * ns_nx) * inv_sum_exp_nx;

            for (int64_t idx = start_idx; idx < end_idx; idx++) {
                int64_t pin_id = hyperedge_list[idx];
                float cur_x = pin_pos[pin_id][c];
                float recenter_exp_x = exp((cur_x - x_max) * inv_gamma);
                float recenter_exp_nx = exp((x_min - cur_x) * inv_gamma);

                pin_grad[pin_id][c] = (grad_const + x_coeff * cur_x) * recenter_exp_x -
                                      (grad_nconst + nx_coeff * cur_x) * recenter_exp_nx;
            }
        }
    }
}
