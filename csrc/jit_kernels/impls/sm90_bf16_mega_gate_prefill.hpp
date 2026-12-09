#pragma once

#include <deep_gemm/layout/mega_gate.cuh>

#include "runtime_utils.hpp"

namespace deep_gemm {

static int get_sm90_mega_gate_prefill_splits(const int token_tiles, const int hidden,
                                           const int expert_groups, const int num_sms) {
    using Tile = layout::mega_gate::Sm90PrefillTile;
    const int limit = std::max(1, num_sms / (expert_groups * token_tiles));
    int splits = 1;
    for (int s = 2; s <= limit; ++s)
        if (hidden % (Tile::kHidden * s) == 0) splits = s;
    return splits;
}

static bool use_sm90_bf16_mega_gate_prefill(const int tokens, const int hidden, const int experts) {
    const auto desc = GemmDesc {
        .gemm_type = GemmType::Normal,
        .kernel_type = KernelType::KernelNoSF,
        .m = tokens, .n = experts, .k = hidden, .num_groups = 1,
        .a_dtype = torch::kBFloat16, .b_dtype = torch::kBFloat16,
        .cd_dtype = torch::kFloat,
        .major_a = cute::UMMA::Major::K, .major_b = cute::UMMA::Major::K,
        .with_accumulation = false,
        .num_sms = runtime->get_num_sms(), .tc_util = runtime->get_tc_util(),
        .compiled_dims = "nk"
    };
    const auto config = get_best_config<SM90ArchSpec>(desc);
    using Tile = layout::mega_gate::Sm90PrefillTile;
    const int token_tiles = ceil_div(tokens, static_cast<int>(Tile::kTokens));
    const int expert_groups = experts / Tile::kExperts;
    // Aligned partitions fill otherwise idle producers even if the native
    // GEMM chooser uses one math WG. Decode remains governed by swap admission.
    const bool can_split_k = get_sm90_mega_gate_prefill_splits(token_tiles, hidden, expert_groups, runtime->get_num_sms()) > 1;
    return config.launch_config.num_math_threads > layout::mega_gate::Sm90RegisterBudget::kWarpgroupThreads or can_split_k;
}

struct SM90MegaGatePrefillConfig {
    int quant_warpgroups;
    int math_registers;
    int other_registers;
    int threads;
    int groups;
    int workers;
    int stages;
    int splits;
    bool tma_output;
};

static SM90MegaGatePrefillConfig get_sm90_mega_gate_prefill_config(
        const int tokens, const int hidden, const int experts, const bool fuse) {
    using Tile = layout::mega_gate::Sm90PrefillTile;
    using Registers = layout::mega_gate::Sm90RegisterBudget;
    const int groups = experts / Tile::kExperts;
    const int blocks = ceil_div(tokens, static_cast<int>(Tile::kTokens));
    const int splits = get_sm90_mega_gate_prefill_splits(blocks, hidden, groups, runtime->get_num_sms());
    const int producers = groups * splits;
    const int workers = std::min(blocks, runtime->get_num_sms() / producers);
    const int local_rows = ceil_div(blocks, workers) * Tile::kTokens;
    // Add router groups only when they reduce the longest per-warp row loop.
    // N96 needs at least 74 entry registers in this compiler: 6 groups fit,
    // whereas 7/8 groups provide only 72/64 registers at kernel entry.
    int quant_warpgroups = 1;
    int route_rounds = ceil_div<int>(local_rows, (Tile::kMathWarpgroups + 2) * 4 * producers);
    for (int q = 2; q <= 3; ++q) {
        const int rounds = ceil_div<int>(local_rows, (Tile::kMathWarpgroups + 1 + q) * 4 * producers);
        if (rounds < route_rounds) { quant_warpgroups = q; route_rounds = rounds; }
    }
    if (fuse) quant_warpgroups = 3;
    const int threads = (Tile::kMathWarpgroups + 1 + quant_warpgroups) * Registers::kWarpgroupThreads;
    const int other = fuse ? Tile::kQuantRegisters : Tile::kRouterRegisters;
    const int math = fuse ? Tile::kFusedMathRegisters :
        (Registers::entry(threads) * (3 + quant_warpgroups) - (1 + quant_warpgroups) * other) / 2 / 8 * 8;
    const int output_stages = (Tile::kSharedCapacityBytes - Tile::kStaticSharedBytes - Tile::kOutputBytes) / Tile::kStageBytes;
    // For short K slices, TMA avoids a large scatter-store epilogue. Long
    // slices retain the input stages that would otherwise hold the C buffer.
    const bool tma_output = fuse || hidden / (Tile::kHidden * splits) <= 2 * output_stages;
    const int max_stages = (Tile::kSharedCapacityBytes - Tile::kStaticSharedBytes -
        (tma_output ? Tile::kOutputBytes : 0)) / Tile::kStageBytes;
    const int stages = std::min<int>(fuse ? Tile::kFusedStages : Tile::kStages, max_stages);
    return {quant_warpgroups, math, other, threads, groups, workers, stages, splits, tma_output};
}

static void sm90_bf16_mega_gate_prefill(
        const torch::Tensor& x, const torch::Tensor& weight,
        const std::optional<torch::Tensor>& bias, const std::optional<torch::Tensor>& image_bias,
        const std::optional<torch::Tensor>& image_mask, const std::optional<torch::Tensor>& mask,
        const torch::Tensor& ids, const torch::Tensor& weights,
        const torch::Tensor& quant_x, const torch::Tensor& quant_sf, const torch::Tensor& barriers,
        const int tokens, const int hidden, const int experts, const int topk,
        const int scoring_type, const float scaling) {
    using Tile = layout::mega_gate::Sm90PrefillTile;
    const bool fuse = quant_x.defined();
    const auto config = get_sm90_mega_gate_prefill_config(tokens, hidden, experts, fuse);
    DG_HOST_ASSERT(experts % Tile::kExperts == 0 and hidden % (2 * Tile::kHidden) == 0);
    DG_HOST_ASSERT(config.workers > 0 and topk <= Tile::kMaxTopK);
    // A tail TMA store writes a complete tile, so K slices need padded strides.
    const int padded_tokens = align(tokens, static_cast<int>(Tile::kTokens));
    const auto logits = torch::empty({padded_tokens * config.splits, experts}, x.options().dtype(torch::kFloat));
    const auto tx = make_tma_a_desc(cute::UMMA::Major::K, x, tokens, hidden,
                                   Tile::kTokens, Tile::kHidden, hidden, 1, 128);
    const auto tw = make_tma_b_desc(cute::UMMA::Major::K, weight, experts, hidden,
                                   Tile::kExperts, Tile::kHidden, hidden, 1, 128);
    const auto td = make_tma_cd_desc(logits, static_cast<int>(logits.size(0)), experts, Tile::kTokens / Tile::kMathWarpgroups,
                                    128 / sizeof(float), experts, 1, 128);
    const auto kernel = jit->compile("sm90_bf16_mega_gate_prefill", std::format(R"(
#include <deep_gemm/impls/sm90_bf16_mega_gate_prefill.cuh>
using namespace deep_gemm;
static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&sm90_bf16_mega_gate_prefill_impl<{}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}>);
}}
)", experts, hidden, topk, scoring_type, config.stages, config.quant_warpgroups,
       config.math_registers, config.other_registers, fuse, config.splits, config.tma_output));
    jit->launch(kernel, {
        .num_smem_bytes = Tile::kStageBytes * config.stages + (config.tma_output ? Tile::kOutputBytes : 0),
        .grid_dim = dim3(config.workers * config.groups * config.splits, 1, 1),
        .block_dim = dim3(config.threads, 1, 1),
    }, tx, tw, td, x.const_data_ptr(),
       bias ? bias->const_data_ptr() : nullptr, image_bias ? image_bias->const_data_ptr() : nullptr,
       image_mask ? image_mask->const_data_ptr() : nullptr, mask ? mask->const_data_ptr() : nullptr,
       logits.data_ptr(), barriers.data_ptr(),
       fuse ? quant_x.data_ptr() : nullptr, fuse ? quant_sf.data_ptr() : nullptr, ids.data_ptr(), weights.data_ptr(),
       static_cast<uint32_t>(tokens), static_cast<uint32_t>(fuse ? quant_x.size(0) : tokens), scaling);
}

} // namespace deep_gemm
