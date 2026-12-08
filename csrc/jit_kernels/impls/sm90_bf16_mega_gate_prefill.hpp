#pragma once

#include <deep_gemm/layout/mega_gate.cuh>

#include "runtime_utils.hpp"

namespace deep_gemm {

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
    // Narrow single-warpgroup GEMMs lose the weight-reuse benefit at smaller
    // shapes. Keep their persistent projection instead of a token-count cutoff.
    return config.launch_config.num_math_threads > layout::mega_gate::Sm90RegisterBudget::kWarpgroupThreads;
}

struct SM90MegaGatePrefillConfig {
    int quant_warpgroups;
    int math_registers;
    int other_registers;
    int threads;
    int groups;
    int workers;
    int stages;
};

static SM90MegaGatePrefillConfig get_sm90_mega_gate_prefill_config(
        const int tokens, const int experts, const bool fuse) {
    using Tile = layout::mega_gate::Sm90PrefillTile;
    using Registers = layout::mega_gate::Sm90RegisterBudget;
    // One additional warpgroup serves the TMA warp and routing. Fused calls
    // provide three more groups for vectorized FP8 conversion and SF reduction.
    const int quant_warpgroups = fuse ? 3 : 1;
    const int threads = (Tile::kMathWarpgroups + 1 + quant_warpgroups) * Registers::kWarpgroupThreads;
    const int groups = experts / Tile::kExperts;
    // One CTA per SM is limited by shared memory. All N groups must be resident
    // together before any of them waits for complete scores.
    const int workers = std::min(ceil_div(tokens, static_cast<int>(Tile::kTokens)), runtime->get_num_sms() / groups);
    return {quant_warpgroups, static_cast<int>(fuse ? Tile::kFusedMathRegisters : Tile::kMathRegisters),
            static_cast<int>(fuse ? Tile::kQuantRegisters : Tile::kRouterRegisters), threads, groups, workers,
            static_cast<int>(fuse ? Tile::kFusedStages : Tile::kStages)};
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
    const auto config = get_sm90_mega_gate_prefill_config(tokens, experts, fuse);
    DG_HOST_ASSERT(experts % Tile::kExperts == 0 and hidden % (2 * Tile::kHidden) == 0);
    DG_HOST_ASSERT(config.workers > 0 and topk <= Tile::kMaxTopK);
    const auto logits = torch::empty({tokens, experts}, x.options().dtype(torch::kFloat));
    const auto tx = make_tma_a_desc(cute::UMMA::Major::K, x, tokens, hidden,
                                   Tile::kTokens, Tile::kHidden, hidden, 1, 128);
    const auto tw = make_tma_b_desc(cute::UMMA::Major::K, weight, experts, hidden,
                                   Tile::kExperts, Tile::kHidden, hidden, 1, 128);
    const auto td = make_tma_cd_desc(logits, tokens, experts, Tile::kTokens / Tile::kMathWarpgroups,
                                    128 / sizeof(float), experts, 1, 128);
    const auto kernel = jit->compile("sm90_bf16_mega_gate_prefill", std::format(R"(
#include <deep_gemm/impls/sm90_bf16_mega_gate_prefill.cuh>
using namespace deep_gemm;
static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&sm90_bf16_mega_gate_prefill_impl<{}, {}, {}, {}, {}, {}, {}, {}, {}>);
}}
)", experts, hidden, topk, scoring_type, config.stages, config.quant_warpgroups,
       config.math_registers, config.other_registers, fuse));
    jit->launch(kernel, {
        .num_smem_bytes = Tile::kStageBytes * config.stages + (fuse ? Tile::kOutputBytes : 0),
        .grid_dim = dim3(config.workers * config.groups, 1, 1),
        .block_dim = dim3(config.threads, 1, 1),
    }, tx, tw, td, x.const_data_ptr(),
       bias ? bias->const_data_ptr() : nullptr, image_bias ? image_bias->const_data_ptr() : nullptr,
       image_mask ? image_mask->const_data_ptr() : nullptr, mask ? mask->const_data_ptr() : nullptr,
       logits.data_ptr(), barriers.data_ptr(),
       fuse ? quant_x.data_ptr() : nullptr, fuse ? quant_sf.data_ptr() : nullptr, ids.data_ptr(), weights.data_ptr(),
       static_cast<uint32_t>(tokens), static_cast<uint32_t>(fuse ? quant_x.size(0) : tokens), scaling);
}

} // namespace deep_gemm
