#pragma once
// Compatibility bindings for callers using the pre-PR176 fused API names.
#include "sm90_fp8_fp4_mega.hpp"
#if !defined(DG_USE_TVM_FFI) && !defined(DG_USE_TORCH_LIBRARY)
#include <pybind11/functional.h>
namespace deep_gemm::sm90_fused_mega {
static void register_apis(pybind11::module_& m) {
    using namespace sm90_fp8_fp4_mega;
    m.def("get_token_alignment_for_sm90_fused_mega_moe", &get_token_alignment_for_sm90_fp8_fp4_mega_moe);
    m.def("get_symm_buffer_size_for_sm90_fused_mega_moe", &get_symm_buffer_size_for_sm90_fp8_fp4_mega_moe);
    m.def("sm90_fused_fp8_mega_moe", &sm90_fp8_fp4_mega_moe);
    m.def("sm90_fused_fp8_mxfp4_mega_moe", &sm90_fp8_mxfp4_mega_moe);
    m.def("expand_mxfp4_mega_moe_weight", &expand_mxfp4_mega_moe_weight);
    m.def("build_mxfp4_mega_moe_expert_mask", &build_mxfp4_mega_moe_expert_mask);
}
}
#endif
