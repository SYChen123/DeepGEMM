"""Compatibility names for the PR176 SM90 FP8/FP4 implementation."""
from .sm90_fp8_fp4 import (
    SM90FP8FP4SymmBuffer as SM90FusedSymmBuffer,
    fp8_mxfp4_mega_moe,
)
from .mxfp4 import transform_weights_for_fp8_mxfp4_fused_mega_moe_sm90

def get_symm_buffer_for_sm90_fused_mega_moe(*args, **kwargs):
    from .. import get_symm_buffer_for_sm90_mega_moe
    return get_symm_buffer_for_sm90_mega_moe(*args, use_fp8_fp4=True, **kwargs)

def fp8_fused_mega_moe_sm90(*args, **kwargs):
    from .. import fp8_mega_moe
    return fp8_mega_moe(*args, **kwargs)
