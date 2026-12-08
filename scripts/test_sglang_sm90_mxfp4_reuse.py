"""Validate the real SGLang SM90 adapter against PR176's independent reference.

Run with an isolated DeepGEMM package and the target SGLang on PYTHONPATH.
Includes CUDA Graph replay, EPLB recv counters and uneven / idle EP ranks.
"""
import argparse
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist


def worker(local_rank, world_size, args):
    import deep_gemm
    from deep_gemm.utils.dist import init_dist
    from sglang.srt.environ import envs
    from sglang.srt.layers.moe.mega_moe_sm90 import run_sm90_mega_routed

    source = Path(__file__).resolve().parents[1] / "sgl_deep_gemm/tests/test_sm90_fp8_mxfp4.py"
    spec = importlib.util.spec_from_file_location("pr176_reference", source)
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    rank, nr, group = init_dist(local_rank, world_size)
    native = deep_gemm.fp8_mxfp4_mega_moe

    def through_sglang(y, l1, l2, buf, **kwargs):
        experts = SimpleNamespace(
            _mega_moe_sm90_fused_fp4=True,
            _mega_moe_sm90_fused_scale_names=("sf1", "sf2"),
            w13_weight=l1[0], sf1=l1[1], w13_mega_scale_2=l1[2],
            w2_weight=l2[0], sf2=l2[1], w2_mega_scale_2=l2[2],
        )
        x = torch.empty_like(y)
        with patch.object(deep_gemm, "fp8_mxfp4_mega_moe", native):
            result = run_sm90_mega_routed(
                experts, x, buf.topk_idx[:y.shape[0]], buf.topk_weights[:y.shape[0]],
                buf, y.shape[0], hidden_size=y.shape[1], pre_dispatch_in_buffer=True,
                num_tokens_bound=kwargs.get("num_tokens_bound"),
                activation_clamp=kwargs["activation_clamp"],
                cumulative_local_expert_recv_stats=kwargs["cumulative_local_expert_recv_stats"],
            )
        y.copy_(result)

    config = SimpleNamespace(
        bound=True, capacity=1024, clamp=10.0, dump_y="", expect_error=None,
        experts_per_rank=8, experts_per_wave=None, gran=128, graph=True,
        hidden=4096, ih=2048, input_root="", layout="tiled", masked=0.1,
        repeat=3, reuse="none", route="concentrated", scale2=True,
        split_k=False, tol=0.002, topk=6, uneven=nr > 1,
        wide_scale2=False, x_scale=1.0,
    )
    try:
        with (
            envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_SM90_WEIGHT_REUSE.override(args.mode),
            patch.object(deep_gemm, "fp8_mxfp4_mega_moe", through_sglang),
        ):
            for tokens in args.tokens:
                name = f"sglang.{args.mode}.m{tokens}"
                assert reference.run_case(name, tokens, 1, config, rank, nr, group, seed=tokens)
                if rank == 0:
                    print(name, "SGLANG_ADAPTER_PASS", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--np", type=int, default=4)
    parser.add_argument("--mode", choices=("none", "full", "mask"), required=True)
    parser.add_argument("--tokens", nargs="+", type=int, default=[32, 1024])
    args = parser.parse_args()
    torch.multiprocessing.spawn(worker, args=(args.np, args), nprocs=args.np)
