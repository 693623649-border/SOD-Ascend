#!/usr/bin/env python3
"""Eight-device HCCL smoke test for the local Ascend node."""

import os

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401


def main() -> None:
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local_rank)
    dist.init_process_group(backend="hccl")
    value = torch.tensor(float(local_rank), device="npu")
    dist.all_reduce(value)
    expected = dist.get_world_size() * (dist.get_world_size() - 1) / 2
    if value.cpu().item() != expected:
        raise RuntimeError(f"all-reduce returned {value.cpu().item()}, expected {expected}")
    if local_rank == 0:
        print(f"HCCL all-reduce OK across {dist.get_world_size()} Ascend devices: sum={expected}")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
