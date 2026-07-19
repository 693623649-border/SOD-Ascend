#!/usr/bin/env python3
"""Fail fast when a local Hugging Face safetensors checkpoint is incomplete."""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path


def _expected_safetensors_size(path: Path) -> int:
    """Return the minimum valid file size encoded by a safetensors header."""
    actual_size = path.stat().st_size
    if actual_size < 8:
        raise ValueError(f"file is shorter than the 8-byte safetensors header: {path}")

    with path.open("rb") as checkpoint:
        header_size = struct.unpack("<Q", checkpoint.read(8))[0]
        if header_size > actual_size - 8:
            raise ValueError(
                f"truncated JSON header in {path}: header={header_size}, file={actual_size}"
            )
        header = json.loads(checkpoint.read(header_size))

    tensor_ends = [
        tensor["data_offsets"][1]
        for name, tensor in header.items()
        if name != "__metadata__"
    ]
    if not tensor_ends:
        raise ValueError(f"checkpoint contains no tensor metadata: {path}")
    return 8 + header_size + max(tensor_ends)


def check_model(model_dir: Path) -> None:
    if not model_dir.is_dir():
        raise ValueError(f"model directory does not exist: {model_dir}")
    if not (model_dir / "config.json").is_file():
        raise ValueError(f"missing config.json: {model_dir}")

    index_path = model_dir / "model.safetensors.index.json"
    if index_path.is_file():
        index = json.loads(index_path.read_text())
        shard_names = sorted(set(index.get("weight_map", {}).values()))
        if not shard_names:
            raise ValueError(f"empty weight_map: {index_path}")
        checkpoint_paths = [model_dir / name for name in shard_names]
    else:
        checkpoint_paths = [model_dir / "model.safetensors"]

    part_files = sorted(model_dir.glob("*.safetensors.part"))
    missing = [path for path in checkpoint_paths if not path.is_file()]
    if missing:
        details = ", ".join(path.name for path in missing)
        suffix = f"; partial files: {', '.join(path.name for path in part_files)}" if part_files else ""
        raise ValueError(f"missing checkpoint shard(s): {details}{suffix}")

    for path in checkpoint_paths:
        actual_size = path.stat().st_size
        expected_size = _expected_safetensors_size(path)
        if actual_size != expected_size:
            raise ValueError(
                f"incomplete or malformed shard {path.name}: expected {expected_size} bytes, "
                f"found {actual_size}"
            )

    print(f"OK: {model_dir} ({len(checkpoint_paths)} complete safetensors shard(s))")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model_dir", type=Path)
    args = parser.parse_args()
    try:
        check_model(args.model_dir.resolve())
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
