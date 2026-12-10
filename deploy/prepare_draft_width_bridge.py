#!/usr/bin/env python3
"""Prepare a width-matched symlinked DSpark draft model directory (K=4, 6, or 7).

EvolveEngine-Spark presets require `config.json` inside `--speculative-draft-model-path`
to have `block_size == gamma == max_spec_width` (e.g. K=6 for `b3-int4-k6`, K=7 for
`b3-fp8-lossless` and `b3-int4-dynk`). This helper creates a zero-copy symlink bridge
so a single draft weights checkpoint can serve any width preset cleanly.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def make_width_bridge(src_dir: Path, width_k: int, out_dir: Path) -> Path:
    src = src_dir.resolve()
    cfg_path = src / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing draft config.json in {src}")
    if not (src / "model.safetensors").is_file():
        raise FileNotFoundError(f"Missing model.safetensors in {src}")

    dst = out_dir.resolve()
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["block_size"] = int(width_k)
    cfg["gamma"] = int(width_k)
    if isinstance(cfg.get("dflash_config"), dict):
        cfg["dflash_config"]["block_size"] = int(width_k)
    (dst / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    for item in src.iterdir():
        if item.name == "config.json":
            continue
        (dst / item.name).symlink_to(item)
    return dst


def main() -> int:
    p = argparse.ArgumentParser(description="Create a width-matched symlink bridge for a DSpark draft checkpoint.")
    p.add_argument("--src", required=True, help="Source DSpark draft model directory (containing config.json + model.safetensors).")
    p.add_argument("--width", type=int, required=True, choices=[4, 6, 7], help="Target max speculation width K (4, 6, or 7).")
    p.add_argument("--out", required=True, help="Output bridge directory.")
    args = p.parse_args()

    dst = make_width_bridge(Path(args.src), args.width, Path(args.out))
    print(f"[prepare_draft_width_bridge] Created K={args.width} bridge -> {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
