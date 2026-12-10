"""Command-line interface for building overlays and launching EvolveEngine-Spark servers."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

from evolveengine_spark.presets import PRESETS, build_preset_overlay, get_preset


def _cmd_list_presets(args: argparse.Namespace) -> int:
    if args.json:
        payload = {k: v.to_dict() for k, v in PRESETS.items()}
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0
    for name, preset in PRESETS.items():
        print(f"{name:22s} | K_max={preset.max_spec_width} | {preset.target_kv_precision}")
        print(f"    {preset.description}")
    return 0


def _cmd_build_overlay(args: argparse.Namespace) -> int:
    dest = Path(args.output).resolve()
    out = build_preset_overlay(
        dest,
        args.preset,
        with_probe_hooks=args.with_probe_hooks,
        enable_step_profiler=args.enable_step_profiler,
    )
    preset = get_preset(args.preset)
    print(f"[evolveengine-spark] Built overlay ({args.preset}) -> {out}")
    print(f"  PYTHONPATH={out}:$PYTHONPATH")
    print("  Recommended env:")
    for k, v in sorted(preset.env.items()):
        print(f"    export {k}={v}")
    return 0


def _build_launch_spec(args: argparse.Namespace, overlay_dir: Path) -> tuple[list[str], dict[str, str]]:
    preset = get_preset(args.preset)
    env = dict(os.environ)
    env.update(preset.env)
    prev_py = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{overlay_dir}{os.pathsep}{prev_py}" if prev_py else str(overlay_dir)

    cmd = [
        args.python,
        "-m",
        "sglang.launch_server",
        "--model-path",
        args.model_path,
        "--host",
        args.host,
        "--port",
        str(args.port),
        "--max-running-requests",
        str(args.max_running_requests),
        *preset.recommended_sglang_args,
    ]
    if args.draft_model_path:
        cmd.extend(["--speculative-draft-model-path", args.draft_model_path])
    if args.extra_sglang_args:
        extra = list(args.extra_sglang_args)
        if extra and extra[0] == "--":
            extra = extra[1:]
        cmd.extend(extra)
    return cmd, env


def _cmd_launch(args: argparse.Namespace) -> int:
    overlay_dir = Path(args.overlay_dir).resolve()
    cmd, env = _build_launch_spec(args, overlay_dir)
    preset = get_preset(args.preset)

    if args.dry_run:
        print(
            json.dumps(
                {
                    "preset": preset.name,
                    "overlay_dir": str(overlay_dir),
                    "env_overrides": {
                        "PYTHONPATH": env["PYTHONPATH"],
                        **preset.env,
                    },
                    "cmd": cmd,
                    "shell_cmd": " ".join(shlex.quote(c) for c in cmd),
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0

    if not args.reuse_overlay or not (overlay_dir / "sglang").is_dir():
        build_preset_overlay(
            overlay_dir,
            args.preset,
            with_probe_hooks=args.with_probe_hooks,
            enable_step_profiler=args.enable_step_profiler,
        )

    print(f"[evolveengine-spark] Launching preset={preset.name} overlay={overlay_dir}", flush=True)
    proc = subprocess.run(cmd, env=env, check=False)
    return int(proc.returncode)


def _cmd_doctor(_args: argparse.Namespace) -> int:
    pkgs = ["sglang", "torch", "triton", "flashinfer-python", "transformers", "tokenizers"]
    report: dict[str, object] = {
        "python": sys.version.split()[0],
        "packages": {},
        "cuda": {"available": False},
    }
    pkg_map: dict[str, str | None] = {}
    for p in pkgs:
        try:
            pkg_map[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            pkg_map[p] = None
    report["packages"] = pkg_map

    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            dev = torch.cuda.get_device_properties(0)
            report["cuda"] = {
                "available": True,
                "device_name": dev.name,
                "compute_capability": f"sm_{dev.major}{dev.minor}",
                "sm_count": dev.multi_processor_count,
                "total_memory_gib": round(dev.total_memory / (1024**3), 2),
            }
    except Exception as exc:  # pragma: no cover
        report["cuda"] = {"available": False, "error": str(exc)}

    print(json.dumps(report, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="ee-spark",
        description="EvolveEngine-Spark: Optimized SGLang 0.5.20 overlay builder and server launcher for GB10 (SM121).",
    )
    sub = p.add_subparsers(dest="command", required=True)

    lp = sub.add_parser("list-presets", help="List available certified B2/B3/B4 engine presets.")
    lp.add_argument("--json", action="store_true", help="Output full preset definitions as JSON.")
    lp.set_defaults(func=_cmd_list_presets)

    bo = sub.add_parser("build-overlay", help="Materialize a patched SGLang 0.5.20 overlay directory.")
    bo.add_argument("--preset", default="b3-fp8-lossless", choices=sorted(PRESETS), help="Preset name.")
    bo.add_argument("--output", required=True, help="Destination overlay directory.")
    bo.add_argument("--with-probe-hooks", action="store_true", help="Include logit verification probe hooks.")
    bo.add_argument("--enable-step-profiler", action="store_true", help="Include CUDA-event step profiler.")
    bo.set_defaults(func=_cmd_build_overlay)

    ln = sub.add_parser("launch", help="Build overlay and launch sglang.launch_server with preset env/flags.")
    ln.add_argument("--preset", default="b3-fp8-lossless", choices=sorted(PRESETS), help="Preset name.")
    ln.add_argument("--model-path", required=True, help="Path or HF repo ID for Target FP8 model.")
    ln.add_argument("--draft-model-path", default="", help="Path to DSpark draft model directory (matched width).")
    ln.add_argument("--overlay-dir", default=".ee-spark-overlay", help="Directory to build/store patched sglang overlay.")
    ln.add_argument("--reuse-overlay", action="store_true", help="Reuse existing overlay directory if present.")
    ln.add_argument("--host", default="127.0.0.1", help="Bind host.")
    ln.add_argument("--port", type=int, default=30000, help="Bind port.")
    ln.add_argument("--max-running-requests", type=int, default=20, help="SGLang --max-running-requests.")
    ln.add_argument("--python", default=sys.executable, help="Python interpreter used to run sglang.launch_server.")
    ln.add_argument("--with-probe-hooks", action="store_true", help="Include logit probe hooks in overlay.")
    ln.add_argument("--enable-step-profiler", action="store_true", help="Include CUDA-event step profiler in overlay.")
    ln.add_argument("--dry-run", action="store_true", help="Print resolved launch command & env without launching.")
    ln.add_argument("extra_sglang_args", nargs=argparse.REMAINDER, help="Extra flags passed to sglang.launch_server.")
    ln.set_defaults(func=_cmd_launch)

    dr = sub.add_parser("doctor", help="Inspect Python, SGLang, Triton, FlashInfer, and CUDA SM environment.")
    dr.set_defaults(func=_cmd_doctor)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
