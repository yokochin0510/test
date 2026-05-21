#!/usr/bin/env python3
"""Submit replay_s3_to_ingress.py to a Ray worker from outside Kubernetes."""

from __future__ import annotations

import argparse
import os
import sys

import ray


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--ray-address", default="ray://127.0.0.1:10001")
    p.add_argument("--namespace", default="proto-demo")
    p.add_argument("--resource-name", default="n2-cloud")
    p.add_argument("--resource-amount", type=float, default=0.001)
    p.add_argument("--runtime-working-dir", default=".")
    p.add_argument(
        "--no-runtime-env",
        action="store_true",
        help="Do not upload the local working directory as Ray runtime_env.",
    )
    p.add_argument(
        "--detach",
        action="store_true",
        help="Submit and return without waiting for replay completion.",
    )
    p.add_argument("replay_args", nargs=argparse.REMAINDER)
    return p


def _strip_separator(args: list[str]) -> list[str]:
    if args and args[0] == "--":
        return args[1:]
    return args


def main() -> None:
    args = build_parser().parse_args()
    replay_args = _strip_separator(list(args.replay_args))
    if not replay_args:
        raise SystemExit("replay arguments are required after --")

    runtime_env = None
    if not args.no_runtime_env:
        runtime_env = {
            "working_dir": os.path.abspath(args.runtime_working_dir),
            "excludes": [
                ".git",
                "__pycache__",
                "*.pyc",
                ".venv",
                "venv",
                "ray/session_*",
            ],
        }

    ray.init(
        address=args.ray_address,
        namespace=args.namespace,
        runtime_env=runtime_env,
        log_to_driver=True,
    )

    @ray.remote(
        num_cpus=0.1,
        resources={args.resource_name: args.resource_amount},
    )
    def _run_replay_remote(argv: list[str]):
        import socket
        import replay_s3_to_ingress

        print(f"[replay-remote] host={socket.gethostname()} argv={argv}", flush=True)
        return replay_s3_to_ingress.run_argv(argv)

    ref = _run_replay_remote.remote(replay_args)
    print(f"[replay-remote] submitted resource={args.resource_name}:{args.resource_amount}")

    if args.detach:
        print(f"[replay-remote] object_ref={ref.hex()}")
        return

    result = ray.get(ref)
    print(f"[replay-remote] result={result}")


if __name__ == "__main__":
    main()
