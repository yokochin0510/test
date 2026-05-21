#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import statistics
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple
from urllib.parse import urlparse

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError


DUMMY_CLASSES: Dict[str, List[dict]] = {
    "Car": [],
    "Cyclist": [],
    "Pedestrian": [],
}

_thread_local = threading.local()


def log(msg: str) -> None:
    print(msg, flush=True)


def parse_s3_path(s3_path: str) -> Tuple[str, str]:
    s3_path = s3_path.strip()
    if s3_path.startswith("s3://"):
        u = urlparse(s3_path)
        return u.netloc, u.path.lstrip("/")
    if "/" not in s3_path:
        raise ValueError("S3パス形式が不正です。例: s3://bucket/prefix または bucket/prefix")
    return s3_path.split("/", 1)


def convert_one_record_to_old(rec: Dict[str, Any]) -> Dict[str, Any]:
    wp = rec.get("world-position", {})
    we = rec.get("world-euler", {})

    def scale(v):
        return v / 100 if isinstance(v, (int, float)) else v

    return {
        "camera": {
            "world-position": {"x": wp.get("x"), "y": wp.get("y"), "z": wp.get("z")},
            #"world-position": {
            #    "x": scale(wp.get("x")),
            #    "y": scale(wp.get("y")),
            #    "z": scale(wp.get("z")),
            #},
            "world-euler": {
                "rot_x": we.get("rot_x"),
                "rot_y": we.get("rot_y"),
                "rot_z": we.get("rot_z"),
            },
        },
        "classes": DUMMY_CLASSES,
    }


def normalize_record(raw: Dict[str, Any]) -> Dict[str, Any]:
    rec = dict(raw)

    if "sumo_time" not in rec:
        for key in ("timestamp", "time", "sim_time", "frame_time"):
            if key in rec:
                rec["sumo_time"] = rec[key]
                break

    if "world-position" not in rec:
        for pos_key in ("camera_position", "position", "worldPosition", "world_position"):
            pos = rec.get(pos_key)
            if isinstance(pos, dict):
                rec["world-position"] = {
                    "x": pos.get("x"),
                    "y": pos.get("y"),
                    "z": pos.get("z"),
                }
                break

    if "world-euler" not in rec:
        for rot_key in ("camera_rotation", "rotation", "worldEuler", "world_euler"):
            rot = rec.get(rot_key)
            if isinstance(rot, dict):
                rec["world-euler"] = {
                    "rot_x": rot.get("rot_x", rot.get("x")),
                    "rot_y": rot.get("rot_y", rot.get("y")),
                    "rot_z": rot.get("rot_z", rot.get("z")),
                }
                break

    return rec


def extract_records_from_payload(payload: Any) -> List[Dict[str, Any]]:
    if isinstance(payload, list):
        return [normalize_record(r) for r in payload if isinstance(r, dict)]

    if not isinstance(payload, dict):
        raise ValueError("JSONのトップレベルは配列またはオブジェクトである必要があります。")

    candidate_keys = [
        "records",
        "frames",
        "data",
        "items",
        "annotations",
        "camera_poses",
    ]
    for key in candidate_keys:
        value = payload.get(key)
        if isinstance(value, list):
            return [normalize_record(r) for r in value if isinstance(r, dict)]

    # metadata_camera_cam_1.json のように frame ごとの dict を持つ形式も許容
    # 例: {"0": {...}, "1": {...}} / {"frame_0001": {...}, ...}
    dict_values = [v for v in payload.values() if isinstance(v, dict)]
    if dict_values:
        records = [normalize_record(v) for v in dict_values]
        if any(
            ("sumo_time" in r) or ("world-position" in r) or ("world-euler" in r)
            for r in records
        ):
            return records

    # 単一レコードをそのまま持つ形式も許容
    maybe_single = normalize_record(payload)
    if any(k in maybe_single for k in ("sumo_time", "world-position", "world-euler")):
        return [maybe_single]

    raise ValueError(
        "対応していないJSON形式です。配列、records/frames/data配下の配列、"
        "またはフレームごとのdict形式を想定しています。"
    )


def infer_dt_from_sumo_time(records: List[Dict[str, Any]]) -> float:
    ts = []
    for r in records:
        if isinstance(r, dict) and r.get("sumo_time") is not None:
            ts.append(float(r["sumo_time"]))
    ts = sorted(set(ts))
    if len(ts) < 2:
        raise ValueError("sumo_time が十分にありません（2点以上必要です）。")
    diffs = [b - a for a, b in zip(ts, ts[1:]) if (b - a) > 0]
    if not diffs:
        raise ValueError("sumo_time の差分が取れませんでした。")
    dt = statistics.median(diffs)
    if dt <= 0 or dt > 10:
        raise ValueError(f"推定した dt={dt} が不正に見えます。")
    return dt


def sumo_time_to_old_frame(sumo_time: float, dt: float) -> int:
    return int(round(sumo_time / dt)) - 1


def extract_camera_name_from_filename(path: Path) -> str:
    name = path.name
    patterns = [
        (r"fixed\.cam(\d+)\.json", lambda m: f"cam_{int(m.group(1)) + 100}"),
        (r"vehicle\.car_(\d+)\.json", lambda m: f"cam_{int(m.group(1))}"),
        (r"metadata_camera_(cam_\d+)\.json", lambda m: m.group(1)),
        (r"metadata_(cam_\d+)\.json", lambda m: m.group(1)),
        (r"camera_(cam_\d+)\.json", lambda m: m.group(1)),
        (r"(cam_\d+)\.json", lambda m: m.group(1)),
    ]
    for pattern, formatter in patterns:
        m = re.match(pattern, name)
        if m:
            return formatter(m)
    return path.stem


def s3_key_join(prefix: str, *parts: str) -> str:
    elems = [prefix.strip("/")] if prefix else []
    elems += [p.strip("/") for p in parts if p]
    return "/".join([e for e in elems if e])


def get_s3_client(region: str, profile: Optional[str]):
    key = (region, profile)
    existing = getattr(_thread_local, "s3_key", None)
    if existing == key and hasattr(_thread_local, "s3"):
        return _thread_local.s3

    session = (
        boto3.Session(region_name=region, profile_name=profile)
        if profile else boto3.Session(region_name=region)
    )
    config = Config(
        retries={"max_attempts": 10, "mode": "standard"},
        max_pool_connections=64,
    )
    _thread_local.s3 = session.client("s3", config=config)
    _thread_local.s3_key = key
    return _thread_local.s3


def s3_object_exists(s3, bucket: str, key: str) -> bool:
    try:
        s3.head_object(Bucket=bucket, Key=key)
        return True
    except ClientError as e:
        code = e.response.get("Error", {}).get("Code")
        if code in {"404", "NoSuchKey", "NotFound"}:
            return False
        raise


def upload_json_to_s3(
    s3,
    bucket: str,
    key: str,
    payload: Dict[str, Any],
    overwrite: bool = False,
) -> str:
    if not overwrite and s3_object_exists(s3, bucket, key):
        return "skipped"

    body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    s3.put_object(
        Bucket=bucket,
        Key=key,
        Body=body,
        ContentType="application/json",
    )
    return "uploaded"


def build_tasks(
    data: List[Dict[str, Any]],
    dt: float,
    cam_name: str,
    prefix: str,
    subdir_by_name: bool,
    reverse_records: bool,
) -> List[Tuple[int, str, Dict[str, Any]]]:
    records = list(reversed(data)) if reverse_records else list(data)
    tasks = []
    for rec in records:
        if not isinstance(rec, dict):
            continue
        st = rec.get("sumo_time")
        if st is None:
            continue
        old_frame = sumo_time_to_old_frame(float(st), dt)
        if not (0 <= old_frame <= 9999):
            continue

        key = (
            s3_key_join(prefix, cam_name, f"{old_frame:04d}.json")
            if subdir_by_name
            else s3_key_join(prefix, f"{old_frame:04d}.json")
        )
        tasks.append((old_frame, key, convert_one_record_to_old(rec)))
    return tasks


def upload_one_task(
    task: Tuple[int, str, Dict[str, Any]],
    bucket: str,
    region: str,
    profile: Optional[str],
    overwrite: bool,
) -> Tuple[str, int]:
    old_frame, key, payload = task
    s3 = get_s3_client(region, profile)
    status = upload_json_to_s3(
        s3=s3,
        bucket=bucket,
        key=key,
        payload=payload,
        overwrite=overwrite,
    )
    return status, old_frame


def iter_metadata_files(input_dir: Path) -> List[Path]:
    patterns = [
        "fixed.cam*.json",
        "vehicle.car_*.json",
        "metadata_camera_cam_*.json",
        "metadata_cam_*.json",
        "camera_cam_*.json",
        "cam_*.json",
    ]
    files: List[Path] = []
    seen = set()
    for pattern in patterns:
        for path in sorted(input_dir.glob(pattern)):
            if path not in seen:
                files.append(path)
                seen.add(path)
    return files


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("input_dir")
    p.add_argument("s3_dir")
    p.add_argument("--subdir-by-name", action="store_true")
    p.add_argument("--dt", type=float, default=None)
    p.add_argument("--region", default="ap-northeast-1")
    p.add_argument("--profile")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--progress-every", type=int, default=200)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--reverse-files", action="store_true")
    p.add_argument("--reverse-records", action="store_true")
    args = p.parse_args()

    input_dir = Path(args.input_dir)
    bucket, prefix = parse_s3_path(args.s3_dir)

    log(f"[START] input_dir={input_dir}")
    log(f"[S3] bucket={bucket}, prefix={prefix}")
    log(f"[CONF] workers={args.workers}, reverse_files={args.reverse_files}, reverse_records={args.reverse_records}")

    meta_files = iter_metadata_files(input_dir)
    if not meta_files:
        raise ValueError(
            f"{input_dir} に fixed.cam*.json / vehicle.car_*.json / metadata_camera_cam_*.json が見つかりません"
        )
    if args.reverse_files:
        meta_files = list(reversed(meta_files))

    if not args.overwrite:
        log("[WARN] --overwrite なしだと head_object が入るため遅くなりやすいです")

    total_uploaded = 0
    total_skipped = 0
    total_errors = 0
    overall_start = time.time()

    for file_idx, meta_path in enumerate(meta_files, 1):
        file_start = time.time()
        log(f"[READ] ({file_idx}/{len(meta_files)}) {meta_path}")

        with meta_path.open("r", encoding="utf-8") as f:
            raw_data = json.load(f)
        data = extract_records_from_payload(raw_data)

        cam_name = extract_camera_name_from_filename(meta_path)
        dt = args.dt if args.dt is not None else infer_dt_from_sumo_time(data)
        tasks = build_tasks(
            data=data,
            dt=dt,
            cam_name=cam_name,
            prefix=prefix,
            subdir_by_name=args.subdir_by_name,
            reverse_records=args.reverse_records,
        )

        log(f"[FILE] records={len(data)}, upload_targets={len(tasks)}, dt={dt}, cam_name={cam_name}")

        uploaded = 0
        skipped = 0
        errors = 0
        min_f = min((t[0] for t in tasks), default=None)
        max_f = max((t[0] for t in tasks), default=None)

        if not tasks:
            log(f"[OK] {meta_path.name} -> no valid records")
            continue

        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futures = [
                ex.submit(
                    upload_one_task,
                    task,
                    bucket,
                    args.region,
                    args.profile,
                    args.overwrite,
                )
                for task in tasks
            ]

            for done, fut in enumerate(as_completed(futures), 1):
                try:
                    status, _old_frame = fut.result()
                    if status == "uploaded":
                        uploaded += 1
                        total_uploaded += 1
                    else:
                        skipped += 1
                        total_skipped += 1
                except Exception as e:
                    errors += 1
                    total_errors += 1
                    log(f"[ERROR] {meta_path.name}: {e}")

                if done % args.progress_every == 0 or done == len(futures):
                    elapsed = time.time() - file_start
                    log(
                        f"[PROGRESS] {meta_path.name}: done={done}/{len(futures)}, "
                        f"uploaded={uploaded}, skipped={skipped}, errors={errors}, elapsed={elapsed:.1f}s"
                    )

        file_elapsed = time.time() - file_start
        log(
            f"[OK] {meta_path.name} -> s3://{bucket}/{prefix} "
            f"(range={min_f}..{max_f}, name={cam_name}, uploaded={uploaded}, "
            f"skipped={skipped}, errors={errors}, elapsed={file_elapsed:.1f}s)"
        )

    total_elapsed = time.time() - overall_start
    log(
        f"[DONE] total_uploaded={total_uploaded}, total_skipped={total_skipped}, "
        f"total_errors={total_errors}, elapsed={total_elapsed:.1f}s"
    )


if __name__ == "__main__":
    main()
