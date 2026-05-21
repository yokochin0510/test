#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.parse import urlparse

import boto3


def log(msg):
    print(msg, flush=True)


def parse_s3_path(s3_path: str):
    s3_path = s3_path.strip()

    if s3_path.startswith("s3://"):
        u = urlparse(s3_path)
        return u.netloc, u.path.lstrip("/")

    if "/" not in s3_path:
        raise ValueError("S3パス形式が不正です")
    return s3_path.split("/", 1)


def ensure_ffmpeg_exists():
    log("[INIT] ffmpeg 確認中...")
    try:
        subprocess.run(["ffmpeg", "-version"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        raise RuntimeError("ffmpeg が見つかりません")
    log("[INIT] ffmpeg OK")


def infer_dt_from_sumo_time(records):
    log("[META] dt 推定中...")
    ts = [float(r["sumo_time"]) for r in records if isinstance(r, dict) and r.get("sumo_time") is not None]
    ts = sorted(set(ts))
    diffs = [b - a for a, b in zip(ts, ts[1:]) if (b - a) > 0]
    dt = statistics.median(diffs)
    log(f"[META] dt={dt}")
    return dt


def calc_start_number(metadata_json, dt):
    log(f"[META] 読み込み: {metadata_json}")
    with open(metadata_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    actual_dt = dt if dt is not None else infer_dt_from_sumo_time(data)

    first = next(float(r["sumo_time"]) for r in data if r.get("sumo_time") is not None)
    start = int(round(first / actual_dt)) - 1
    start = max(start, 0)

    log(f"[META] first_sumo_time={first} → start_number={start}")
    return start


def upload_files_to_s3(s3, bucket, prefix, files, overwrite):
    log(f"[UPLOAD] 開始: {len(files)} files → s3://{bucket}/{prefix}")
    uploaded = 0

    for i, f in enumerate(files, 1):
        key = f"{prefix.rstrip('/')}/{os.path.basename(f)}" if prefix else os.path.basename(f)

        if not overwrite:
            try:
                s3.head_object(Bucket=bucket, Key=key)
                continue
            except:
                pass

        s3.upload_file(f, bucket, key)
        uploaded += 1

        if i % 50 == 0 or i == len(files):
            log(f"[UPLOAD] {i}/{len(files)}")

    log(f"[UPLOAD] 完了: {uploaded} uploaded")
    return uploaded


def extract_frames(input_mp4, out_dir, ext, fps, quality, start_number):
    log(f"[FFMPEG] フレーム抽出開始: {input_mp4}")
    log(f"[FFMPEG] start_number={start_number}, ext={ext}, fps={fps}")

    os.makedirs(out_dir, exist_ok=True)
    pattern = os.path.join(out_dir, f"%04d.{ext}")

    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", input_mp4]

    if fps:
        cmd += ["-vf", f"fps={fps}"]

    if ext in {"jpg", "jpeg"}:
        cmd += ["-q:v", str(quality)]

    cmd += ["-start_number", str(start_number), pattern]

    log("[FFMPEG] 実行中...")
    subprocess.run(cmd, check=True)

    files = sorted(str(p) for p in Path(out_dir).glob(f"*.{ext}"))
    log(f"[FFMPEG] 完了: {len(files)} frames")

    return files


def main():
    p = argparse.ArgumentParser()
    p.add_argument("input_mp4")
    p.add_argument("s3_dir")
    p.add_argument("--metadata-json")
    p.add_argument("--dt", type=float)
    p.add_argument("--fps", type=float)
    p.add_argument("--region", default="ap-northeast-1")
    p.add_argument("--profile")
    p.add_argument("--overwrite", action="store_true")

    args = p.parse_args()

    log("[START] 処理開始")

    ensure_ffmpeg_exists()

    bucket, prefix = parse_s3_path(args.s3_dir)
    log(f"[S3] bucket={bucket}, prefix={prefix}")

    start_number = 0

    if args.metadata_json:
        start_number = calc_start_number(args.metadata_json, args.dt)
    else:
        log("[META] metadata 未指定 → start_number=0")

    session = boto3.Session(region_name=args.region, profile_name=args.profile) if args.profile else boto3.Session(region_name=args.region)
    s3 = session.client("s3")

    with tempfile.TemporaryDirectory() as tmp:
        log(f"[TMP] 作業ディレクトリ: {tmp}")

        files = extract_frames(args.input_mp4, tmp, "jpg", args.fps, 2, start_number)

        if not files:
            log("[ERROR] フレームが生成されませんでした")
            sys.exit(3)

        upload_files_to_s3(s3, bucket, prefix, files, args.overwrite)

    log("[DONE] すべて完了")


if __name__ == "__main__":
    main()
