#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from urllib.parse import urlparse

import boto3


def parse_s3_path(s3_path: str):
    """
    Accepts:
      - s3://bucket/prefix
      - bucket/prefix
    Returns: (bucket, prefix)
    """
    s3_path = s3_path.strip()

    if s3_path.startswith("s3://"):
        u = urlparse(s3_path)
        bucket = u.netloc
        prefix = u.path.lstrip("/")
        return bucket, prefix

    # bucket/prefix style
    if "/" not in s3_path:
        raise ValueError("S3パスは 'bucket/prefix' 形式、または 's3://bucket/prefix' 形式で指定してください。")
    bucket, prefix = s3_path.split("/", 1)
    return bucket, prefix


def natural_sort_key(s: str):
    """
    'img2.jpg' < 'img10.jpg' となるように自然ソート用キーを返します。
    """
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def ensure_ffmpeg_exists():
    try:
        subprocess.run(["ffmpeg", "-version"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        raise RuntimeError("ffmpeg が見つかりません。ffmpeg をインストールして PATH を通してください。")


def list_jpg_keys(s3_client, bucket: str, prefix: str):
    """
    prefix 配下の .jpg / .jpeg を再帰的に列挙します。
    """
    paginator = s3_client.get_paginator("list_objects_v2")
    jpg_keys = []

    for page in paginator.paginate(Bucket=bucket, Prefix=prefix.rstrip("/") + "/"):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            lower = key.lower()
            if lower.endswith(".jpg") or lower.endswith(".jpeg"):
                jpg_keys.append(key)

    return jpg_keys


def download_jpgs(s3_client, bucket: str, keys, dst_dir: str):
    """
    keys の順番で dst_dir に連番ファイル名で保存します。
    例: 000001.jpg, 000002.jpg ...
    """
    os.makedirs(dst_dir, exist_ok=True)

    local_files = []
    for i, key in enumerate(keys, start=1):
        ext = ".jpg" if key.lower().endswith(".jpg") else ".jpeg"
        local_name = f"{i:06d}{ext}"
        local_path = os.path.join(dst_dir, local_name)

        s3_client.download_file(bucket, key, local_path)
        local_files.append(local_path)

    return local_files


def write_concat_list(image_files, list_path: str, fps: float):
    """
    concat demuxer 用のリストファイルを作成します。
    画像1枚ごとに duration を設定し、最後に最後の file を再掲します（concat仕様の都合）。
    """
    frame_duration = 1.0 / fps
    with open(list_path, "w", encoding="utf-8") as f:
        for p in image_files:
            # ffmpeg concat list: file 'path'
            # Windows対策でシングルクォート内のエスケープ
            safe = p.replace("'", r"'\''")
            f.write(f"file '{safe}'\n")
            f.write(f"duration {frame_duration}\n")

        if image_files:
            safe_last = image_files[-1].replace("'", r"'\''")
            f.write(f"file '{safe_last}'\n")


def run_ffmpeg_concat(concat_list_path: str, output_path: str, fps: float, overwrite: bool):
    """
    concat demuxer で画像列を読み、H.264(mp4) で書き出します。
    """
    os.makedirs(os.path.dirname(os.path.abspath(output_path)) or ".", exist_ok=True)

    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        concat_list_path,
        "-vsync",
        "vfr",
        "-pix_fmt",
        "yuv420p",
        "-r",
        str(fps),
        "-c:v",
        "libx264",
        "-crf",
        "18",
        "-preset",
        "medium",
        output_path,
    ]

    if overwrite:
        cmd.insert(1, "-y")
    else:
        cmd.insert(1, "-n")

    subprocess.run(cmd, check=True)


def main():
    parser = argparse.ArgumentParser(
        description="S3の指定プレフィックス配下のjpg/jpegをダウンロードし、ffmpegで動画化します。"
    )
    parser.add_argument(
        "s3_dir",
        help="S3のディレクトリ指定。例: research-3d-tracking/ray/test_cg/s1_ext/video または s3://research-3d-tracking/ray/test_cg/s1_ext/video",
    )
    parser.add_argument("-o", "--output", required=True, help="出力動画ファイルパス（例: out.mp4）")
    parser.add_argument("--fps", type=float, default=30.0, help="fps（既定: 30）")
    parser.add_argument("--region", default="ap-northeast-1", help="AWSリージョン（既定: ap-northeast-1）")
    parser.add_argument("--profile", default=None, help="AWSプロファイル名（任意）")
    parser.add_argument("--overwrite", action="store_true", help="同名出力があれば上書きします")
    parser.add_argument(
        "--no-natural-sort",
        action="store_true",
        help="S3キーの自然ソートを無効化します（既定は自然ソート）",
    )

    args = parser.parse_args()

    ensure_ffmpeg_exists()

    bucket, prefix = parse_s3_path(args.s3_dir)

    session_kwargs = {}
    if args.profile:
        session_kwargs["profile_name"] = args.profile
    session = boto3.Session(region_name=args.region, **session_kwargs)
    s3 = session.client("s3")

    jpg_keys = list_jpg_keys(s3, bucket, prefix)
    if not jpg_keys:
        print("指定ディレクトリ配下に jpg/jpeg が見つかりませんでした。", file=sys.stderr)
        sys.exit(2)

    # 並び順：キー末尾（ファイル名）基準の自然ソート（連番を想定）
    if args.no_natural_sort:
        jpg_keys.sort()
    else:
        jpg_keys.sort(key=lambda k: natural_sort_key(os.path.basename(k)))

    with tempfile.TemporaryDirectory(prefix="s3jpg2video_") as tmp:
        img_dir = os.path.join(tmp, "images")
        image_files = download_jpgs(s3, bucket, jpg_keys, img_dir)

        concat_list = os.path.join(tmp, "concat.txt")
        write_concat_list(image_files, concat_list, args.fps)

        run_ffmpeg_concat(concat_list, args.output, args.fps, args.overwrite)

    print(f"完了しました: {args.output}")


if __name__ == "__main__":
    main()