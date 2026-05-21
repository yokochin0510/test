# replay_s3_to_ingress.py
#
# S3 上の
#   {video_prefix}/cam_<cid>/<frame>.jpg
#   {anno_prefix}/cam_<cid>/<frame>.json
# を読み、frame クロックに従って /ingest に POST する。
#
# 方針:
# - global_frame 単位で moving camera を先に送り、その後 static camera を送る
# - global 側の処理完了は待たず、slowdown で再生速度を落とす
# - global_frame_index は S3 上の frame 番号をそのまま使う
# - meta には 0040.json のような json をそのまま渡す
# - フレーム本体は ingress 側で ray.put される

from __future__ import annotations

import argparse
import json
import re
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Sequence

import boto3
import requests


def build_video_index(bucket: str, video_prefix: str) -> dict[int, dict[str, str]]:
    pattern = re.compile(r"^(?P<prefix>.*?/)?cam_(?P<cid>[^/]+)/(?P<frame>\d+)\.jpg$")
    s3 = boto3.client("s3")
    token = None
    out = defaultdict(dict)
    pref = video_prefix.rstrip("/") + "/"

    while True:
        kwargs = {"Bucket": bucket, "Prefix": pref}
        if token:
            kwargs["ContinuationToken"] = token

        resp = s3.list_objects_v2(**kwargs)
        for item in resp.get("Contents", []):
            key = item["Key"]
            m = pattern.match(key)
            if not m:
                continue
            cid = str(m.group("cid"))
            global_frame_index = int(m.group("frame"))
            out[global_frame_index][cid] = key

        if not resp.get("IsTruncated"):
            break
        token = resp.get("NextContinuationToken")

    return dict(out)


def load_bytes_from_s3(s3, bucket: str, key: str) -> bytes:
    obj = s3.get_object(Bucket=bucket, Key=key)
    return obj["Body"].read()


def load_json_from_s3(s3, bucket: str, key: str) -> dict | None:
    try:
        obj = s3.get_object(Bucket=bucket, Key=key)
        return json.loads(obj["Body"].read().decode("utf-8"))
    except Exception:
        return None


def post_frame(
    *,
    session: requests.Session,
    url: str,
    image_bytes: bytes,
    camera_id: str,
    role: str,
    global_frame_index: int,
    fps: int,
    bucket: str,
    meta: dict | None,
    output_dir: str,
    intrinsics: dict,
    detection3d: dict,
    target_class: int,  # ★Co-SIM向けに追加
    timeout_sec: float = 30.0,
) -> requests.Response:
    files = {
        "image": (f"{global_frame_index:04d}.jpg", image_bytes, "image/jpeg"),
    }
    data = {
        "camera_id": str(camera_id),
        "role": role,
        "global_frame_index": str(global_frame_index),
        "frame_name": f"cam_{camera_id}/{global_frame_index:04d}.jpg",
        "fps": str(fps),
        "bucket": bucket,
        "meta": json.dumps(meta or {}, ensure_ascii=False),
        "intrinsics": json.dumps(intrinsics, ensure_ascii=False),
        "detection3d": json.dumps(detection3d, ensure_ascii=False),
        "output_dir": output_dir,
        "target_class": str(target_class),  # ★Co-SIM向けに追加
    }
    return session.post(url, data=data, files=files, timeout=timeout_sec)

# ★Co-SIM向けに追加: 検知結果を Co-SIM 仕様に整形して /detections に POST
def post_to_cosim(recogs: dict | None, cosim_url: str, timeout_sec: float = 1.0) -> None:
    """検知結果を Co-SIM 仕様に整形して /detections に POST する。

    旧 FB 版 track_3d.py の post_detection_to_cosim() を replay 側に移植したもの。
    object_type / object_id は "pedestrian" / "p_0" 固定 (旧版踏襲)。
    """
    if not cosim_url:
        return
    bboxes3d = (recogs or {}).get("bboxes3d", [])
    if not bboxes3d:
        return

    detections = []
    for bbox in bboxes3d:
        det = bbox.get("detection", {})
        track = bbox.get("track", {})
        detections.append({
            "object_type": "pedestrian",
            "object_id": "p_0",
            "detected": True,
            "confidence": det.get("confidence"),
            "source": "proto_demo",
            "track_id": track.get("id"),
            "camera_name": recogs.get("camera_name"),
            "bbox3d": {
                "x": det.get("x"),
                "y": det.get("y"),
                "z": det.get("z"),
                "l": det.get("l"),
                "h": det.get("h"),
                "w": det.get("w"),
                "yaw": det.get("yaw"),
            },
        })

    payload = {"detections": detections}
    try:
        resp = requests.post(cosim_url, json=payload, timeout=timeout_sec)
        print(f"[Co-SIM] posted detections: {len(detections)} status={resp.status_code}", flush=True)
    except Exception as e:
        print(f"[Co-SIM] failed to post detections: {e}", flush=True)


def send_one_frame(
    *,
    target_class: int, # ★Co-SIM向けに追加
    cosim_url: str,    # ★Co-SIM向けに追加
    camera_id: str,
    image_key: str,
    bucket: str,
    anno_prefix: str,
    ingest_url: str,
    fps: int,
    output_dir: str,
    role: str,
    intrinsics: dict,
    detection3d: dict,
    dry_run: bool,
    request_timeout_sec: float,
    global_frame_index: int,
):
    s3 = boto3.client("s3")
    session = requests.Session()
    anno_key = f"{anno_prefix.rstrip('/')}/cam_{camera_id}/{global_frame_index:04d}.json"

    if dry_run:
        print(
            f"[dry-run] cam={camera_id} role={role} "
            f"global_frame={global_frame_index} image={image_key} anno={anno_key}",
            flush=True,
        )
        return {"camera_id": camera_id, "status": "dry-run"}

    try:
        image_bytes = load_bytes_from_s3(s3, bucket, image_key)
    except Exception as e:
        print(
            f"[replay] image load failed cam={camera_id} "
            f"global_frame={global_frame_index}: {e}",
            flush=True,
        )
        return {"camera_id": camera_id, "error": str(e)}

    meta = load_json_from_s3(s3, bucket, anno_key)

    try:
        resp = post_frame(
            session=session,
            url=ingest_url,
            image_bytes=image_bytes,
            camera_id=camera_id,
            role=role,
            global_frame_index=global_frame_index,
            fps=fps,
            bucket=bucket,
            meta=meta,
            output_dir=output_dir,
            intrinsics=intrinsics,
            detection3d=detection3d,
            timeout_sec=request_timeout_sec,
            target_class=target_class, # ★Co-SIM向けに追加
        )
        
        print(
            f"[replay] cam={camera_id} role={role} "
            f"global_frame={global_frame_index} status={resp.status_code}",
            flush=True,
        )
        if resp.status_code >= 300:
            try:
                print(json.dumps(resp.json(), indent=2, ensure_ascii=False), flush=True)
            except Exception:
                print(resp.text, flush=True)
        elif resp.status_code == 202:
            # ★Co-SIM向けに追加: /ingest レスポンスから recogs を取り出して Co-SIM へ転送
            try:
                body = resp.json()
                recogs = body.get("result", {}).get("recogs")
                if recogs:
                    post_to_cosim(recogs, cosim_url=cosim_url)
            except Exception as e:
                print(f"[Co-SIM] response parsing failed: {e}", flush=True)
        return {"camera_id": camera_id, "status": resp.status_code}
    
    except Exception as e:
        print(
            f"[replay] post failed cam={camera_id} "
            f"global_frame={global_frame_index}: {e}",
            flush=True,
        )
        return {"camera_id": camera_id, "error": str(e)}


def replay_by_global_frame(
    *,
    index: dict[int, dict[str, str]],
    replay_cameras: list[str],
    static_cameras: set[str],
    frame_indices: list[int],
    bucket: str,
    anno_prefix: str,
    ingest_url: str,
    fps: int,
    slowdown: float,
    output_dir: str,
    intrinsics: dict,
    detection3d: dict,
    dry_run: bool,
    request_timeout_sec: float,
    max_workers: int,
    target_class: int,  # ★Co-SIM向けに追加
    cosim_url: str,     # ★Co-SIM向けに追加
):
    frame_interval = float(slowdown) / max(1, int(fps))
    start_wall = time.perf_counter()
    first_frame = int(frame_indices[0])

    def ordered_cameras_for_frame(frame: int):
        available = [cid for cid in replay_cameras if cid in index.get(frame, {})]
        moving = [cid for cid in available if cid not in static_cameras]
        static = [cid for cid in available if cid in static_cameras]
        return [(cid, "moving") for cid in moving] + [(cid, "static") for cid in static]

    with ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as pool:
        for frame in frame_indices:
            target_wall = start_wall + (int(frame) - first_frame) * frame_interval
            sleep_sec = target_wall - time.perf_counter()
            if sleep_sec > 0:
                time.sleep(sleep_sec)

            ordered = ordered_cameras_for_frame(frame)
            if not ordered:
                continue

            for role_group in ("moving", "static"):
                futures = []
                for cid, role in ordered:
                    if role != role_group:
                        continue
                    futures.append(
                        pool.submit(
                            send_one_frame,
                            camera_id=cid,
                            image_key=index[frame][cid],
                            bucket=bucket,
                            anno_prefix=anno_prefix,
                            ingest_url=ingest_url,
                            fps=fps,
                            output_dir=output_dir,
                            role=role,
                            intrinsics=intrinsics,
                            detection3d=detection3d,
                            dry_run=dry_run,
                            request_timeout_sec=request_timeout_sec,
                            global_frame_index=frame,
                            target_class=target_class,  # ★Co-SIM向けに追加
                            cosim_url=cosim_url,        # ★Co-SIM向けに追加
                        )
                    )
                for fut in as_completed(futures):
                    fut.result()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bucket", required=True)
    parser.add_argument("--video-prefix", required=True)
    parser.add_argument("--anno-prefix", required=True)
    parser.add_argument("--ingest-url", default="http://ray-cluster-head-svc:8000/ingest")
    parser.add_argument("--fps", type=int, default=5, help="logical source fps")
    parser.add_argument("--slowdown", type=float, default=1.0, help="replay slowdown factor")
    parser.add_argument("--max-workers", type=int, default=16)
    parser.add_argument("--output-dir", default="output/test/")
    parser.add_argument(
        "--static-cameras",
        default="102,105,106,108,109,113,115,116",
        help="comma separated camera ids treated as static",
    )
    parser.add_argument(
        "--only-cameras",
        default="",
        help="comma separated camera ids to replay; empty means all discovered cameras",
    )
    parser.add_argument("--start-frame", type=int, default=None)
    parser.add_argument("--end-frame", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--request-timeout-sec", type=float, default=30.0)
    # Co-SIM向けに追加
    parser.add_argument("--target-class", type=int, default=7,
                        help="検知対象クラス (5=cyclist, 7=pedestrian)")
    parser.add_argument("--cosim-detection-url",
                        default="http://10.10.73.69:8765/detections",
                        help="Co-SIM 検知転送先 URL (空文字で無効化)")    
    return parser


def run(args: argparse.Namespace) -> dict:
    static_cameras = {x.strip() for x in args.static_cameras.split(",") if x.strip()}
    only_cameras = {x.strip() for x in args.only_cameras.split(",") if x.strip()}

    intrinsics = {
        "focal_len_tgt": 1195.347674374848,
        "cx": 640.0,
        "cy": 360.0,
        "img_width": 1280,
        "img_height": 720,
    }
    detection3d = {
        "det_3d_near_z_th": 4.0,
        "det_3d_far_z_th": 100.0,
        "det_3d_score_th": 0.09,
    }

    print(f"[replay] indexing s3://{args.bucket}/{args.video_prefix}", flush=True)
    index = build_video_index(args.bucket, args.video_prefix)

    all_cameras = sorted({cid for frame_map in index.values() for cid in frame_map.keys()})
    replay_cameras = [cid for cid in all_cameras if cid in only_cameras] if only_cameras else all_cameras

    if not replay_cameras:
        print("[replay] no cameras to replay", flush=True)
        return {"ok": False, "reason": "no-cameras"}

    frame_indices = sorted(index.keys())
    if args.start_frame is not None:
        frame_indices = [f for f in frame_indices if f >= args.start_frame]
    if args.end_frame is not None:
        frame_indices = [f for f in frame_indices if f <= args.end_frame]

    if not frame_indices:
        print("[replay] no frames found in requested range", flush=True)
        return {"ok": False, "reason": "no-frames"}

    print(f"[replay] cameras={replay_cameras}", flush=True)
    print(f"[replay] global_frame range={frame_indices[0]}..{frame_indices[-1]}", flush=True)
    print(f"[replay] logical fps={args.fps}", flush=True)
    print(f"[replay] slowdown={args.slowdown}", flush=True)
    print(f"[replay] ingest_url={args.ingest_url}", flush=True)

    replay_by_global_frame(
        index=index,
        replay_cameras=replay_cameras,
        static_cameras=static_cameras,
        frame_indices=frame_indices,
        bucket=args.bucket,
        anno_prefix=args.anno_prefix,
        ingest_url=args.ingest_url,
        fps=args.fps,
        slowdown=args.slowdown,
        output_dir=args.output_dir,
        intrinsics=intrinsics,
        detection3d=detection3d,
        dry_run=args.dry_run,
        request_timeout_sec=args.request_timeout_sec,
        max_workers=args.max_workers,
        target_class=args.target_class,  # ★Co-SIM向けに追加
        cosim_url=args.cosim_detection_url,    # ★Co-SIM向けに追加
    )

    print("[replay] done", flush=True)
    return {
        "ok": True,
        "cameras": replay_cameras,
        "start_frame": frame_indices[0],
        "end_frame": frame_indices[-1],
        "frames": len(frame_indices),
    }


def run_argv(argv: Sequence[str] | None = None) -> dict:
    parser = build_parser()
    args = parser.parse_args(argv)
    return run(args)


def main() -> None:
    run_argv()


if __name__ == "__main__":
    main()
