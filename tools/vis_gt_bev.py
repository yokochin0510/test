#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Iterable, Any

import numpy as np
import matplotlib.pyplot as plt


# ---------------------------
# utils.py 互換の簡易Track
# ---------------------------

@dataclass
class TrackLike:
    track_id: str
    mean: np.ndarray  # mean[0]=x, mean[1]=y, mean[7]=dx_per_frame, mean[8]=dy_per_frame
    age: int
    time_since_update: int = 0

    def is_confirmed(self) -> bool:
        return True

    def to_corners(self, length: float, width: float, yaw: float) -> np.ndarray:
        cx = float(self.mean[0]); cy = float(self.mean[1])
        hl = float(length) / 2.0
        hw = float(width) / 2.0
        pts = np.array([[+hl, +hw], [+hl, -hw], [-hl, -hw], [-hl, +hw]], dtype=np.float32)
        c = math.cos(yaw); s = math.sin(yaw)
        R = np.array([[c, -s], [s, c]], dtype=np.float32)
        rot = pts @ R.T
        rot[:, 0] += cx; rot[:, 1] += cy
        return rot


def _safe_float(x, default=0.0) -> float:
    try:
        return float(x)
    except Exception:
        return float(default)


def _get(d: dict, *keys, default=None):
    for k in keys:
        if isinstance(d, dict) and k in d:
            return d[k]
    return default


# ---------------------------
# bicycle: metadata_classes*.json（複数対応）
# - classes のキーが "Bicycle" で始まるものを全て対象（Bicycle_1 等）
# ---------------------------

def load_classes_frames(path: Path) -> List[dict]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"{path} must be a list of frames")
    return data


def iter_bicycles_in_frame_anykey(frame: dict) -> Iterable[Tuple[str, float, float, float, float, float]]:
    """
    yields: (track_id, x, y, yaw(rot_z), length, width)

    - classesキーが "Bicycle" または "Bicycle_1" のように prefix 形式でも拾う
    - track_id は uuid を基本にしつつ、クラス名も付けて衝突しにくくする
      例: "Bicycle_1:<uuid>"
    """
    classes = frame.get("classes", {})
    if not isinstance(classes, dict):
        return

    for cls_name, items in classes.items():
        if not isinstance(cls_name, str):
            continue
        if not cls_name.startswith("Bicycle"):
            continue
        if not isinstance(items, list):
            continue

        for it in items:
            if not isinstance(it, dict):
                continue
            uuid = it.get("uuid")
            bbox = it.get("3d-bounding-box") or it.get("3d_bounding_box")
            if not uuid or not bbox:
                continue

            tr = bbox.get("transformation", {})
            # metadata_classes.json は world-position を使うことがある（world-location だけだと x,y が 0 扱いになる）
            loc = tr.get("world-location") or tr.get("world-position") or tr.get("world_location") or tr.get("world_position") or {}
            eul = tr.get("world-euler", {})
            x = _safe_float(loc.get("x"))
            y = _safe_float(loc.get("y"))
            yaw = _safe_float(eul.get("rot_z"))
            length = _safe_float(bbox.get("length"), 0.0)
            width  = _safe_float(bbox.get("width"), 0.0)

            track_id = f"{cls_name}:{uuid}"
            yield track_id, x, y, yaw, length, width


# ---------------------------
# car/camera 共通レコード
# ---------------------------

@dataclass
class PoseRec:
    name: str
    frame_number: int
    timestamp: float
    x: float
    y: float
    yaw: float
    kind: str   # "car" or "camera"


def index_pose_by_frame(records: List[PoseRec]) -> Dict[int, List[PoseRec]]:
    by: Dict[int, List[PoseRec]] = {}
    for r in records:
        by.setdefault(r.frame_number, []).append(r)
    return by


def _parse_pose_fields(r: dict) -> Tuple[float, float, float]:
    wp = _get(r, "world-position", "world_position", default={}) or {}
    we = _get(r, "world-euler", "world_euler", default={}) or {}

    x = _safe_float(_get(wp, "x", default=0.0))
    y = _safe_float(_get(wp, "y", default=0.0))
    yaw = _safe_float(_get(we, "rot-z", "rot_z", "rotZ", default=0.0))
    return x, y, yaw

def expand_paths(csv: str) -> List[Path]:
    """
    comma-separated の各トークンを Path/glob として展開して返す。
    例: "a.json,dir/metadata_classes*.json"
    """
    out: List[Path] = []
    for token in [t.strip() for t in csv.split(",") if t.strip()]:
        p = Path(token)
        # glob（* ? []）を含む場合は展開
        if any(ch in token for ch in ["*", "?", "["]):
            matches = sorted(Path().glob(token))
            out.extend(matches)
        else:
            out.append(p)
    return out


def debug_classes_file(path: Path, frames: List[dict], max_frames: int = 3) -> None:
    print(f"[classes] file={path} frames={len(frames)}")
    for i, fr in enumerate(frames[:max_frames]):
        fn = fr.get("frame_number", None)
        classes = fr.get("classes", {})
        keys = list(classes.keys()) if isinstance(classes, dict) else []
        bicycle_keys = [k for k in keys if isinstance(k, str) and k.startswith("Bicycle")]
        # bicycle_* の総件数
        n_bi = 0
        if isinstance(classes, dict):
            for k in bicycle_keys:
                v = classes.get(k, [])
                if isinstance(v, list):
                    n_bi += len(v)
        print(f"  frame[{i}] frame_number={fn} class_keys={keys[:10]} bicycle_keys={bicycle_keys} bicycle_items={n_bi}")


# ---------------------------
# car: metadata_camera_car_*.json（レコード配列）
# ---------------------------

def load_car_records(path: Path) -> List[PoseRec]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"{path} must be a list (car records)")

    out: List[PoseRec] = []
    for r in data:
        if not isinstance(r, dict):
            continue
        name = str(_get(r, "name", "vehicle_id", "id", default=path.stem))
        fn = int(_get(r, "frame_number", "frame", default=0))
        ts = _safe_float(_get(r, "timestamp", "time", default=fn))
        x, y, yaw = _parse_pose_fields(r)
        out.append(PoseRec(name=name, frame_number=fn, timestamp=ts, x=x, y=y, yaw=yaw, kind="car"))
    return out


# ---------------------------
# camera: metadata_camera_cam_*.json（新形式：2パターンに両対応）
# ---------------------------

def load_camera_records_cam_format(path: Path) -> List[PoseRec]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"{path} must be a list (camera data)")

    out: List[PoseRec] = []
    is_frame_list = any(isinstance(it, dict) and ("cameras" in it or "camera" in it) for it in data)

    if is_frame_list:
        # パターンB: フレーム配列
        for fr in data:
            if not isinstance(fr, dict):
                continue
            fn = int(_get(fr, "frame_number", "frame", default=0))
            ts = _safe_float(_get(fr, "timestamp", "time", default=fn))

            cams = _get(fr, "cameras", "camera", default=[])
            if isinstance(cams, dict):
                tmp = []
                for k, v in cams.items():
                    if isinstance(v, dict):
                        vv = dict(v)
                        vv.setdefault("name", str(k))
                        tmp.append(vv)
                cams = tmp

            if not isinstance(cams, list):
                continue

            for c in cams:
                if not isinstance(c, dict):
                    continue
                name = str(_get(c, "name", "camera_id", "id", default="camera"))
                x, y, yaw = _parse_pose_fields(c)
                out.append(PoseRec(name=name, frame_number=fn, timestamp=ts, x=x, y=y, yaw=yaw, kind="camera"))
    else:
        # パターンA: レコード配列
        for r in data:
            if not isinstance(r, dict):
                continue
            name = str(_get(r, "name", "camera_id", "id", default=path.stem))
            fn = int(_get(r, "frame_number", "frame", default=0))
            ts = _safe_float(_get(r, "timestamp", "time", default=fn))
            x, y, yaw = _parse_pose_fields(r)
            out.append(PoseRec(name=name, frame_number=fn, timestamp=ts, x=x, y=y, yaw=yaw, kind="camera"))

    return out


# ---------------------------
# 描画
# ---------------------------

def draw_arrow(
    ax,
    x: float,
    y: float,
    dx: float,
    dy: float,
    *,
    color: str = "blue",
    lw: float = 0.5,
):
    """
    Lightweight arrow drawing to replace matplotlib.quiver (much faster).
    Uses annotate, which does not trigger expensive autolim/dataLim updates like quiver does.
    """
    # dx,dy が極小だとヘッドだけがちらつくので、ほぼゼロは描かない
    if (dx * dx + dy * dy) < 1e-12:
        return
    ax.annotate(
        "",
        xy=(x + dx, y + dy),
        xytext=(x, y),
        arrowprops=dict(
            arrowstyle="-|>",
            lw=lw,
            color=color,
            shrinkA=0,
            shrinkB=0,
            mutation_scale=8,  # 見た目の矢印ヘッドサイズ
        ),
    )

def draw_triangle(ax, x: float, y: float, yaw: float, size: float, **kwargs):
    fx = math.cos(yaw); fy = math.sin(yaw)
    lx = math.cos(yaw + math.pi / 2); ly = math.sin(yaw + math.pi / 2)

    tip = np.array([x + fx * size, y + fy * size])
    base1 = np.array([x - fx * size * 0.6 + lx * size * 0.6, y - fy * size * 0.6 + ly * size * 0.6])
    base2 = np.array([x - fx * size * 0.6 - lx * size * 0.6, y - fy * size * 0.6 - ly * size * 0.6])
    pts = np.stack([tip, base1, base2], axis=0)
    ax.add_patch(plt.Polygon(pts, fill=False, **kwargs))


def draw_bev_frame(
    out_png: Path,
    *,
    bicycles: List[Tuple[TrackLike, float, float, float]],  # (trk, length, width, yaw)
    poses: List[TrackLike],                                  # car/camera
    pose_yaws: Dict[str, float],
    pose_kind: Dict[str, str],
    fps_for_vis: float,
    show_speed_after_frames: int,
    xlim: Tuple[float, float],
    ylim: Tuple[float, float],
    title: str,
    camera_size: float,
    car_marker_size: float,
):
    fig, ax = plt.subplots()
    ax.set_aspect("equal")
    ax.set_xlim([xlim[0], xlim[1]])
    ax.set_ylim([ylim[0], ylim[1]])
    ax.set_title(title)

    # bicycle bbox（赤）＋速度矢印（青）：utils互換（Δ/frm を fps 換算）
    for trk, length, width, yaw in bicycles:
        corners = trk.to_corners(length=length, width=width, yaw=yaw)
        ax.add_patch(plt.Polygon(corners[:, [0, 1]], fill=False, linestyle="solid", edgecolor="red"))
        x = float(trk.mean[0]); y = float(trk.mean[1])
        ax.text(x, y - 0.05, trk.track_id, ha="left", va="bottom", fontsize=8)

        if trk.age > show_speed_after_frames:
            dx = float(trk.mean[7]); dy = float(trk.mean[8])
            speed_mps = math.sqrt(dx * dx + dy * dy) * fps_for_vis
            draw_arrow(
                ax, x, y,
                dx * fps_for_vis * 5.0,
                dy * fps_for_vis * 5.0,
                color="blue",
                lw=0.5,
            )
            ax.text(x, y - 0.05, f"{speed_mps * 3.6:.1f}", ha="left", va="top", fontsize=8)

    # car/camera
    for trk in poses:
        tid = trk.track_id
        x = float(trk.mean[0]); y = float(trk.mean[1])
        yaw = float(pose_yaws.get(tid, 0.0))
        kind = pose_kind.get(tid, "car")

        if kind == "camera":
            draw_triangle(ax, x, y, yaw, camera_size, linestyle="solid", edgecolor="black")
            ax.text(x, y, tid, fontsize=7)
        else:
            ax.plot([x], [y], marker="o", markersize=car_marker_size, linestyle="none")
            # heading（見た目用）
            draw_arrow(
                ax, x, y,
                math.cos(yaw) * camera_size * 2.0,
                math.sin(yaw) * camera_size * 2.0,
                color="black",
                lw=0.5,
            )
            ax.text(x, y, tid, fontsize=7)

        if trk.age > show_speed_after_frames:
            dx = float(trk.mean[7]); dy = float(trk.mean[8])
            draw_arrow(
                ax, x, y,
                dx * fps_for_vis * 5.0,
                dy * fps_for_vis * 5.0,
                color="blue",
                lw=0.5,
            )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------
# メイン
# ---------------------------

def main():
    ap = argparse.ArgumentParser()

    # ここが変更点：bicycle（metadata_classes）を複数受け入れる
    ap.add_argument("--classes_jsons", type=str, required=True,
                    help="comma-separated metadata_classes*.json (Bicycle/Bicycle_1... are used)")
    ap.add_argument("--car_jsons", type=str, default="",
                    help="comma-separated metadata_camera_car_*.json (cars)")
    ap.add_argument("--camera_jsons", type=str, default="",
                    help="comma-separated metadata_camera_cam_*.json (cameras)")

    ap.add_argument("--outdir", type=str, default="gt_vis_out")
    ap.add_argument("--fps_vis", type=float, default=10.0, help="vis換算用fps")
    ap.add_argument("--speed_after_sec", type=float, default=1.0)

    ap.add_argument("--x_min", type=float, default=-50.0)
    ap.add_argument("--x_max", type=float, default=300.0)
    ap.add_argument("--y_min", type=float, default=-50.0)
    ap.add_argument("--y_max", type=float, default=300.0)

    ap.add_argument("--camera_size", type=float, default=1.5)
    ap.add_argument("--car_marker_size", type=float, default=4.0)

    ap.add_argument("--make_mp4", action="store_true")
    ap.add_argument("--mp4_name", type=str, default="gt_bev.mp4")
    args = ap.parse_args()

    classes_files = [p.strip() for p in args.classes_jsons.split(",") if p.strip()]
    car_files = [p.strip() for p in args.car_jsons.split(",") if p.strip()]
    cam_files = [p.strip() for p in args.camera_jsons.split(",") if p.strip()]

    # car/camera を読み込み
    car_recs: List[PoseRec] = []
    for fp in car_files:
        car_recs.extend(load_car_records(Path(fp)))

    cam_recs: List[PoseRec] = []
    for fp in cam_files:
        cam_recs.extend(load_camera_records_cam_format(Path(fp)))

    by_frame_car = index_pose_by_frame(car_recs)
    by_frame_cam = index_pose_by_frame(cam_recs)

    # classes（複数）を読み込み、frame_number -> [frame_dicts...] に束ねる
    classes_paths = expand_paths(args.classes_jsons)
    if not classes_paths:
        raise FileNotFoundError(f"--classes_jsons resolved to 0 files: {args.classes_jsons}")

    # 存在確認
    missing = [p for p in classes_paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"--classes_jsons has missing files: {missing}")

    classes_by_fn: Dict[int, List[dict]] = {}
    total_bicycle_items = 0

    for p in classes_paths:
        frames = load_classes_frames(p)
        debug_classes_file(p, frames, max_frames=3)

        for fr in frames:
            fn = int(fr.get("frame_number", 0))
            classes_by_fn.setdefault(fn, []).append(fr)

            # bicycle系件数も集計（キーが無い/違うの判断用）
            classes = fr.get("classes", {})
            if isinstance(classes, dict):
                for k, v in classes.items():
                    if isinstance(k, str) and k.startswith("Bicycle") and isinstance(v, list):
                        total_bicycle_items += len(v)

    print(f"[classes] resolved_files={len(classes_paths)} frames_with_any_fn={len(classes_by_fn)} total_bicycle_items={total_bicycle_items}")

    if total_bicycle_items == 0:
        print("[WARN] bicycle items are 0. Check class key names in JSON (not starting with 'Bicycle') or input files.")

    # frame番号の集合
    frame_numbers = set(classes_by_fn.keys())
    frame_numbers.update(by_frame_car.keys())
    frame_numbers.update(by_frame_cam.keys())
    frame_numbers = sorted(frame_numbers)

    # bicycle: track_idごと（bicycle_1:<uuid> など）にΔ/frm
    prev_bi: Dict[str, Tuple[float, float]] = {}
    age_bi: Dict[str, int] = {}

    # car/cam: nameごとにΔ/frm
    prev_pose: Dict[str, Tuple[float, float]] = {}
    age_pose: Dict[str, int] = {}
    yaw_pose: Dict[str, float] = {}
    kind_pose: Dict[str, str] = {}

    fps_vis = float(args.fps_vis)
    show_speed_after_frames = max(1, int(round(float(args.speed_after_sec) * fps_vis)))

    outdir = Path(args.outdir)
    for fn in frame_numbers:
        # ----- bicycle（classes複数を合算） -----
        bicycles_to_draw: List[Tuple[TrackLike, float, float, float]] = []

        for fr in classes_by_fn.get(fn, []):
            for tid, x, y, yaw, length, width in iter_bicycles_in_frame_anykey(fr):
                age_bi[tid] = age_bi.get(tid, 0) + 1
                dx, dy = 0.0, 0.0
                if tid in prev_bi:
                    px, py = prev_bi[tid]
                    dx = x - px
                    dy = y - py
                prev_bi[tid] = (x, y)

                mean = np.zeros(10, dtype=np.float32)
                mean[0] = x; mean[1] = y
                mean[7] = dx; mean[8] = dy

                bicycles_to_draw.append((TrackLike(track_id=tid, mean=mean, age=age_bi[tid]), length, width, yaw))

        # ----- car/camera poses -----
        poses_to_draw: List[TrackLike] = []
        for rec in (by_frame_car.get(fn, []) + by_frame_cam.get(fn, [])):
            tid = rec.name
            age_pose[tid] = age_pose.get(tid, 0) + 1

            dx, dy = 0.0, 0.0
            if tid in prev_pose:
                px, py = prev_pose[tid]
                dx = rec.x - px
                dy = rec.y - py
            prev_pose[tid] = (rec.x, rec.y)

            yaw_pose[tid] = rec.yaw
            kind_pose[tid] = rec.kind

            mean = np.zeros(10, dtype=np.float32)
            mean[0] = rec.x; mean[1] = rec.y
            mean[7] = dx; mean[8] = dy

            poses_to_draw.append(TrackLike(track_id=tid, mean=mean, age=age_pose[tid]))

        out_png = outdir / f"frame_{fn:06d}.png"
        title = f"BEV frame={fn}"

        draw_bev_frame(
            out_png,
            bicycles=bicycles_to_draw,
            poses=poses_to_draw,
            pose_yaws=yaw_pose,
            pose_kind=kind_pose,
            fps_for_vis=fps_vis,
            show_speed_after_frames=show_speed_after_frames,
            xlim=(args.x_min, args.x.x_max) if False else (args.x_min, args.x_max),  # safety: keep simple
            ylim=(args.y_min, args.y_max),
            title=title,
            camera_size=float(args.camera_size),
            car_marker_size=float(args.car_marker_size),
        )

    print(f"[OK] wrote PNG frames to: {outdir}")

    if args.make_mp4:
        mp4_path = outdir / args.mp4_name
        cmd = (
            f'ffmpeg -y -r {fps_vis} '
            f'-pattern_type glob -i "{outdir}/frame_*.png" '
            f'-vf "pad=ceil(iw/2)*2:ceil(ih/2)*2:0:0" '
            f'-c:v libx264 -pix_fmt yuv420p "{mp4_path}"'
        )
        print("[ffmpeg]", cmd)
        import os
        rc = os.system(cmd)
        if rc == 0:
            print(f"[OK] wrote mp4 to: {mp4_path}")
        else:
            print("[WARN] ffmpeg failed (is ffmpeg installed?)")


if __name__ == "__main__":
    main()
