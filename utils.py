import os
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import ray
from typing import Optional, List, Dict, Any
import sys
import numpy as np
import importlib
import io
import re


@ray.remote
class ArtifactExporter:
    def __init__(self, output_path, x_min=-20, x_max=80, y_min=-50, y_max=50):
        self.x_min = x_min
        self.x_max = x_max
        self.y_min = y_min
        self.y_max = y_max
        self.output_path = output_path
        self.bucket_name = "traffic-sim"

        current_directory = os.getcwd()
        sys.path.append(current_directory)
        sys.path.append("/opt/tritonserver/track_3d")

        self.boto3 = importlib.import_module("boto3")
        self.s3 = self.boto3.client("s3")

    def _cam_label(self, cam_id):
        if cam_id is None:
            return None
        s = str(cam_id)
        m = re.search(r"(\d+)$", s)
        return m.group(1) if m else s

    def _camera_poses_from_discovery(self):
        try:
            disc = ray.get_actor("AgentDiscovery")
        except Exception:
            return []

        try:
            actors = ray.get(disc.get_actors.remote())  # type: ignore[attr-defined]
            items = [(aid, float(xy[0]), float(xy[1])) for aid, xy in (actors or {}).items()]
        except Exception:
            try:
                pos = ray.get(disc.get_positions.remote())
                items = [(aid, float(x), float(y)) for (aid, x, y) in (pos or [])]
            except Exception:
                return []

        out = []
        for aid, x, y in items:
            raw_id = aid
            cam_id = aid
            if isinstance(aid, str) and ":" in aid:
                cam_id = aid.split(":", 1)[1]
            out.append({"actor_id": raw_id, "cam_id": cam_id, "x": x, "y": y})
        return out

    def vis(self, tracks, timestamp, camera_poses=None, *, target_neighbors: Optional[List[Dict[str, Any]]] = None):
        print(f"[Exporter] vis timestamp={timestamp} save_to={self.output_path}")

        fig, ax = plt.subplots()
        ax.set_aspect("equal")
        ax.set_xlim([self.x_min, self.x_max])
        ax.set_ylim([self.y_min, self.y_max])

        ax.text(
            0.01,
            0.99,
            f"frame={int(timestamp)}",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=10,
            zorder=100,
            bbox={
                "facecolor": "white",
                "alpha": 0.7,
                "edgecolor": "none",
                "pad": 2,
            },
        )

        outline = [pe.withStroke(linewidth=2, foreground="white")]

        if camera_poses is None:
            camera_poses = self._camera_poses_from_discovery()

        # カメラ位置
        for p in (camera_poses or []):
            try:
                cx = float(p["x"])
                cy = float(p["y"])
            except Exception:
                continue
            ax.scatter([cx], [cy], s=28, marker="^", zorder=1)
            label = self._cam_label(p.get("cam_id"))
            if label is not None:
                ax.text(
                    cx,
                    cy,
                    f"C{label}",
                    ha="left",
                    va="bottom",
                    fontsize=8,
                    zorder=2,
                    alpha=0.6,
                    path_effects=outline,
                )

        # target と近傍線
        if target_neighbors:
            cam_xy: Dict[str, tuple[float, float]] = {}
            for p in (camera_poses or []):
                try:
                    cid = str(p.get("cam_id"))
                    cam_xy[cid] = (float(p["x"]), float(p["y"]))
                except Exception:
                    continue

            for idx, item in enumerate(target_neighbors):
                t = item.get("target")
                nids = item.get("neighbors") or []
                tid = item.get("track_id")
                if not t or len(t) < 2:
                    continue

                tx, ty = float(t[0]), float(t[1])

                # target 点そのものを描画
                ax.scatter([tx], [ty], s=40, marker="x", zorder=4)
                label = f"T{tid}" if tid is not None else f"T?"

                ax.text(
                    tx,
                    ty,
                    label,
                    ha="left",
                    va="bottom",
                    fontsize=8,
                    zorder=4,
                    path_effects=outline,
                )

                # target -> camera の近傍線
                for nid in nids:
                    s = str(nid)
                    cid = s.split(":", 1)[1] if ":" in s else s
                    if cid not in cam_xy:
                        continue
                    cx, cy = cam_xy[cid]
                    ax.plot([tx, cx], [ty, cy], linewidth=0.6, linestyle=":", zorder=3)

        # tracks
        for track in (tracks or []):
            rotated_corners = track.to_corners()
            linestyle = "solid" if (track.time_since_update == 0 and track.is_confirmed()) else "--"
            ax.add_patch(
                plt.Polygon(
                    rotated_corners[:, [0, 2]],
                    fill=False,
                    linestyle=linestyle,
                    edgecolor="red",
                    linewidth=1.5,
                    zorder=5,
                )
            )

            x = track.mean[0]
            y = track.mean[2]
            ax.text(x, y - 0.05, f"T{track.track_id}", ha="left", va="bottom", fontsize=9, zorder=7)

            fps = 10
            if track.age > fps:
                vx = track.mean[7]
                vy = track.mean[8]
                speed = (vx**2 + vy**2) ** 0.5
                ax.quiver(
                    x,
                    y,
                    vx * fps * 5.0,
                    vy * fps * 5.0,
                    angles="xy",
                    scale_units="xy",
                    scale=1,
                    linestyle=linestyle,
                    fc="none",
                    edgecolor="blue",
                    linewidth=0.5,
                    zorder=6,
                )

                ax.text(x, y - 0.05, format(speed * fps * 3.6, ".1f"), ha="left", va="top", fontsize=8, zorder=7)

        buffer = io.BytesIO()
        plt.savefig(buffer, dpi=300, format="jpg")
        buffer.seek(0)

        object_name = os.path.join(self.output_path, "img", "bev", str(timestamp).zfill(4) + ".jpg")
        self.s3.upload_fileobj(buffer, self.bucket_name, object_name)
        plt.close()
        return True


def vis_track_on_bev(ax, tracker, col, text=False, frate=30):
    for track in tracker.tracks:
        rotated_corners = track.to_corners()
        ax.add_patch(plt.Polygon(rotated_corners[:, [0, 2]], fill=False, edgecolor=col))

        front_line_start = rotated_corners[1, [0, 2]]
        front_line_end = rotated_corners[2, [0, 2]]
        ax.plot([front_line_start[0], front_line_end[0]], [front_line_start[1], front_line_end[1]], color=col, linewidth=2)

        if track.time_since_update == 0 and track.is_confirmed():
            rotated_corners = track.detection.to_corners()
            ax.add_patch(plt.Polygon(rotated_corners[:, [0, 2]], fill=False, edgecolor="blue"))

            front_line_start = rotated_corners[1, [0, 2]]
            front_line_end = rotated_corners[2, [0, 2]]
            ax.plot([front_line_start[0], front_line_end[0]], [front_line_start[1], front_line_end[1]], color="blue", linewidth=1)

        if text:
            vy = track.mean[8]
            x = track.mean[0]
            y = track.mean[2]
            ax.text(x, y - 0.05, track.track_id, ha="left", va="bottom")
            ax.text(x, y - 0.05, format(vy * frate * 3.6, ".1f"), ha="left", va="top")


def vis_det_on_bev(ax, dets):
    for det in dets:
        rotated_corners = det.to_corners()
        ax.add_patch(plt.Polygon(rotated_corners[:, [0, 2]], fill=False, edgecolor="gray"))

        front_line_start = rotated_corners[1, [0, 2]]
        front_line_end = rotated_corners[2, [0, 2]]
        ax.plot([front_line_start[0], front_line_end[0]], [front_line_start[1], front_line_end[1]], color="gray", linewidth=2)


def vis_track_on_img(img, tracker, col, text=False, frate=30, focal_len_src=1266.417203046554, focal_len_tgt=1266.417203046554, cx=640.0, cy=360.0):
    cv2 = importlib.import_module("cv2")
    camera_matrix = np.array([[focal_len_tgt, 0.0, cx], [0.0, focal_len_tgt, cy], [0.0, 0.0, 1.0]])

    for track in tracker.tracks:
        rotated_corners = track.to_corners()

        corners_2d_normalized = rotated_corners[:, :2] / rotated_corners[:, 2, np.newaxis]
        corners_2d_homogeneous = np.hstack((corners_2d_normalized, np.ones((corners_2d_normalized.shape[0], 1))))
        corners_2d = np.dot(corners_2d_homogeneous, camera_matrix.T)

        lines = [
            (0, 1), (1, 2), (2, 3), (3, 0),
            (4, 5), (5, 6), (6, 7), (7, 4),
            (0, 4), (1, 5), (2, 6), (3, 7),
        ]
        for line in lines:
            pt1 = tuple(corners_2d[line[0], :2].astype(int))
            pt2 = tuple(corners_2d[line[1], :2].astype(int))
            cv2.line(img, pt1, pt2, col, 1)

        if text:
            vz = track.mean[8]
            tid = track.track_id
            age = track.age

            x_coords = [coord for coord in corners_2d[:, 0]]
            y_coords = [coord for coord in corners_2d[:, 1]]

            x_min = min(x_coords)
            y_max = max(y_coords)

            pt1 = (x_min.astype(int), y_max.astype(int))
            pt2 = (pt1[0], pt1[1] + 19)
            pt3 = (pt2[0], pt2[1] + 19)
            vz_kmh = vz * frate * 3.6

            cv2.putText(img, f"id:{tid}", pt1, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
            cv2.putText(img, f"age:{age}", pt2, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
            cv2.putText(img, f"vz:{vz_kmh:.0f}", pt3, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)

    return img


def vis_det_on_bev(ax, dets):
    for det in dets:
        rotated_corners = det.to_corners()
        ax.add_patch(plt.Polygon(rotated_corners[:, [0, 2]], fill=False, edgecolor="gray"))

        front_line_start = rotated_corners[1, [0, 2]]
        front_line_end = rotated_corners[2, [0, 2]]
        ax.plot([front_line_start[0], front_line_end[0]], [front_line_start[1], front_line_end[1]], color="gray", linewidth=2)


def adapt_cam(focal_length_src, focal_length_tgt, bbox_3d):
    bbox_shift = bbox_3d
    bbox_shift[2] = bbox_shift[2] * focal_length_tgt / focal_length_src
    return bbox_shift


def transform_3d_to_img2d(bbox_3d, focal_len_src, cx, cy, wmax, hmax):
    def limit_value(value, min_value, max_value):
        return max(min_value, min(value, max_value))

    x, y, z, l, h, w, yaw = bbox_3d
    camera_matrix = np.array([[focal_len_src, 0.0, cx], [0.0, focal_len_src, cy], [0.0, 0.0, 1.0]])

    half_w, half_l = w / 2, l / 2
    corners = np.array([
        [x - half_w, y, z - half_l],
        [x + half_w, y, z - half_l],
        [x + half_w, y, z + half_l],
        [x - half_w, y, z + half_l],
        [x - half_w, y - h, z - half_l],
        [x + half_w, y - h, z - half_l],
        [x + half_w, y - h, z + half_l],
        [x - half_w, y - h, z + half_l],
    ])

    yaw = yaw + np.pi / 2.0
    rot_matrix = np.array([
        [np.cos(yaw), 0, np.sin(yaw)],
        [0, 1, 0],
        [-np.sin(yaw), 0, np.cos(yaw)],
    ])

    rotated_corners = np.dot(corners - np.array([x, y, z]), rot_matrix.T) + np.array([x, y, z])
    corners_2d_normalized = rotated_corners[:, :2] / rotated_corners[:, 2, np.newaxis]
    corners_2d_homogeneous = np.hstack((corners_2d_normalized, np.ones((corners_2d_normalized.shape[0], 1))))
    corners_2d = np.dot(corners_2d_homogeneous, camera_matrix.T)

    x_coords = [coord[0] for coord in corners_2d]
    y_coords = [coord[1] for coord in corners_2d]

    x_min = limit_value(min(x_coords), 0, wmax)
    x_max = limit_value(max(x_coords), 0, wmax)
    y_min = limit_value(min(y_coords), 0, hmax)
    y_max = limit_value(max(y_coords), 0, hmax)

    return [x_min, y_min, x_max, y_max]