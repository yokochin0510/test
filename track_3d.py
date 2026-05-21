import asyncio
import json
import math
import os
import sys
import time
import importlib

import numpy as np
import ray
from ray import serve

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import utils
from src.decorators import agent
from src.agent_call import call


@agent
class Track3D:
    def __init__(
        self,
        video_path,
        annotation_path,
        device="cuda:0",
        focal_len_src=1.2664172e03,
        focal_len_tgt=1.2664172e03,
        cx=6.4000000e02,
        cy=3.6000000e02,
        img_width=1280,
        img_height=720,
        det_3d_near_z_th=0.2,
        det_3d_far_z_th=4.0,
        det_3d_score_th=100.0,
        deepsort_max_cosine_distance=1.0,
        deepsort_nn_budget=None,
        deepsort_max_iou_distance=0.99,
        deepsort_max_age=5,
        deepsort_n_init=3,
        fps=5,
        cam_id=None,
        bucket="research-3d-tracking",
        output_dir="ray/output",
        role="moving",
        start_sec=None,
        target_class=5,
        event_min_age=1,
        lookback_frames=5,
        buffer_ttl_frames=None,
    ):
        print(f"Track3D {cam_id} role={role} __init__ start")

        current_directory = os.getcwd()
        sys.path.append(current_directory)
        sys.path.append("/opt/tritonserver/track_3d")

        self.nn_matching = importlib.import_module("deep_sort_3d.deep_sort.nn_matching")
        self.Detection = getattr(importlib.import_module("deep_sort_3d.deep_sort.detection"), "Detection")
        self.Tracker = getattr(importlib.import_module("deep_sort_3d.deep_sort.tracker"), "Tracker")

        self.video_path = video_path
        self.annotation_path = annotation_path
        self.device = device

        self.focal_len_src = focal_len_src
        self.focal_len_tgt = focal_len_tgt
        self.cx = cx
        self.cy = cy
        self.img_width = img_width
        self.img_height = img_height
        self.det_3d_near_z_th = det_3d_near_z_th
        self.det_3d_far_z_th = det_3d_far_z_th
        self.det_3d_score_th = det_3d_score_th

        self.fps = int(fps)
        self.cam_id = str(cam_id) if cam_id is not None else None
        self.camera_name = f"cam_{self.cam_id}"
        self.bucket_name = bucket
        self.output_dir = output_dir
        self.role = role
        self.start_sec = start_sec
        self.target_class = int(target_class)
        self.event_min_age = int(event_min_age)
        self.lookback_frames = int(lookback_frames)

        self._tracker_cfg = {
            "deepsort_max_cosine_distance": deepsort_max_cosine_distance,
            "deepsort_nn_budget": deepsort_nn_budget,
            "deepsort_max_iou_distance": deepsort_max_iou_distance,
            "deepsort_max_age": deepsort_max_age,
            "deepsort_n_init": deepsort_n_init,
        }

        self.buffer_ttl_frames = (
            int(buffer_ttl_frames)
            if buffer_ttl_frames is not None
            else max(self.lookback_frames * 20, self.fps * 30)
        )

        self._discovery = None
        self._discovery_id = None
        self.after_migration_first_time = True
        self._discovery_registered = False

        self.tracker = self._make_tracker()

        self.handle = None

        self._prev_cam_yaw_unwrapped = None
        self._max_yaw_step_rad = math.radians(90.0)

        # latest
        self._latest_frame_ref = None
        self._latest_global_frame_index = -1
        self._latest_meta = None
        self._latest_frame_name = None
        self._latest_arrival_time = 0.0

        # moving camera past-only ring buffer
        # entry = {
        #   "global_frame_index": int,
        #   "frame_ref": ObjectRef,
        #   "meta": dict | None,
        #   "frame_name": str,
        # }
        self._frame_buffer = {}
        self._infer_cache = {}
        self._buffer_ttl_frames = int(self.buffer_ttl_frames)

        self._last_processed_global_frame_index = -1
        self._tracked_frame_indices = set()
        self._last_observed_anchor_global_frame_index = None
        self._event_sessions = {}
        self._event_session_ttl_frames = max(self.fps * 20, 60)
        # 【moving recogs return 改修】 observe_frame_at で計算した local 形式 recogs を保存し、
        # 次回 ingest_frame の return に乗せて sync.py へ返すため
        self._latest_local_recogs = None

        self._ingest_lock = asyncio.Lock()
        self._observe_lock = asyncio.Lock()

        print(
            f"Track3D {cam_id} role={role} __init__ end "
            f"(fps={self.fps}, lookback_frames={self.lookback_frames}, "
            f"buffer_ttl_frames={self._buffer_ttl_frames})"
        )

    def _make_tracker(self):
        metric = self.nn_matching.NearestNeighborDistanceMetric(
            "cosine",
            self._tracker_cfg["deepsort_max_cosine_distance"],
            self._tracker_cfg["deepsort_nn_budget"],
        )
        return self.Tracker(
            metric,
            max_cost_distance=self._tracker_cfg["deepsort_max_iou_distance"],
            max_age=self._tracker_cfg["deepsort_max_age"],
            n_init=self._tracker_cfg["deepsort_n_init"],
            only_pos=True,
        )

    def _prune_event_sessions(self, current_frame: int | None = None):
        if current_frame is None:
            current_frame = self._latest_global_frame_index
        current_frame = int(current_frame)
        stale = []
        for event_id, sess in list(self._event_sessions.items()):
            last_frame = int(sess.get("last_frame", sess.get("start_frame", -1)))
            miss_count = int(sess.get("miss_count", 0))
            if (current_frame - last_frame) > self._event_session_ttl_frames:
                stale.append(event_id)
            elif miss_count > max(self.fps * 10, 30):
                stale.append(event_id)
        for event_id in stale:
            self._event_sessions.pop(event_id, None)
            print(f"[Track3D {self.cam_id}] prune event_session={event_id}")

    def _after_migration(self, **kwargs):
        self._boto3 = importlib.import_module("boto3")
        self._s3 = self._boto3.client("s3")

        if self.after_migration_first_time:
            if self.role == "moving":
                try:
                    self._discovery = ray.get_actor("AgentDiscovery")
                    self._discovery_id = f"trk:{self.cam_id}"
                    print("[DISCOVERY_HANDLE]", self._discovery)
                except Exception as e:
                    print(f"[Track3D {self.cam_id}] AgentDiscovery handle init failed: {e}")

            self.after_migration_first_time = False

        home = getattr(self, "_home", None)
        home_l = str(home).lower() if home is not None else ""

        if home_l.endswith("-cloud"):
            app_name = "fcos3d-cloud"
            location = "CLOUD"
        else:
            app_name = "fcos3d-mec"
            location = "MEC"

        self.handle = serve.get_deployment_handle(
            "TritonDeployment",
            app_name=app_name,
        )

        print(
            f"[Track3D {getattr(self,'cam_id',None)}] after_migration "
            f"home={home} location={location} app={app_name}"
        )

    def _export_state(self):
        state = super()._export_state()
        state.pop("_latest_frame_ref", None)
        state.pop("_latest_meta", None)
        state.pop("_latest_frame_name", None)
        state.pop("_latest_arrival_time", None)
        state.pop("_frame_buffer", None)
        state.pop("_infer_cache", None)
        state.pop("_tracked_frame_indices", None)
        state.pop("_ingest_lock", None)
        state.pop("_observe_lock", None)
        state.pop("_last_observed_anchor_global_frame_index", None)
        return state

    def latest_global_frame_index(self):
        return self._latest_global_frame_index
    
    async def _sync_discovery_pose_from_meta(self, meta):
        if self.role != "moving":
            return

        if meta is None:
            return

        cam = meta.get("camera") if isinstance(meta, dict) else None
        pos = cam.get("world-position") if isinstance(cam, dict) else None
        if not pos:
            return

        if self._discovery is None:
            try:
                self._discovery = ray.get_actor("AgentDiscovery")
            except Exception:
                return

        if self._discovery_id is None:
            self._discovery_id = f"trk:{self.cam_id}"

        x = float(pos["x"])
        y = float(pos["y"])
        if not self._discovery_registered:
            await self._discovery.register.remote(self._discovery_id, x, y)
            self._discovery_registered = True
            print(f"[Track3D {self.cam_id}] discovery register x={x:.2f} y={y:.2f}")
        else:
            try:
                positions = await self._discovery.get_positions.remote()
                ids = {str(aid) for aid, _x, _y in (positions or [])}
            except Exception:
                ids = set()

            if self._discovery_id not in ids:
                await self._discovery.register.remote(self._discovery_id, x, y)
                print(f"[Track3D {self.cam_id}] discovery re-register x={x:.2f} y={y:.2f}")
            else:
                await self._discovery.update.remote(self._discovery_id, x, y)

    def _camera_pose_payload_from_meta(self, meta, global_frame_index=None):
        if not isinstance(meta, dict):
            return None

        cam = meta.get("camera")
        if not isinstance(cam, dict):
            return None

        pos = cam.get("world-position")
        if not isinstance(pos, dict):
            return None

        try:
            return {
                "actor_id": f"trk:{self.cam_id}",
                "cam_id": str(self.cam_id),
                "x": float(pos["x"]),
                "y": float(pos["y"]),
                "z": float(pos.get("z", 0.0)),
                "source_frame": int(global_frame_index) if global_frame_index is not None else None,
                "source": "frame_meta",
            }
        except Exception:
            return None

    def get_buffer_status(self):
        return {
            "cam_id": self.cam_id,
            "role": self.role,
            "latest_global_frame_index": self._latest_global_frame_index,
            "buffer_len": len(self._frame_buffer),
            "buffer_indices": sorted(self._frame_buffer.keys()),
            "lookback_frames": self.lookback_frames,
            "buffer_ttl_frames": self._buffer_ttl_frames,
        }
    
    def _prune_frame_buffer(self):
        min_keep = int(self._latest_global_frame_index) - int(self._buffer_ttl_frames)
        for gfi in list(self._frame_buffer.keys()):
            if int(gfi) < min_keep:
                self._frame_buffer.pop(gfi, None)
                self._infer_cache.pop(gfi, None)
                self._tracked_frame_indices.discard(int(gfi))

    def _detections_to_world(self, cam, bbox3ds):
        recogs = {"camera_name": self.camera_name, "bboxes3d": []}
        for bbox3d in bbox3ds:
            if int(bbox3d[10]) != self.target_class:
                continue
            recogs["bboxes3d"].append({
                "track": {
                    "x": bbox3d[0],
                    "y": bbox3d[1],
                    "z": bbox3d[2],
                    "l": bbox3d[3],
                    "h": bbox3d[4],
                    "w": bbox3d[5],
                    "yaw": bbox3d[6],
                },
                "detection": {
                    "confidence": bbox3d[9],
                    "class_id": bbox3d[10],
                },
            })
        return self._transform(cam, recogs)

    def _tracking_3d(self, bboxes_3d, scores_3d, classes_3d, tracker=None):
        tracker = tracker or self.tracker
        detection_list = []
        for bbox_3d, score_3d, class_3d in zip(bboxes_3d, scores_3d, classes_3d):
            bbox_3d_shift = utils.adapt_cam(self.focal_len_src, self.focal_len_tgt, bbox_3d[:7])
            detection_list.append(self.Detection(bbox_3d_shift, score_3d, [], class_3d))

        tracker.predict()
        tracker.update(detection_list)

    @staticmethod
    def _wrap_to_pi(a: float) -> float:
        return (a + math.pi) % (2.0 * math.pi) - math.pi

    def _unwrap_yaw_guard(self, yaw_wrapped: float, *, reject_update: bool) -> float:
        yaw_wrapped = self._wrap_to_pi(float(yaw_wrapped))

        if self._prev_cam_yaw_unwrapped is None:
            self._prev_cam_yaw_unwrapped = yaw_wrapped
            return yaw_wrapped

        prev = float(self._prev_cam_yaw_unwrapped)
        prev_wrapped = self._wrap_to_pi(prev)
        delta = self._wrap_to_pi(yaw_wrapped - prev_wrapped)
        cand = prev + delta

        if reject_update:
            return prev
        if abs(cand - prev) > self._max_yaw_step_rad:
            self._prev_cam_yaw_unwrapped = yaw_wrapped
            return yaw_wrapped

        self._prev_cam_yaw_unwrapped = cand
        return cand

    def _transform(self, cam, recogs):
        def to_world(x_bbox, y_bbox, z_bbox, cam_x, cam_y, cam_z, yaw_cam):
            c = np.cos(yaw_cam)
            s = np.sin(yaw_cam)
            
            world_x = cam_x + c * x_bbox - s * z_bbox
            world_y = cam_y + s * x_bbox + c * z_bbox
            world_z = cam_z + y_bbox

            return np.array([world_x, world_y, world_z])

        world_xyzlhwyaw_confids = []
        for recog in recogs["bboxes3d"]:
            cam_pos = cam["world-position"]
            cam_eul = cam["world-euler"]
            cam_x = float(cam_pos["x"])
            cam_y = float(cam_pos["y"])
            cam_z = float(cam_pos.get("z", 0.0))
            yaw_raw = float(cam_eul["rot_z"])

            z_bbox = float(recog["track"]["z"])
            reject_update = z_bbox < 0.0
            yaw_cam = self._unwrap_yaw_guard(yaw_raw, reject_update=reject_update)

            world_xyz = to_world(
                recog["track"]["x"],
                recog["track"]["y"],
                recog["track"]["z"],
                cam_x,
                cam_y,
                cam_z,
                yaw_cam,
            )

            local_x = float(recog["track"]["x"])
            local_y = float(recog["track"]["y"])
            local_z = float(recog["track"]["z"])

            print(
                "[TRANSFORM_DEBUG]",
                "cam_id=", self.cam_id,
                "role=", self.role,
                "frame=", getattr(self, "_transform_debug_frame", None),
                "cam=", (cam_x, cam_y, cam_z),
                "yaw=", yaw_cam,
                "local=", (local_x, local_y, local_z),
                "world_physical=", (world_xyz[0], world_xyz[1], world_xyz[2]),
                "tracker_payload=", (world_xyz[0], world_xyz[2], world_xyz[1]),
            )
            
            world_yaw = float(recog["track"]["yaw"]) - yaw_cam

            world_xyzlhwyaw_confids.append([
                world_xyz[0],  # tracker x = world x
                world_xyz[2],  # tracker y = height
                world_xyz[1],  # tracker z = world y
                recog["track"]["l"],
                recog["track"]["h"],
                recog["track"]["w"],
                world_yaw,
                recog["detection"]["confidence"],
                recog["detection"]["class_id"],
            ])

        print(
            "[LOCAL_CAMERA_POSE]",
            "cam_id=", self.cam_id,
            "role=", self.role,
            "frame=", getattr(self, "_transform_debug_frame", None),
            "pose=", cam["world-position"],
        )
        
        return world_xyzlhwyaw_confids

    async def ingest_frame(self, global_frame_index: int, frame_ref, meta=None, frame_name=None):
        async with self._ingest_lock:
            global_frame_index = int(global_frame_index)

            if global_frame_index <= self._latest_global_frame_index:
                return {
                    "accepted": False,
                    "reason": "stale-frame",
                    "latest": self._latest_global_frame_index,
                }

            self._latest_global_frame_index = global_frame_index
            self._latest_frame_ref = frame_ref
            self._latest_meta = meta
            self._latest_frame_name = frame_name or f"cam_{self.cam_id}/{global_frame_index:04d}.jpg"
            self._latest_arrival_time = time.time()

            if self.role == "moving":
                try:
                    await self._sync_discovery_pose_from_meta(meta)
                except Exception as e:
                    print(
                        f"[Track3D {self.cam_id}] failed to sync discovery pose "
                        f"at global_frame={global_frame_index}: {e}"
                    )
                self._frame_buffer[global_frame_index] = {
                    "global_frame_index": global_frame_index,
                    "frame_ref": frame_ref,
                    "meta": meta,
                    "frame_name": self._latest_frame_name,
                    "arrival_time": self._latest_arrival_time,
                }
                self._prune_frame_buffer()
                # 【moving recogs return 改修】 直近の observe_frame_at で計算した recogs を
                # deferred return として返す。Hoshino さん原版 + 我々の static 改修 (【追加③】) には
                # 無かった「moving cam の外部出口」をここに足す
                deferred_recogs = self._latest_local_recogs
                self._latest_local_recogs = None   # 一度返したらクリア (再送防止)
                return {
                    "accepted": True,
                    "role": self.role,
                    "global_frame_index": global_frame_index,
                    "processed": False,
                    "buffer_len": len(self._frame_buffer),
                    "recogs": deferred_recogs,
                }

            try:
                await self.pipeline(
                    frame_ref,
                    self._latest_frame_name,
                    global_frame_index,
                    False,
                    False,
                    False,
                )
                self._last_processed_global_frame_index = global_frame_index
            except Exception as e:
                print(f"[Track3D {self.cam_id}] static ingest pipeline failed @ {global_frame_index}: {e}")
                return {"accepted": False, "reason": "pipeline-failed", "error": str(e)}
            
            
            # Co-SIM向けに変更
            recogs = None  # 【追加①】例外発生時でも下の return で参照できるよう初期化

            try:
                # 【変更②】戻り値を捨てていたのを、recogs に受け取るよう変更
                # log_and_start_global() は内部で recogs = self.log(...) を作り、
                # その dict (camera_name + bboxes3d) を return する。
                # bboxes3d には今フレームで検知された対象物の class_id, 座標等が入っている。
                recogs = self.log_and_start_global(
                    target=self.target_class,
                    global_frame_index=global_frame_index,
                    meta=meta,
                    event_min_age=self.event_min_age,
                    frame_rate=self.fps,
                    out_json=False,
                )
            except Exception as e:
                print(f"[Track3D {self.cam_id}] static global notify failed @ {global_frame_index}: {e}")

            return {
                "accepted": True,
                "role": self.role,
                "global_frame_index": global_frame_index,
                "processed": True,
                "recogs": recogs,  # 【追加③】/ingest レスポンスに検知データを載せる
                                   # → replay/sync 側が受け取り、Co-SIM /detections へ転送できる
            }

            """
            try:
                self.log_and_start_global(
                    target=self.target_class,
                    global_frame_index=global_frame_index,
                    meta=meta,
                    event_min_age=self.event_min_age,
                    frame_rate=self.fps,
                    out_json=False,
                )
            except Exception as e:
                print(f"[Track3D {self.cam_id}] static global notify failed @ {global_frame_index}: {e}")

            return {
                "accepted": True,
                "role": self.role,
                "global_frame_index": global_frame_index,
                "processed": True,
            """

    async def observe_frame(self, anchor_global_frame_index: int):
        if self.role != "moving":
            return None

        async with self._observe_lock:
            print(
                f"[Track3D {self.cam_id}] observe anchor={anchor_global_frame_index} "
                f"buffer={len(self._frame_buffer)}"
            )
            anchor_global_frame_index = int(anchor_global_frame_index)
            if self._last_observed_anchor_global_frame_index == anchor_global_frame_index:
                return None

            entries = [
                x for gfi, x in self._frame_buffer.items()
                if int(gfi) <= anchor_global_frame_index
            ]
            if not entries:
                return None

            # 過去のみ。新しい順に最大 lookback_frames 個
            entries = sorted(entries, key=lambda x: x["global_frame_index"], reverse=True)[: self.lookback_frames]
            # 推論は古い順で実施
            entries = sorted(entries, key=lambda x: x["global_frame_index"])
            print(
                f"[Track3D {self.cam_id}] observe use_frames="
                f"{[x['global_frame_index'] for x in entries]}"
            )

            world_recogs_all = []

            for item in entries:
                gfi = item["global_frame_index"]
                meta = item["meta"]
                frame_ref = item["frame_ref"]
                frame_name = item["frame_name"]

                try:
                    if gfi in self._tracked_frame_indices:
                        continue

                    cached = await self.pipeline(
                        frame_ref,
                        frame_name,
                        gfi,
                        False,
                        False,
                        False,
                        update_tracker=True,
                    )
                    self._tracked_frame_indices.add(gfi)
                    self._last_processed_global_frame_index = max(
                        self._last_processed_global_frame_index,
                        gfi,
                    )
                except Exception as e:
                    print(f"[Track3D {self.cam_id}] observe_frame pipeline failed @ {gfi}: {e}")
                    continue

                try:
                    cam = meta.get("camera") if isinstance(meta, dict) else None
                    if cam is None:
                        continue
                    world_recogs = self.log_and_transform(
                        target=self.target_class,
                        global_frame_index=gfi,
                        meta=meta,
                        frame_rate=self.fps,
                        out_json=True,
                    )
                    if world_recogs:
                        world_recogs_all.extend(world_recogs)
                except Exception as e:
                    print(f"[Track3D {self.cam_id}] observe_frame transform failed @ {gfi}: {e}")

            self._last_observed_anchor_global_frame_index = anchor_global_frame_index
            return world_recogs_all if world_recogs_all else None

    async def observe_frame_at(self, global_frame_index: int):
        """
        moving camera用。
        指定された global_frame_index の1フレームだけを処理し、
        Track3D内のlocal trackerを進めたうえで、
        local track結果をworld座標に変換して返す。
        """
        if self.role != "moving":
            return None

        async with self._observe_lock:
            global_frame_index = int(global_frame_index)
            item = self._frame_buffer.get(global_frame_index)
            if item is None:
                print(
                    f"[Track3D {self.cam_id}] observe_frame_at miss "
                    f"frame={global_frame_index} "
                    f"buffer={sorted(self._frame_buffer.keys())}"
                )
                return None

            meta = item.get("meta")
            cam = meta.get("camera") if isinstance(meta, dict) else None
            if cam is None:
                return None
            
            if global_frame_index not in self._tracked_frame_indices:
                cached = await self.pipeline(
                    item["frame_ref"],
                    item["frame_name"],
                    global_frame_index,
                    False,
                    False,
                    False,
                    update_tracker=True,
                )
                if not cached:
                    return None
                self._tracked_frame_indices.add(global_frame_index)
                self._last_processed_global_frame_index = max(
                    self._last_processed_global_frame_index,
                    global_frame_index,
                )
            else:
                print(
                    f"[Track3D {self.cam_id}] observe_frame_at already tracked "
                    f"frame={global_frame_index}"
                )

            world_recogs = self.log_and_transform(
                target=self.target_class,
                global_frame_index=global_frame_index,
                meta=meta,
                frame_rate=self.fps,
                out_json=True,
            )

            print("[WORLD_RECOG]", world_recogs[:3])
           
            return world_recogs if world_recogs else None
    
    async def start_event_tracking(
        self,
        event_id: str,
        start_frame: int,
        target_world_positions,
        observe_dist: float = 25.0,
        max_miss_frames: int | None = None,
    ):
        """moving camera用。static eventを起点にlocal tracker sessionを開始する。"""
        if self.role != "moving":
            return {"started": False, "reason": "not-moving"}

        async with self._observe_lock:
            event_id = str(event_id)
            start_frame = int(start_frame)
            targets = []
            for p in target_world_positions or []:
                try:
                    targets.append([float(p[0]), float(p[1])])
                except Exception:
                    pass

            sess = self._event_sessions.get(event_id)
            if sess is None:
                sess = {
                    "event_id": event_id,
                    "start_frame": start_frame,
                    "last_frame": start_frame - 1,
                    "targets": targets,
                    "observe_dist": float(observe_dist),
                    "tracker": self._make_tracker(),
                    "tracked_frames": set(),
                    "miss_count": 0,
                    "max_miss_frames": int(max_miss_frames) if max_miss_frames is not None else max(self.fps * 10, 30),
                    "active": True,
                    "created_at": time.time(),
                }
                self._event_sessions[event_id] = sess
                print(
                    f"[Track3D {self.cam_id}] start_event_tracking "
                    f"event_id={event_id} start_frame={start_frame} targets={len(targets)}"
                )
            else:
                # 既存sessionはtargetsだけ最新化し、activeに戻す。
                if targets:
                    sess["targets"] = targets
                sess["active"] = True
                print(
                    f"[Track3D {self.cam_id}] refresh_event_tracking "
                    f"event_id={event_id} start_frame={start_frame} targets={len(sess.get('targets') or [])}"
                )

            # event frameが既に到着済みなら、この場で1回処理して立ち上げる。
            if start_frame in self._frame_buffer:
                await self._observe_event_frame_locked(event_id, start_frame)

            self._prune_event_sessions(start_frame)
            return {
                "started": True,
                "event_id": event_id,
                "cam_id": str(self.cam_id),
                "active_sessions": len(self._event_sessions),
            }

    async def observe_event_frame(self, event_id: str, global_frame_index: int):
        """event session単位で、指定frameのmoving追跡結果を返す。"""
        if self.role != "moving":
            return None

        async with self._observe_lock:
            return await self._observe_event_frame_locked(str(event_id), int(global_frame_index))

    async def _observe_event_frame_locked(self, event_id: str, global_frame_index: int):
        sess = self._event_sessions.get(str(event_id))
        if not sess or not sess.get("active", False):
            return None

        global_frame_index = int(global_frame_index)
        if global_frame_index < int(sess.get("start_frame", 0)):
            return None

        item = self._frame_buffer.get(global_frame_index)
        if item is None:
            print(
                f"[Track3D {self.cam_id}] observe_event_frame miss "
                f"event_id={event_id} frame={global_frame_index} "
                f"buffer={sorted(self._frame_buffer.keys())}"
            )
            sess["miss_count"] = int(sess.get("miss_count", 0)) + 1
            if sess["miss_count"] > int(sess.get("max_miss_frames", max(self.fps * 10, 30))):
                sess["active"] = False
            return None

        meta = item.get("meta")
        if not isinstance(meta, dict) or "camera" not in meta:
            sess["miss_count"] = int(sess.get("miss_count", 0)) + 1
            return None

        tracker = sess["tracker"]
        tracked_frames = sess.setdefault("tracked_frames", set())
        if global_frame_index not in tracked_frames:
            cached = await self.pipeline(
                item["frame_ref"],
                item["frame_name"],
                global_frame_index,
                False,
                False,
                False,
                update_tracker=True,
                tracker=tracker,
            )
            if not cached:
                sess["miss_count"] = int(sess.get("miss_count", 0)) + 1
                return None
            tracked_frames.add(global_frame_index)
            sess["last_frame"] = global_frame_index

        world_recogs = self.log_and_transform(
            target=self.target_class,
            global_frame_index=global_frame_index,
            meta=meta,
            frame_rate=self.fps,
            out_json=True,
            tracker=tracker,
        )

        targets = []
        for pnt in sess.get("targets") or []:
            try:
                targets.append((float(pnt[0]), float(pnt[1])))
            except Exception:
                pass

        filtered = []
        if world_recogs:
            if not targets:
                filtered = list(world_recogs)
            else:
                max_d2 = float(sess.get("observe_dist", 25.0)) ** 2
                for r in world_recogs:
                    try:
                        rx, ry = float(r[0]), float(r[2])
                    except Exception:
                        continue
                    if any((rx - tx) ** 2 + (ry - ty) ** 2 <= max_d2 for tx, ty in targets):
                        filtered.append(r)

        if filtered:
            sess["miss_count"] = 0
            # 次frame以降は、session trackerの現在位置も探索中心に入れて追跡を継続する。
            next_targets = []
            for r in filtered:
                try:
                    next_targets.append([float(r[0]), float(r[2])])
                except Exception:
                    pass
            if next_targets:
                sess["targets"] = next_targets
        else:
            sess["miss_count"] = int(sess.get("miss_count", 0)) + 1
            if sess["miss_count"] > int(sess.get("max_miss_frames", max(self.fps * 10, 30))):
                sess["active"] = False
                print(f"[Track3D {self.cam_id}] event_session inactive event_id={event_id}")
                return None

        print(
            f"[Track3D {self.cam_id}] observe_event_frame "
            f"event_id={event_id} frame={global_frame_index} "
            f"world={len(world_recogs or [])} filtered={len(filtered)} "
            f"miss={sess.get('miss_count', 0)}"
        )

        if not filtered:
            return None

        return {
            "event_id": str(event_id),
            "world_recogs": filtered,
            "camera_pose": self._camera_pose_payload_from_meta(meta, global_frame_index),
            "source_frame": int(global_frame_index),
            "cam_id": str(self.cam_id),
        }

    async def observe_frame_for_targets(
        self,
        global_frame_index: int,
        target_world_positions,
        observe_dist: float = 300.0,
        max_frame_skew_frames: int = 3,
    ):
        """
        指定frameをlocal Track3Dでtrackingし、そのlocal track結果をworld変換し、
        target_world_positions 近傍の結果だけ返す。
        """
        if self.role != "moving":
            return None

        async with self._observe_lock:
            global_frame_index = int(global_frame_index)
            requested_global_frame_index = global_frame_index
            item = self._frame_buffer.get(global_frame_index)

            if item is None and self._frame_buffer:
                keys = sorted(int(k) for k in self._frame_buffer.keys())
                past_keys = [k for k in keys if k <= requested_global_frame_index]

                if past_keys:
                    nearest = max(past_keys)
                else:
                    nearest = None

                if (
                    nearest is not None
                    and abs(nearest - requested_global_frame_index) <= int(max_frame_skew_frames)
                ):
                    print(
                        f"[Track3D {self.cam_id}] observe_frame_for_targets "
                        f"use nearest frame requested={requested_global_frame_index} "
                        f"nearest={nearest} buffer={keys[:3]}...{keys[-3:]}"
                    )
                    global_frame_index = nearest
                    item = self._frame_buffer.get(nearest)
            
            if item is None:
                print(
                    f"[Track3D {self.cam_id}] observe_frame_for_targets miss "
                    f"frame={requested_global_frame_index} "
                    f"buffer={sorted(self._frame_buffer.keys())}"
                )
                return None

            meta = item.get("meta")
            if not isinstance(meta, dict) or "camera" not in meta:
                return None

            if global_frame_index not in self._tracked_frame_indices:
                cached = await self.pipeline(
                    item["frame_ref"],
                    item["frame_name"],
                    global_frame_index,
                    False,
                    False,
                    False,
                    update_tracker=True,
                )
                if not cached:
                    return None
                self._tracked_frame_indices.add(global_frame_index)
                self._last_processed_global_frame_index = max(
                    self._last_processed_global_frame_index,
                    global_frame_index,
                )

            world_recogs = self.log_and_transform(
                target=self.target_class,
                global_frame_index=global_frame_index,
                meta=meta,
                frame_rate=self.fps,
                out_json=True,
            )
            if not world_recogs:
                return None

            targets = []
            for p in target_world_positions or []:
                try:
                    targets.append((float(p[0]), float(p[1])))
                except Exception:
                    pass

            if not targets:
                return world_recogs

            filtered = []
            max_d2 = float(observe_dist) * float(observe_dist)
            for r in world_recogs:
                try:
                    rx, ry = float(r[0]), float(r[2])
                except Exception:
                    continue

                keep = False
                for tx, ty in targets:
                    dx = rx - tx
                    dy = ry - ty
                    if dx * dx + dy * dy <= max_d2:
                        keep = True
                        break

                if keep:
                    filtered.append(r)

            print(
                f"[Track3D {self.cam_id}] observe_frame_for_targets "
                f"frame={global_frame_index} "
                f"world={len(world_recogs)} filtered={len(filtered)}"
            )
            filtered = filtered or None
            if not filtered:
                return None

            return {
                "world_recogs": filtered,
                "camera_pose": self._camera_pose_payload_from_meta(meta, global_frame_index),
                "source_frame": int(global_frame_index),
                "cam_id": str(self.cam_id),
            }

    async def update_pose_from_latest(self):
        if self.role != "moving":
            return
        await self._sync_discovery_pose_from_meta(self._latest_meta)

    async def pipeline(self, frame_ref, frame_name, global_frame_index, is_end=False, show_time=False, visualize=False, update_tracker=True, tracker=None):
        print(f"[Track3D {self.cam_id}] pipeline() called global_frame={global_frame_index}")

        if frame_ref is None:
            raise ValueError("Received None as frame_ref")

        global_frame_index = int(global_frame_index)
        triton_time_ms = 0.0
        start_time = time.perf_counter()
        if global_frame_index in self._infer_cache:
            cached = self._infer_cache[global_frame_index]
            bbox3ds = cached.get("bbox3ds", [])
        else:
            try:
                results = await self.handle.remote(
                    img=frame_ref,
                    cx=self.cx,
                    cy=self.cy,
                )
            except Exception as e:
                print(f"[Track3D {self.cam_id}] Triton call failed at global_frame={global_frame_index}: {e}")
                return None

            if results is None:
                raise ValueError("Received None as Triton result")

            bbox3ds = results["bbox3ds"]

            cached = {
                "bbox3ds": bbox3ds,
                "bboxes_3d": [bbox3d[0:8] for bbox3d in bbox3ds],
                "scores_3d": [bbox3d[9] for bbox3d in bbox3ds],
                "classes_3d": [bbox3d[10] for bbox3d in bbox3ds],
            }
            self._infer_cache[global_frame_index] = cached
            self._prune_frame_buffer()

        triton_time_ms = (time.perf_counter() - start_time) * 1000
        print(f"[Track3D {self.cam_id}] bbox3ds={bbox3ds}")
        print(f"[Track3D {self.cam_id}] class_ids={[int(b[10]) for b in bbox3ds]}")

        if self.role == "moving":
            print(
                f"[Track3D {self.cam_id}] moving infer len={len(bbox3ds)} "
                f"frame={global_frame_index}"
            )

        if not update_tracker:
            return cached

        track_start = time.perf_counter()
        self._tracking_3d(
            cached["bboxes_3d"],
            cached["scores_3d"],
            cached["classes_3d"],
            tracker=tracker,
        )
        track_time_ms = (time.perf_counter() - track_start) * 1000

        if show_time:
            print(f"triton:{triton_time_ms:.2f}ms track:{track_time_ms:.2f}ms")

        return cached

    def log(self, target, global_frame_index, frame_rate=30, out_json=False, tracker=None):
        tracker = tracker or self.tracker
        log_dict = {"camera_name": self.camera_name, "bboxes3d": []}

        for track in tracker.tracks:
            if track.detection.class_id == target:
                bbox3d = {"track": {}, "detection": {}}
                bbox3d["track"]["id"] = track.track_id
                bbox3d["track"]["age"] = track.age
                bbox3d["track"]["time_since_update"] = track.time_since_update
                bbox3d["track"]["state"] = track.state
                (
                    bbox3d["track"]["x"],
                    bbox3d["track"]["y"],
                    bbox3d["track"]["z"],
                    bbox3d["track"]["l"],
                    bbox3d["track"]["h"],
                    bbox3d["track"]["w"],
                    bbox3d["track"]["yaw"],
                ) = track.mean[:7]
                bbox3d["track"]["vx"] = track.mean[7] * frame_rate * 3.6
                bbox3d["track"]["vz"] = track.mean[8] * frame_rate * 3.6

                (
                    bbox3d["detection"]["x"],
                    bbox3d["detection"]["y"],
                    bbox3d["detection"]["z"],
                    bbox3d["detection"]["l"],
                    bbox3d["detection"]["h"],
                    bbox3d["detection"]["w"],
                    bbox3d["detection"]["yaw"],
                ) = track.detection.xyzlhwyaw
                bbox3d["detection"]["class_id"] = track.detection.class_id
                bbox3d["detection"]["confidence"] = track.detection.confidence
                log_dict["bboxes3d"].append(bbox3d)

        if out_json:
            json_file_name = str(global_frame_index).zfill(4) + ".json"
            cam_dir = "cam_" + self.cam_id
            json_key = os.path.join(self.output_dir, "json", cam_dir, json_file_name)

            try:
                self._s3.put_object(
                    Bucket=self.bucket_name,
                    Key=json_key,
                    Body=json.dumps(log_dict).encode("utf-8"),
                )
            except Exception as e:
                print(f"Failed to upload {json_file_name} to S3: {e}")

        return log_dict

    def log_and_start_global(
        self,
        target,
        global_frame_index,
        meta=None,
        event_min_age=1,
        frame_rate=30,
        out_json=False,
    ):
        recogs = self.log(target, global_frame_index, frame_rate=frame_rate, out_json=out_json)

        if meta is None or "camera" not in meta:
            return recogs

        bboxes = recogs.get("bboxes3d", [])
        if not bboxes:
            return recogs

        bboxes = [b for b in bboxes if b["track"]["age"] >= event_min_age]
        if not bboxes:
            return recogs

        tmp_recogs = {
            "camera_name": recogs.get("camera_name", self.camera_name),
            "bboxes3d": bboxes,
        }
        cam = meta["camera"]
        self._transform_debug_frame = int(global_frame_index)
        world_recogs = self._transform(cam, tmp_recogs)
        print(f"[Track3D {self.cam_id}] world_recogs={len(world_recogs)}")
        if not world_recogs:
            return recogs
        if world_recogs:
            print(f"[Track3D {self.cam_id}] EVENT frame={global_frame_index} n={len(world_recogs)}")

        event_payload = {
            "world_recogs": world_recogs,
            "global_frame_index": int(global_frame_index),
            "camera_id": self.cam_id,
            "camera_pose": self._camera_pose_payload_from_meta(meta, global_frame_index),
        }

        try:
            call("global").receive(event_payload, int(global_frame_index))
        except Exception as e:
            print(f"[Track3D {self.cam_id}] failed to notify global: {e}")

        return recogs

    def log_and_transform(self, target: int, global_frame_index: int, meta: dict | None, frame_rate: int = 30, out_json: bool = True, tracker=None):
        recogs = self.log(target, global_frame_index, frame_rate=frame_rate, out_json=out_json, tracker=tracker)

        # 【moving recogs return 改修】 local 形式 recogs を保存 (sync.py が解釈できる形式)
        # 次回 ingest_frame で deferred return として乗せる
        if recogs and recogs.get("bboxes3d"):
            self._latest_local_recogs = recogs

        if meta is None or "camera" not in meta:
            return []

        bboxes = recogs.get("bboxes3d", [])
        if not bboxes:
            return []

        tmp_recogs = {
            "camera_name": recogs.get("camera_name", self.camera_name),
            "bboxes3d": bboxes,
        }
        cam = meta["camera"]

        self._transform_debug_frame = int(global_frame_index)
        world_recogs = self._transform(cam, tmp_recogs)
        return world_recogs if world_recogs else []