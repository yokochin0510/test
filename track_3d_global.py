import os
import sys
import time
import importlib
from typing import Any, Dict, List, Tuple

import numpy as np
import ray

from src.decorators import agent
from src.agent_call import call


@agent
class Track3DGlobal:
    def __init__(
        self,
        fps=5,
        target_class=5,
        exporter=None,
        reduce_th=10.0,
        match_cost="euclidean_distance",
        deepsort_max_cosine_distance=1.0,
        deepsort_nn_budget=None,
        deepsort_max_cost_distance=10.0,
        deepsort_max_age=5,
        deepsort_n_init=10,
        only_pos=True,
        track_cost="euclidean_distance",
        lookback_frames=5,
        max_miss_frames=None,
    ):
        print("[global] __init__ start")

        current_directory = os.getcwd()
        sys.path.append(current_directory)
        sys.path.append("/opt/tritonserver/track_3d")

        self.nn_matching = importlib.import_module("deep_sort_3d.deep_sort.nn_matching")
        self.Detection = getattr(importlib.import_module("deep_sort_3d.deep_sort.detection"), "Detection")
        self.Tracker = getattr(importlib.import_module("deep_sort_3d.deep_sort.tracker"), "Tracker")

        self.fps = int(fps)
        self.target_class = int(target_class)
        self.exporter = exporter
        self.reduce_th = reduce_th
        self.match_cost = match_cost
        self.lookback_frames = int(lookback_frames)
        self.max_miss_frames = (
            int(max_miss_frames)
            if max_miss_frames is not None
            else int(self.fps * 5)
        )

        metric = self.nn_matching.NearestNeighborDistanceMetric(
            "cosine", deepsort_max_cosine_distance, deepsort_nn_budget
        )

        self.tracker = self.Tracker(
            metric,
            max_cost_distance=deepsort_max_cost_distance,
            max_age=deepsort_max_age,
            n_init=deepsort_n_init,
            only_pos=only_pos,
            cost=track_cost,
        )

        self._pending_events: List[Tuple[dict, int]] = []
        self._global_active = False
        self._discovery = None
        self._miss_count = 0
        self._moving_event_sessions: Dict[str, Dict[str, Any]] = {}
        self._event_seq = 0

        print(f"[global] __init__ end (lookback_frames={self.lookback_frames})")

    def _camera_poses_snapshot(self) -> List[Dict[str, Any]]:
        disc = self._get_discovery()
        if disc is None:
            return []

        items = []
        try:
            actors = ray.get(disc.get_actors.remote())  # type: ignore[attr-defined]
            items = [(aid, float(xy[0]), float(xy[1])) for aid, xy in (actors or {}).items()]
        except Exception:
            try:
                pos = ray.get(disc.get_positions.remote())
                items = [(aid, float(x), float(y)) for (aid, x, y) in (pos or [])]
            except Exception:
                return []

        out: List[Dict[str, Any]] = []
        for aid, x, y in items:
            cam_id = aid
            if isinstance(aid, str) and ":" in aid:
                cam_id = aid.split(":", 1)[1]
            out.append({"actor_id": aid, "cam_id": cam_id, "x": x, "y": y})
        return out

    def _merge_camera_poses_for_export(
        self,
        frame_camera_poses: Dict[str, Dict[str, Any]],
        *,
        required_actor_ids=None,
    ) -> List[Dict[str, Any]]:
        """
        BEV描画用。
        Discoveryは近傍検索用の現在位置なので、描画ではframe-local poseを優先する。
        required_actor_ids に含まれるmoving cameraがframe-local poseを持たない場合は、
        古い/未来のDiscovery座標で線を引かないため描画から落とす。
        """
        required = set(required_actor_ids or [])
        merged: Dict[str, Dict[str, Any]] = {}

        for p in self._camera_poses_snapshot():
            aid = str(p.get("actor_id"))
            if aid in required and aid not in frame_camera_poses:
                continue
            merged[aid] = dict(p)

        for aid, p in frame_camera_poses.items():
            if p:
                merged[str(aid)] = dict(p)

        return list(merged.values())

    def _get_discovery(self):
        if self._discovery is None:
            try:
                self._discovery = ray.get_actor("AgentDiscovery")
                print("[DISCOVERY_HANDLE_GLOBAL]", discovery)
            except ValueError:
                print("[Track3DGlobal] AgentDiscovery not found")
                self._discovery = None
        return self._discovery

    def _all_tracks_from_discovery(self) -> List[str]:
        disc = self._get_discovery()
        if disc is None:
            return []

        try:
            actors = ray.get(disc.get_actors.remote())  # type: ignore[attr-defined]
            keys = list((actors or {}).keys())
            return [aid for aid in keys if isinstance(aid, str) and aid.startswith("trk:")]
        except Exception:
            pass

        try:
            pos = ray.get(disc.get_positions.remote())
            keys = [aid for (aid, _x, _y) in (pos or [])]
            return [aid for aid in keys if isinstance(aid, str) and aid.startswith("trk:")]
        except Exception:
            return []

    def _match(self, world_xyzlhwyaws):
        def calculate_euclidean_distance_matrix(items):
            n = len(items)
            dist_matrix = np.zeros((n, n))
            for i in range(n):
                for j in range(n):
                    if i != j:
                        dist_matrix[i][j] = (
                            (items[i][0] - items[j][0]) ** 2
                            + (items[i][2] - items[j][2]) ** 2
                        ) ** 0.5
            return dist_matrix

        return calculate_euclidean_distance_matrix(world_xyzlhwyaws)

    def _reduce(self, cost_matrix, world_xyzlhwyaw_confids):
        def nms(confidences, dist_matrix, threshold):
            selected_indices = []
            sorted_indices = np.argsort(confidences)[::-1]

            while len(sorted_indices) > 0:
                max_conf_index = sorted_indices[0]
                selected_indices.append(max_conf_index)

                remaining_indices = []
                for idx in sorted_indices[1:]:
                    if idx in selected_indices:
                        continue
                    dist = dist_matrix[max_conf_index][idx]
                    if dist > threshold:
                        remaining_indices.append(idx)

                sorted_indices = remaining_indices

            return selected_indices

        confidences = [x[7] for x in world_xyzlhwyaw_confids]
        return nms(confidences, cost_matrix, self.reduce_th)

    def _track(self, selected_indices, world_xyzlhwyaw_confids):
        detection_list = []
        for idx in selected_indices:
            detection_list.append(
                self.Detection(
                    world_xyzlhwyaw_confids[idx][:7],
                    world_xyzlhwyaw_confids[idx][7],
                    None,
                    world_xyzlhwyaw_confids[idx][8],
                )
            )

        self.tracker.predict()
        self.tracker.update(detection_list)

    def receive(self, event, event_time):
        global_frame_index = int(event_time)
        if event is not None:
            print(f"[Track3DGlobal] enqueue event frame={global_frame_index}")

        if event is not None:
            event = self._resolve(event)
            if isinstance(event, dict):
                self._pending_events.append((event, global_frame_index))
            else:
                self._pending_events.append((
                    {
                        "world_recogs": event,
                        "global_frame_index": global_frame_index,
                        "camera_id": None,
                    },
                    global_frame_index,
                ))
            self._global_active = True
            self._miss_count = 0
            return True

        if (not self._pending_events) and (not self._global_active):
            return False

        try:
            active = self._step_one_frame(global_frame_index)
            self._global_active = active
        except Exception as e:
            print(f"[Track3DGlobal] error in tick step global_frame={global_frame_index}: {e}")
            self._global_active = False
            active = False

        return active

    @staticmethod
    def _resolve(x):
        return ray.get(x) if isinstance(x, ray.ObjectRef) else x

    def _calc_target_neighbors(self, tracks, target_world_positions):
        discovery = self._get_discovery()
        if discovery is None:
            return []

        out: List[Dict[str, Any]] = []
        for tr in (tracks or []):
            try:
                x, y = float(tr.mean[0]), float(tr.mean[2])
                tid = int(tr.track_id)
            except Exception:
                continue

            try:
                ids = ray.get(discovery.neighbors_by_position.remote(float(x), float(y)))
                ids = list(ids or [])
            except Exception:
                ids = []

            out.append({
                "target": [x, y],
                "neighbors": ids,
                "track_id": tid,
            })

        for x, y in (target_world_positions or []):
            try:
                ids = ray.get(discovery.neighbors_by_position.remote(float(x), float(y)))
                ids = list(ids or [])
            except Exception as e:
                print(f"[Track3DGlobal] neighbors_by_position failed at ({x},{y}): {e}")
                ids = []
            out.append({
                "target": [float(x), float(y)],
                "neighbors": ids,
                "track_id": None,
            })
        return out

    def _target_markers_only(self, target_world_positions):
        out = []
        for x, y in (target_world_positions or []):
            try:
                out.append({
                    "target": [float(x), float(y)],
                    "neighbors": [],
                    "track_id": None,
                })
            except Exception:
                pass
        return out

    def _make_event_id(self, ev: dict, ev_frame: int) -> str:
        if isinstance(ev, dict) and ev.get("event_id") is not None:
            return str(ev["event_id"])
        self._event_seq += 1
        cam_id = ev.get("camera_id", "static") if isinstance(ev, dict) else "static"
        event_id = f"ev:{int(ev_frame)}:{cam_id}:{self._event_seq}"
        if isinstance(ev, dict):
            ev["event_id"] = event_id
        return event_id

    def _active_session_tracks(self) -> set:
        out = set()
        for sess in self._moving_event_sessions.values():
            if not sess.get("active", True):
                continue
            out.update(sess.get("tracks") or [])
        return out

    def _prune_moving_event_sessions(self, current_frame: int):
        stale = []
        for event_id, sess in list(self._moving_event_sessions.items()):
            last = int(sess.get("last_seen_frame", sess.get("start_frame", 0)))
            miss = int(sess.get("miss_count", 0))
            if miss > self.max_miss_frames or int(current_frame) - last > max(self.max_miss_frames * 2, self.fps * 20):
                stale.append(event_id)
        for event_id in stale:
            self._moving_event_sessions.pop(event_id, None)
            print(f"[Track3DGlobal] prune moving event_session={event_id}")

    def _step_one_frame(self, tick_global_frame_index: int):
        """
        Global主体の追跡ステップ。

        方針:
        - Discoveryの近傍探索は、global trackerが持つ現在のtarget位置を基準に毎tick行う。
        - moving camera側にはevent/session状態を持たせず、指定frameの観測だけを返させる。
        - 返ってきたmoving観測とstatic eventをglobal trackerへ投入し、global trackerのtrack位置を次tickの探索中心にする。
        """
        seed_world_recogs = []
        frame_camera_poses: Dict[str, Dict[str, Any]] = {}
        anchor_global_frame_index = int(tick_global_frame_index)
        within_session = self._global_active
        observe_dist = 30.0

        # 1) このtickまでに到着したstatic eventを取り込む。
        due: List[Tuple[dict, int]] = []
        keep: List[Tuple[dict, int]] = []
        for ev, ev_frame in self._pending_events:
            if int(ev_frame) <= anchor_global_frame_index:
                due.append((ev, int(ev_frame)))
            else:
                keep.append((ev, int(ev_frame)))
        self._pending_events = keep

        for ev, ev_frame in due:
            world_recogs = ev.get("world_recogs") or []
            print(
                f"[Track3DGlobal] consume event frame={ev_frame} "
                f"count={len(world_recogs)} tick={anchor_global_frame_index}"
            )
            print("[GLOBAL_EVENT_RAW]", world_recogs[:3])

            if world_recogs:
                seed_world_recogs.extend(world_recogs)
                cam_pose = ev.get("camera_pose")
                if isinstance(cam_pose, dict):
                    aid = str(cam_pose.get("actor_id") or f"trk:{cam_pose.get('cam_id')}")
                    frame_camera_poses[aid] = cam_pose

            self._global_active = True
            self._miss_count = 0
            within_session = True

        # 2) global trackerの現在位置 + 今tickのstatic event位置を探索中心にする。
        #    ここが「target位置を更新し続けてglobal主体で追跡する」ための中心。
        target_world_positions = []
        for track in self.tracker.tracks:
            try:
                if getattr(track, "time_since_update", 999) > self.max_miss_frames:
                    continue
                target_world_positions.append([float(track.mean[0]), float(track.mean[2])])
            except Exception:
                continue

        for item in seed_world_recogs:
            try:
                target_world_positions.append([float(item[0]), float(item[2])])
            except Exception:
                pass

        print("[GLOBAL_TARGETS]", target_world_positions[:5])

        # 3) targetが無い場合はglobal trackerだけpredictして猶予期間を進める。
        if not target_world_positions:
            if not within_session:
                return False

            tracks = self.pipeline(seed_world_recogs)
            self._miss_count += 1

            if self.exporter is not None:
                timestamp = int(anchor_global_frame_index)
                fallback_targets = getattr(self, "_last_observation_positions", [])
                self.exporter.vis.remote(
                    tracks,
                    timestamp,
                    camera_poses=self._merge_camera_poses_for_export(frame_camera_poses),
                    target_neighbors=self._target_markers_only(fallback_targets),
                )

            active = self._miss_count <= self.max_miss_frames
            self._global_active = active
            print(
                f"[Track3DGlobal] tick={anchor_global_frame_index} "
                f"predict-only active={active} miss={self._miss_count}/{self.max_miss_frames} "
                f"tracks={len(self.tracker.tracks)}"
            )
            return active

        discovery = self._get_discovery()
        if discovery is None:
            tracks = self.pipeline(seed_world_recogs)
            self._global_active = self._miss_count <= self.max_miss_frames
            return self._global_active

        # 4) global target位置を基準にDiscoveryで近傍moving cameraを探索する。
        neighbor_tracks = set()
        for x, y in target_world_positions:
            try:
                ids = ray.get(discovery.neighbors_by_position.remote(float(x), float(y)))
                ids = list(ids or [])
                print(f"[NEIGHBOR_QUERY] target=({float(x):.2f},{float(y):.2f}) ids={ids}")
                for aid in ids:
                    if isinstance(aid, str) and aid.startswith("trk:"):
                        neighbor_tracks.add(aid)
            except Exception as e:
                print(f"[Track3DGlobal] neighbors_by_position failed at ({x},{y}): {e}")

        result_frame = list(seed_world_recogs)

        if neighbor_tracks:
            print(f"[Track3DGlobal] neighbor_tracks={sorted(neighbor_tracks)} tick={anchor_global_frame_index}")

            latest_refs = [call(track_name).latest_global_frame_index() for track_name in sorted(neighbor_tracks)]
            latest_values = ray.get(latest_refs)
            ready_tracks = []
            not_ready = []
            for track_name, latest in zip(sorted(neighbor_tracks), latest_values):
                if int(latest) >= anchor_global_frame_index:
                    ready_tracks.append(track_name)
                else:
                    not_ready.append(track_name)

            if not_ready:
                print(
                    f"[Track3DGlobal] skip not-ready moving frames "
                    f"anchor={anchor_global_frame_index} not_ready={sorted(not_ready)}"
                )

            video_refs = [
                call(track_name).observe_frame_for_targets(
                    anchor_global_frame_index,
                    target_world_positions,
                    observe_dist=observe_dist,
                    max_frame_skew_frames=0,
                )
                for track_name in ready_tracks
            ]
            results = ray.get(video_refs) if video_refs else []
            print(
                f"[Track3DGlobal] observe sizes="
                f"{[0 if not r else len((r.get('world_recogs') if isinstance(r, dict) else r) or []) for r in results]}"
            )

            for result in results:
                if not result:
                    continue
                if isinstance(result, dict):
                    cam_pose = result.get("camera_pose")
                    if isinstance(cam_pose, dict):
                        aid = str(cam_pose.get("actor_id") or f"trk:{cam_pose.get('cam_id')}")
                        frame_camera_poses[aid] = cam_pose
                    result_items = result.get("world_recogs") or []
                else:
                    result_items = result

                # global target位置に近いmoving観測だけを採用する。
                for item in result_items:
                    try:
                        ix = float(item[0])
                        iy = float(item[2])
                    except Exception:
                        continue

                    min_d = min(
                        (((ix - float(tx)) ** 2 + (iy - float(ty)) ** 2) ** 0.5 for tx, ty in target_world_positions),
                        default=1.0e9,
                    )
                    if min_d <= observe_dist:
                        result_frame.append(item)
                    else:
                        print(
                            f"[Track3DGlobal] drop far moving obs "
                            f"pos=({ix:.2f},{iy:.2f}) min_d={min_d:.2f} "
                            f"tick={anchor_global_frame_index}"
                        )
        else:
            print(f"[Track3DGlobal] no moving neighbors tick={anchor_global_frame_index}")

        # 5) global trackerを更新する。次tickの探索中心はここで更新されたtrack位置になる。
        tracks = self.pipeline(result_frame)

        current_observation_positions = []
        for tr in self.tracker.tracks:
            try:
                if getattr(tr, "time_since_update", 999) <= self.max_miss_frames:
                    current_observation_positions.append([float(tr.mean[0]), float(tr.mean[2])])
            except Exception:
                pass

        has_observation = bool(result_frame)
        has_live_track = bool(current_observation_positions)

        if has_observation or has_live_track:
            self._miss_count = 0
            if current_observation_positions:
                self._last_observation_positions = current_observation_positions
        else:
            self._miss_count += 1

        if self.exporter is not None:
            timestamp = int(anchor_global_frame_index)
            camera_poses = self._merge_camera_poses_for_export(
                frame_camera_poses,
                required_actor_ids=neighbor_tracks,
            )
            target_neighbors = self._calc_target_neighbors(
                tracks,
                [] if tracks else target_world_positions,
            )
            self.exporter.vis.remote(
                tracks,
                timestamp,
                camera_poses=camera_poses,
                target_neighbors=target_neighbors,
            )

        active = self._miss_count <= self.max_miss_frames
        self._global_active = active
        if not active:
            self._last_observation_positions = []

        print(
            f"[Track3DGlobal] tick={anchor_global_frame_index} "
            f"active={active} miss={self._miss_count}/{self.max_miss_frames} "
            f"tracks={len(self.tracker.tracks)} observations={len(result_frame)}"
        )
        return active

    def pipeline(self, world_xyzlhwyaw_confids, show_time=False):
        start_time = time.perf_counter()

        if not world_xyzlhwyaw_confids:
            self.tracker.predict()
            self.tracker.update([])
        else:
            cost_mat = self._match(world_xyzlhwyaw_confids)
            selected_idxs = self._reduce(cost_mat, world_xyzlhwyaw_confids)
            self._track(selected_idxs, world_xyzlhwyaw_confids)

        end_time = time.perf_counter()
        time_ms = (end_time - start_time) * 1000
        if show_time:
            print(f"global track:{time_ms:.2f}ms")

        return self.tracker.tracks