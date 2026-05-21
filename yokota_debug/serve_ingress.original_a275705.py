import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import base64
import json
import traceback

import ray
from ray import serve
from starlette.responses import JSONResponse


@serve.deployment(num_replicas=2, ray_actor_options={"num_cpus": 0.2})
class IngestRouter:
    def __init__(self):
        self.agent_serve = None
        self.timekeeper = None
        self.directory = None

    def _get_actor_safe(self, name: str):
        try:
            return ray.get_actor(name)
        except ValueError:
            return None

    def _ensure_runtime_handles(self):
        if self.agent_serve is None:
            self.agent_serve = self._get_actor_safe("AgentServe")
        if self.timekeeper is None:
            self.timekeeper = self._get_actor_safe("timekeeper")
        if self.directory is None:
            self.directory = self._get_actor_safe("AgentDirectory")

        missing = []
        if self.agent_serve is None:
            missing.append("AgentServe")
        if self.timekeeper is None:
            missing.append("timekeeper")
        if self.directory is None:
            missing.append("AgentDirectory")
        return missing

    async def _ensure_track(
        self,
        camera_id: str,
        role: str,
        fps: int,
        bucket: str,
        intrinsics: dict | None = None,
        detection3d: dict | None = None,
        output_dir: str = "output/test/",
        lookback_frames: int = 5,
        event_min_age: int = 1,
        target_class: int = 5,
    ) -> str:
        name = f"trk:{camera_id}"
        existing = await self.directory.resolve.remote(name)
        if existing is not None:
            return name

        intrinsics = intrinsics or {}
        detection3d = detection3d or {}

        loc = "CLOUD" if role == "static" else "MEC"

        await self.agent_serve.request.remote({
            "action": "spawn",
            "alias": "Track3D",
            "name": name,
            "meta": {
                "location": loc,
            },
            "kwargs": {
                "video_path": "",
                "annotation_path": "",
                "focal_len_tgt": float(intrinsics.get("focal_len_tgt", 1195.347674374848)),
                "cx": float(intrinsics.get("cx", 640.0)),
                "cy": float(intrinsics.get("cy", 360.0)),
                "img_width": int(intrinsics.get("img_width", 1280)),
                "img_height": int(intrinsics.get("img_height", 720)),
                "det_3d_near_z_th": float(detection3d.get("det_3d_near_z_th", 4.0)),
                "det_3d_far_z_th": float(detection3d.get("det_3d_far_z_th", 100.0)),
                "det_3d_score_th": float(detection3d.get("det_3d_score_th", 0.09)),
                "fps": int(fps),
                "cam_id": str(camera_id),
                "bucket": bucket,
                "output_dir": output_dir,
                "role": role,
                "start_sec": None,
                "target_class": int(target_class),
                "event_min_age": int(event_min_age),
                "lookback_frames": int(lookback_frames),
            },
        })
        return name

    async def __call__(self, request):
        try:
            missing = self._ensure_runtime_handles()
            if missing:
                return JSONResponse(
                    {
                        "ok": False,
                        "retryable": True,
                        "error": f"missing runtime actors: {missing}",
                    },
                    status_code=503,
                )

            ctype = request.headers.get("content-type", "")
            meta = None
            intrinsics = None
            detection3d = None
            output_dir = "output/test/"
            bucket = ""
            event_min_age = 1
            target_class = 5

            if "multipart/form-data" in ctype:
                form = await request.form()

                camera_id = str(form["camera_id"])
                role = str(form.get("role", "moving"))
                global_frame_index = int(form["global_frame_index"])
                frame_name = str(form.get("frame_name") or f"cam_{camera_id}/{global_frame_index:04d}.jpg")
                fps = int(form.get("fps", 5))
                lookback_frames = int(form.get("lookback_frames", 5))
                bucket = str(form.get("bucket", ""))
                event_min_age = int(form.get("event_min_age", 1))
                target_class = int(form.get("target_class", 5))

                raw = await form["image"].read()
                frame_ref = ray.put(raw)

                if "meta" in form and form["meta"]:
                    meta = json.loads(form["meta"])
                if "intrinsics" in form and form["intrinsics"]:
                    intrinsics = json.loads(form["intrinsics"])
                if "detection3d" in form and form["detection3d"]:
                    detection3d = json.loads(form["detection3d"])
                if "output_dir" in form and form["output_dir"]:
                    output_dir = str(form["output_dir"])

            else:
                body = await request.json()

                camera_id = str(body["camera_id"])
                role = str(body.get("role", "moving"))
                global_frame_index = int(body["global_frame_index"])
                frame_name = str(body.get("frame_name") or f"cam_{camera_id}/{global_frame_index:04d}.jpg")
                fps = int(body.get("fps", 5))
                lookback_frames = int(body.get("lookback_frames", 5))
                bucket = str(body.get("bucket", ""))
                event_min_age = int(body.get("event_min_age", 1))
                target_class = int(body.get("target_class", 5))

                if "image_bytes_b64" not in body:
                    return JSONResponse(
                        {"ok": False, "error": "image_bytes_b64 required for json mode"},
                        status_code=400,
                    )

                raw = base64.b64decode(body["image_bytes_b64"])
                frame_ref = ray.put(raw)

                meta = body.get("meta")
                intrinsics = body.get("intrinsics")
                detection3d = body.get("detection3d")
                output_dir = str(body.get("output_dir", output_dir))

            track_name = await self._ensure_track(
                camera_id=camera_id,
                role=role,
                fps=fps,
                bucket=bucket,
                intrinsics=intrinsics,
                detection3d=detection3d,
                output_dir=output_dir,
                lookback_frames=lookback_frames,
                event_min_age=event_min_age,
                target_class=target_class,
            )

            await self.timekeeper.touch_camera.remote(camera_id, global_frame_index, role)

            from src.agent_call import call

            result = await call(track_name).ingest_frame(
                global_frame_index=global_frame_index,
                frame_ref=frame_ref,
                meta=meta,
                frame_name=frame_name,
            )

            return JSONResponse(
                {
                    "ok": True,
                    "track": track_name,
                    "result": result,
                },
                status_code=202,
            )

        except Exception as e:
            traceback.print_exc()
            return JSONResponse(
                {
                    "ok": False,
                    "retryable": True,
                    "error": str(e),
                },
                status_code=503,
            )


ingress_app = IngestRouter.bind()