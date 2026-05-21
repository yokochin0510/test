import asyncio
import importlib
import os
import sys
import time
import traceback

import ray


@ray.remote
class TimeKeeper:
    def __init__(
        self,
        *,
        fps=5,
        idle_timeout_sec=30,
        output_path="ray/output",
        x_min=0,
        x_max=600,
        y_min=0,
        y_max=500,
    ):
        self.fps = int(fps)
        self.tick_interval_sec = 1.0 / max(1, self.fps)
        self.idle_timeout_sec = int(idle_timeout_sec)
        self.output_path = output_path
        self.active_last_seen: dict[str, float] = {}
        self.serve = None
        self.exporter = None

        self.x_min = x_min
        self.x_max = x_max
        self.y_min = y_min
        self.y_max = y_max

        self._loop_task = None
        self._gc_task = None
        self._tick_task = None
        self._tick_global_frame_index = 0
        self._latest_observed_global_frame_index = -1
        self._last_ticked_global_frame_index = -1
        self._started_from_static = False
        self._static_cameras = set()
        self._camera_roles = {}

        current_directory = os.getcwd()
        sys.path.append(current_directory)

        self.utils = importlib.import_module("utils")
        self.agent_call = importlib.import_module("src.agent_call")
        self.directory_access = importlib.import_module("src.directory_access")

    async def start(self):
        if self._loop_task is not None:
            return
        self._loop_task = asyncio.create_task(self._bootstrap())

        def _log_task_result(t: asyncio.Task):
            try:
                t.result()
            except Exception:
                traceback.print_exc()

        self._loop_task.add_done_callback(_log_task_result)

    async def _bootstrap(self):
        self.serve = ray.get_actor("AgentServe")

        exporter = self.utils.ArtifactExporter.options(
            name="exporter",
            num_cpus=0.1,
            resources={"n2-cloud": 0.001},
        ).remote(
            self.output_path,
            x_min=self.x_min,
            x_max=self.x_max,
            y_min=self.y_min,
            y_max=self.y_max,
        )
        self.exporter = exporter

        await self.serve.request.remote({
            "action": "spawn",
            "alias": "Track3DGlobal",
            "name": "global",
            "meta": {
                "location": "CLOUD"
            },
            "kwargs": {
                "fps": self.fps,
                "target_class": 5,
                "exporter": exporter,
                "max_miss_frames": self.fps * 5,
            }
        })

        self._gc_task = asyncio.create_task(self._gc_loop())
        self._tick_task = asyncio.create_task(self._tick_loop())

    async def touch_camera(self, cam_id: str, global_frame_index: int, role: str = "moving"):
        cam_id = str(cam_id)
        role = str(role)
        global_frame_index = int(global_frame_index)

        self.active_last_seen[cam_id] = time.time()
        self._camera_roles[cam_id] = role
        if role == "static":
            self._static_cameras.add(cam_id)
            self._started_from_static = True
            if global_frame_index > self._latest_observed_global_frame_index:
                self._latest_observed_global_frame_index = global_frame_index
        return True

    async def _tick_loop(self):
        while True:
            try:
                if not self._started_from_static:
                    await asyncio.sleep(self.tick_interval_sec)
                    continue

                while self._last_ticked_global_frame_index < self._latest_observed_global_frame_index:
                    self._last_ticked_global_frame_index += 1
                    await self._step_global_frame(self._last_ticked_global_frame_index)
            except Exception:
                traceback.print_exc()
            await asyncio.sleep(self.tick_interval_sec)

    async def _gc_loop(self):
        while True:
            try:
                now = time.time()
                to_kill = [
                    cid for cid, ts in list(self.active_last_seen.items())
                    if (now - ts) >= self.idle_timeout_sec
                ]

                for cid in to_kill:
                    trk_name = f"trk:{cid}"
                    ok = await self._kill_and_wait(trk_name, timeout_sec=30.0)
                    if not ok:
                        print(f"[TimeKeeper][GC] timeout waiting kill {trk_name}")
                    self.active_last_seen.pop(cid, None)
            except Exception:
                traceback.print_exc()

            await asyncio.sleep(1.0)

    async def _step_global_frame(self, global_frame_index: int):
        try:
            active_ref = self.agent_call.call("global").receive(None, global_frame_index)
            active = await active_ref
            print(f"[TimeKeeper] tick frame={global_frame_index} active={active}")
        except Exception:
            traceback.print_exc()

    async def _kill_and_wait(self, name: str, *, timeout_sec: float = 10.0, poll_sec: float = 0.05) -> bool:
        try:
            await self.serve.request.remote({"action": "kill", "name": name})
        except Exception:
            pass

        deadline = asyncio.get_running_loop().time() + timeout_sec
        while True:
            try:
                h = await self.directory_access.directory().resolve.remote(name)
            except Exception:
                return True

            if h is None:
                return True

            if asyncio.get_running_loop().time() >= deadline:
                return False

            await asyncio.sleep(poll_sec)