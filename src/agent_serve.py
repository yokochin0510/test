"""
src/agent_serve.py
──────────────────
* AgentServe = 入口兼 “創造主”
* 起動時に Directory / Controller(Nodes) / Scheduler を生成
* request() で Scheduler へ委譲
"""

import ray, yaml,importlib
import os
from pathlib import Path
from typing import Any

from .agent_directory import AgentDirectory
from .agent_discovery import AgentDiscovery
from .controller      import Controller
from .scheduler       import Scheduler

import asyncio



@ray.remote
class AgentServe:
    """外部 API → 内部 Scheduler/Controller に橋渡しする窓口."""
    def __init__(self, config: "dict | str"):
        # 文字列ならパス or YAML 文字列を判定
        if isinstance(config, str):
            if os.path.exists(config):                 # → ファイルパス
                self.cfg = yaml.safe_load(Path(config).read_text())
            else:                                    
                raise ValueError(f"not exist config: {config}")
        else:                                        # dict ならそのまま
            self.cfg = config              

    # ────────────────────────────────────────────
    # Public API
    # ────────────────────────────────────────────
    async def run(self):
        async def _get_or_create(actor_cls, name: str, *a, **kw):
            try:
                handle = ray.get_actor(name)
            except ValueError:
                # 管理系をどこに配置しリソースをどれだけ割り当てるか未定。一旦検証中cpu=0にしておく
                handle = actor_cls.options(name=name,num_cpus=0,resources={"ray-head": 0.001}).remote(*a, **kw)
            
            await handle.ready.remote()
            return handle

        self.ctrl = await _get_or_create(Controller,  "Controller", self.cfg)       
        self.dir = await _get_or_create(AgentDirectory, "AgentDirectory")
        disc_cfg = self.cfg.get("discovery", {})
        disc_kwargs = {k: v for k, v in disc_cfg.items() if k != "strategy"}
        self.disc = await _get_or_create(AgentDiscovery,"AgentDiscovery",strategy=disc_cfg.get("strategy", "geo_grid"), **disc_kwargs)
        self.sched = await _get_or_create(Scheduler,"Scheduler",ctrl=self.ctrl,policy=self.cfg["scheduler"]["policy"],tick_sec=self.cfg["scheduler"]["tick_sec"])

        # rebalance ループを fire-and-forget
        _ = self.sched._rebalance_loop.remote()


    async def request(self, payload: dict[str, Any]):
        """payload = {"action": "...", ...}"""
        action = payload.get("action")
        if action == "spawn":
            return await self._spawn(payload)
        elif action == "kill":
            return await self._kill(payload)
        elif action == "migrate":
            return await self._migrate(payload)
        elif action == "flush":
            return await self._flush()
        elif action == "update_priority":     # ← 追加
            return await self._update_priority(payload)
        else:
            raise ValueError(f"unknown action: {action}")
        
    def ready(self):
        return True

    # -------- internal helpers ------------------
    async def _spawn(self, p):
        alias, name = p["alias"], p["name"]
        args, kw    = p.get("args", []), p.get("kwargs", {})
        meta = p.get("meta")
        # alias が "module:Class" 形式なら自動 import
        if ":" in alias:
            mod_path, cls_name = alias.split(":")
            importlib.import_module(mod_path)
            alias = cls_name                     # "Echo" などに置換
        return await self.sched.spawn.remote(alias, name, *args, meta=meta, **kw)

    async def _kill(self, p):
        return await self.sched.destroy.remote(p["name"])

    async def _migrate(self, p):
        return await self.sched.migrate.remote(p["name"], p["to_node_id"])
    

    async def _flush(self):
        n = await self.sched.flush.remote()     # ← ここで全 Agent kill
        print(f"[Flush] {n} agents terminated.")
        # 必要なら Scheduler 自体を kill するなら ray.kill(self.sched)
        return n

    def _update_priority(self, msg):
        name = msg["name"]
        prio = msg["priority"]
        return self.sched.update_priority.remote(name, prio)
