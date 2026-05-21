#!/usr/bin/env python3
"""
scheduler.py – Placement & Migration controller
===================================================
This Ray *detached* actor plays two roles:
1. **Spawner** – decides which physical ``NodeActor`` should host a newly
   requested agent and spawns it (similar to a Kubernetes scheduler).
2. **Re‑scheduler** – periodically evaluates current placement vs. policy
   (bin‑packing, fairness, mobility‑aware, …) and triggers cold migrations by
   recreating the agent on a new node with same name

agents must mix‑in ``Migratable`` so they can export / restore state.
"""
import asyncio
import inspect
import importlib
from collections.abc import Mapping
from typing import Dict, Union,List,Any
import ray
from .scheduler_policy import NodeLoad, Entry, PolicyBase, get_policy_class
import time


PolicySpec = Union[str, Mapping[str, Any]]  

# ---------------------------------------------------------------------------
# Main controller
# ---------------------------------------------------------------------------
@ray.remote
class Scheduler:  
    """Placement & migration controller for *Migratable* agents."""

    # ---------------- constructor ----------------
    def __init__(
        self,
        ctrl: ray.actor.ActorHandle,
        *,
        tick_sec: int = 5,
        policy: Union[PolicySpec, List[PolicySpec]] = "binpack",
    ):
        self.ctrl = ctrl
        self.tick_sec = tick_sec

        # bookkeeping: agent_name -> (node_id, spec)
        self.agents: Dict[str, Entry] = {}

        # in-flight spawn tracking: node_id -> pending count
        self._inflight: Dict[str, int] = {}

        # create policy chain (can be list for composition)
        self._policies: List[PolicyBase] = self._build_policies(policy)

    # ------------------------------------------------------------------
    # Public API – spawning & dash
    # ------------------------------------------------------------------   
    async def spawn(self, cls_name: str, name: str, *args, meta=None, **kwargs):
        # 既に同名のエージェントが存在する場合はスキップ
        if name in self.agents:
            existing_node = self.agents[name].node_id
            print(f"[SKIP] Agent '{name}' already exists on node '{existing_node}'. Skipping spawn.")
            return None

        # 配置用メタは kwargs と分離して保持
        meta = dict(meta) if meta else {}

        nodes = await self.ctrl.list_nodes.remote()
        for _ in range(len(nodes)):  # ノード数分まで試行
            load = await self._snapshot_load()
            tgt_nid = self._policies[0].place(nodes, load, agents=self.agents, meta=meta)
            node = await self.ctrl.get_node_handle.remote(tgt_nid)

            # in-flight カウントを加算
            self._inflight[tgt_nid] = self._inflight.get(tgt_nid, 0) + 1
            try:
                handle = await node.spawn_agent.remote(cls_name, name, *args, **kwargs)
                now = time.time()
                self.agents[name] = Entry(
                    node_id=tgt_nid,
                    ts=now,
                    meta=meta
                )
                return handle
            except RuntimeError as e:
                if "capacity reached" in str(e):
                    nodes.remove(tgt_nid)
                    if not nodes:
                        raise
                    continue
                raise
            finally:
                # spawn 完了/失敗いずれでも in-flight を減算
                self._inflight[tgt_nid] = max(0, self._inflight.get(tgt_nid, 0) - 1)
        raise RuntimeError("No node could host the agent")
    
    async def destroy(self, agent_name: str):
        entry = self.agents.pop(agent_name)
        node = await self.ctrl.get_node_handle.remote(entry.node_id)
        await node.destroy_agent.remote(agent_name)

    async def migrate(self, name: str, to_node_id: str):
        if name not in self.agents:
            raise KeyError(f"{name} is not managed by scheduler")

        if to_node_id not in await self.ctrl.list_nodes.remote():
            raise ValueError(f"unknown node_id: {to_node_id}")

        if self.agents[name].node_id == to_node_id:
            return False

        await self._migrate_agent(name, to_node_id)
        return True

    async def update_priority(self, name: str, new_value: int):
        self.agents[name].meta["priority"] = new_value

        # 即時 tick を投げる（migrate する）
        asyncio.create_task(self._tick())

        return True

    # ------------------------------------------------------------------
    # Internal – rebalance loop
    # ------------------------------------------------------------------
    async def _rebalance_loop(self):
        while True:
            try:
                await self._tick()
            except Exception as exc:  # pragma: no cover
                print("[WARN] Rebalance failed:", exc)
            await asyncio.sleep(self.tick_sec)

    async def _tick(self):
        load = await self._snapshot_load()
        migrations: Dict[str, str] = {}
        # aggregate migrations suggested by all policies (later ones can override)
        for pol in self._policies:
            mig = pol.decide(load, self.agents)
            if inspect.isawaitable(mig):
                mig = await mig
            migrations.update(mig)
        for wname, new_nid in migrations.items():
            entry = self.agents[wname]   # Entry を NamedTuple → dataclass に変更したため修正
            cur_nid = entry.node_id
            if new_nid == cur_nid:
                continue
            await self._migrate_agent(wname, new_nid)

    async def _migrate_agent(self, name: str, new_nid: str):
        cur_nid   = self.agents[name].node_id
        old_node = await self.ctrl.get_node_handle.remote(cur_nid)

        spec     = await old_node.get_agent_spec.remote(name)
        alias, args, kwargs = spec

        new_node = await self.ctrl.get_node_handle.remote(new_nid)
        await new_node.spawn_agent.remote(alias, name, *args, **kwargs)

        # 新しい配置をブックキープ
        old_meta = self.agents[name].meta or {}
        self.agents[name] = Entry(node_id=new_nid, ts=time.time(), meta=old_meta)
        new_entry = Entry(
            node_id=new_nid,
            ts=time.time(),
            meta=old_meta
        )
        self.agents[name] = new_entry

        """
        # ---- デバッグ用ログ（normalized は Entry.priority() で読める） ----
        raw_prio = old_meta.get("priority")
        norm_prio = new_entry.priority()

        print(
            f"[MIGRATE] {name}: {cur_nid} -> {new_nid} "
            f"(priority_raw={raw_prio}, normalized={norm_prio})"
        )
        """
        print(f"[MIGRATE] {name}: {cur_nid} -> {new_nid}")


    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    async def _snapshot_load(self) -> NodeLoad:
        load: NodeLoad = {}
        node_ids: List[str] = await self.ctrl.list_nodes.remote()
        for nid in node_ids:
            h = await self.ctrl.get_node_handle.remote(nid)
            used = len(await h.list_children.remote())
            # in-flight 分を加算して実効使用数とする
            inflight = self._inflight.get(nid, 0)
            capacity = await h.capacity.remote() if hasattr(h, "capacity") else 1
            load[nid] = {"used": used + inflight, "capacity": capacity, "handle": h}
        return load

    def _build_policies(self, spec) -> List[PolicyBase]:
        """spec = str | dict | list[...]"""
        entries = spec if isinstance(spec, list) else [spec]
        policies: list[PolicyBase] = []

        for item in entries:
            # --- 1) 正規化 ----------------------------------------------------
            if isinstance(item, str):            # 旧来フォーマット
                name, args, kwargs = item, (), {}
            elif isinstance(item, Mapping):
                name  = item.get("name") or next(iter(item))   # fallback: {"BinPack": {...}}
                args  = tuple(item.get("args", ()))
                kwargs= dict(item.get("kwargs", {}))
            else:
                raise TypeError(f"Unsupported policy spec: {item!r}")

            # --- 2) クラス解決 -------------------------------------------------
            try:
                cls = get_policy_class(name)      # レジストリから検索
            except KeyError:
                # "module:Class" または "module.Class" でフォールバック
                mod, cls_name = (name.split(":", 1) if ":" in name
                                else name.rsplit(".", 1))
                module = importlib.import_module(mod)
                try:
                    cls = getattr(module, cls_name)
                except AttributeError:
                    raise ImportError(f"{cls_name} not found in {mod}")
            if not issubclass(cls, PolicyBase):
                raise TypeError(f"{cls.__name__} must inherit PolicyBase")

            # --- 3) インスタンス化 --------------------------------------------
            policies.append(cls(*args, **kwargs))
        return policies

    
    def set_policy(self, spec) -> list:
        """動的にポリシーチェーンを差し替える。返り値はクラス名リスト。"""
        self._policies = self._build_policies(spec)
        return [p.__class__.__name__ for p in self._policies]

    def ready(self):
        # ポリシーチェーンが初期化されているか
        return bool(self._policies)
    
    # ---------------------------------------------------------------
    # 全 Agent を一括で kill して名簿も空にする
    # ---------------------------------------------------------------
    async def flush(self) -> int:
        """
        Kill every known Agent and return the number killed.
        """
        if not self.agents:
            return 0

        # ① エージェントごとに NodeHandle を集め
        #    {node_id: [name, ...]} の辞書にまとめる
        bucket: Dict[str, list[str]] = {}
        for name, entry in self.agents.items():
            bucket.setdefault(entry.node_id, []).append(name)

        # ② 各 Node で destroy_agent(name) を並列実行
        async def flush_on(node_id: str, names: list[str]):
            node = await self.ctrl.get_node_handle.remote(node_id)
            await asyncio.gather(*[
                node.destroy_agent.remote(n) for n in names
            ])

        await asyncio.gather(*[
            flush_on(nid, names) for nid, names in bucket.items()
        ])

        # ③ ローカル名簿をクリアして終了
        killed = len(self.agents)
        self.agents.clear()
        return killed
