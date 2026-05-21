import ray
import time
from math import ceil
from importlib import import_module
from typing import Set, Dict, Optional, List, Any, Tuple
from .agent_call import call
from ray.util.placement_group import placement_group, remove_placement_group
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy
import asyncio

@ray.remote
class Node:
    """Virtual Node actor that represents one logical/physical resource bucket.

    * **node_id** – unique label (e.g. "n1") used as Ray *custom resource* tag.
    * **capacity** – max number of child agents allowed to be hosted on this node.

    The actor keeps track of its children so that the *Scheduler* can query
    current utilisation via ``list_children``.  Because Ray only exposes methods
    (not attributes) through ``.remote()``, helper RPCs ``list_children`` and
    ``capacity`` are provided.
    """

    # ------------------------------------------------------------------
    # constructor / basic state
    # ------------------------------------------------------------------
    def __init__(self, node_id: str, capacity: int, module_map: Dict[str, str], pg_cfg: Optional[Dict[str, Any]] = None):
        self.node_id: str = node_id
        self._capacity: int = capacity
        self._children: Set[str] = set()
        self._neighbors: Dict[str, float] = {}
        self._cache: Dict[str, ray.actor.ActorClass] = {}
        self._specs:   Dict[str, tuple] = {}
        self._modules   = module_map

        self._pg_cfg = (pg_cfg or {})
        self._pg_cfg.setdefault("enable", False)        # 自動PG配置を使うか
        self._pg_cfg.setdefault("policy", "binpack")    # "binpack" | "spread"
        self._pg_cfg.setdefault("spec", {"cpu": 1})
        self._pg_cfg.setdefault("create_if_full", True) # 選んだPGが満杯なら新規PGを作るか

        # warm/min 周り
        self._pg_cfg.setdefault("warm_cap", 0)         # 常に確保したい「空PG」個数
        self._pg_cfg.setdefault("pg_max", 1)            # PG(=Pod) の上限
        self._pg_cfg.setdefault("pg_min", 1)            # PG(=Pod) の下限

        self._pg_cfg.setdefault("log_mig", True)

        # pg state
        self._pgs = {}              # pg_name -> {"pg": PG, "occupancy": int, "created_at": ts,
                                    #             "idle_since": Optional[ts], "last_activity": ts}
        self._pg_assign = {}        # agent_name -> pg_name        
        self._pg_seq = 0            # 自動生成PGの連番
        self._local_migrating: Dict[str, Dict[str, Any]] = {}  # name -> {"src": pg, "dst": pg, "started_at": ts}
        self._pending_children: Set[str] = set()   # spawn 完了前の child 名
        self._pg_pending: Dict[str, int] = {}      # pg_name -> 予約済み spawn 数

        # pgごとagents cap
        pg_max = int(self._pg_cfg.get("pg_max", 1))       
        auto = ceil(self._capacity / pg_max)
        self._pg_cfg.setdefault("agents_per_pg", auto)

        # スケールイン設定
        si = self._pg_cfg.setdefault("scale_in", {})
        si.setdefault("enabled", True)
        si.setdefault("idle_ttl_sec", 10)        # 空になってからの最短待機
        si.setdefault("cooldown_sec", 10)        # 直近のスケール変化直後は消さない
        si.setdefault("min_pg_age_sec", 10)      # 作り立てPGはすぐ消さない
        si.setdefault("rate_limit", 1)           # 1回のGCで消してよいPG数

        # post schedule
        opt = self._pg_cfg.setdefault("post_optimize", {})
        opt.setdefault("max_occ", 0.8)   
        opt.setdefault("min_occ", 0.5)   
        opt.setdefault("max_moves", 1)  

        # pg_minとwarm_capを満たすpg事前展開
        if bool(self._pg_cfg.get("enable", False)):
            try:
                self._reconcile_pg_pool()
            except Exception as e:
                print(f"failed create pg in init: {e}")

    # ------------------------------------------------------------------
    # neighbour management (optional, for distance‑aware placement)
    # ------------------------------------------------------------------
    def add_neighbor(self, neighbor_id: str, distance: float):
        """Register an *undirected* edge to *neighbor_id* along with distance."""
        self._neighbors[neighbor_id] = distance

    def list_neighbors(self) -> Dict[str, float]:
        return self._neighbors.copy()

    # ------------------------------------------------------------------
    # child agent management
    # ------------------------------------------------------------------
    def list_children(self) -> List[ray.actor.ActorHandle]:
        """Return **handles** of all resident child agents."""
        return list(self._children)

    def capacity(self) -> int:
        """Expose max capacity so that the Scheduler can compute utilisation."""
        return self._capacity

    def _effective_children_count(self) -> int:
        """確定済み + spawn 完了待ち child 数。"""
        return len(self._children) + len(self._pending_children)

    def _pg_used(self, pg_name: str) -> int:
        info = self._pgs.get(pg_name)
        if not info:
            return 0
        return int(info["occupancy"]) + int(self._pg_pending.get(pg_name, 0))

    async def spawn_agent(self, alias: str, name: str, *args, **kw):
        # --- internal-only knobs (used by local migration/optimizer) ---
        _force_pg: Optional[str] = kw.pop("_force_pg", None)          # 強制配置 PG
        _ignore_capacity: bool   = bool(kw.pop("_ignore_capacity", True))  # 一時的に cap 無視
        reserved_pg: Optional[str] = None

        # 1) import 可能かチェック
        if alias not in self._modules:
            raise RuntimeError(f"{alias} not supported on {self.node_id}")
        
        # 2) キャッシュ or 動的 import
        if alias not in self._cache:                      # 初回だけ
            module_path = self._modules[alias]
            module      = import_module(module_path)            
            try:
                remote_cls = getattr(module, alias)  
            except KeyError:
                raise RuntimeError(f"{alias} not decorated with @agent")

            self._cache[alias] = remote_cls               # キャッシュ
        remote_cls = self._cache[alias]

        # 3) 容量チェック & spawn
        if self._effective_children_count() >= self._capacity and not _ignore_capacity:
            raise RuntimeError(f"{self.node_id} capacity reached")

        self._pending_children.add(name)
        try:
            # 4) PG 自動配置が有効なら、ポリシーに従って PG を選ぶ（無ければ作る）
            pg = None
            if bool(self._pg_cfg.get("enable", False)):
                if _force_pg is not None:
                    # 明示 PG をそのまま使う（満杯なら例外）
                    if _force_pg not in self._pgs:
                        raise RuntimeError(f"pg '{_force_pg}' not found on {self.node_id}")
                    per = int(self._pg_cfg.get("agents_per_pg", 1))
                    if self._pg_used(_force_pg) >= per:
                        raise RuntimeError(f"pg '{_force_pg}' is full")
                    pg = _force_pg
                else:
                    policy = self._pg_cfg.get("policy", "binpack")
                    try:
                        pg = self._pick_pg(policy)
                    except RuntimeError:
                        if self._can_create_pg():
                            pg = self._create_pg_auto()

            # pg指定があればoptsに追加していく
            # PG 使用時: scheduling_strategy が配置先を決めるのでカスタムリソース不要
            # PG 未使用時: カスタムリソースで配置先ノードを指定
            opts = dict(num_cpus=0.0, memory=0)
            if pg is not None:
                info = self._pgs.get(pg)
                if not info:
                    raise RuntimeError(f"pg '{pg}' not found on {self.node_id}")
                per = int(self._pg_cfg.get("agents_per_pg", 1))
                if self._pg_used(pg) >= per:
                    if _force_pg is not None:
                        raise RuntimeError(f"pg '{pg}' is full")
                    elif bool(self._pg_cfg.get("create_if_full", True)) and self._can_create_pg():
                        pg = self._create_pg_auto()
                        info = self._pgs[pg]
                    else:
                        pg = None
                        info = None
                if info is not None:
                    reserved_pg = pg
                    self._pg_pending[pg] = self._pg_pending.get(pg, 0) + 1
                    opts["scheduling_strategy"] = PlacementGroupSchedulingStrategy(
                        placement_group=info["pg"],
                        placement_group_bundle_index=0,
                        placement_group_capture_child_tasks=True,
                    )
            else:
                opts["resources"] = {self.node_id: 0.001}

            # spawn
            agent_handle = await remote_cls.options(**opts).spawn(
                name, self.node_id, *args, **kw
            )

            self._pending_children.discard(name)
            self._children.add(name)
            self._specs[name] = (alias, args, kw)

            # PG 占有の記録
            if reserved_pg is not None:
                self._pg_pending[reserved_pg] = max(0, self._pg_pending.get(reserved_pg, 1) - 1)
                if self._pg_pending[reserved_pg] == 0:
                    self._pg_pending.pop(reserved_pg, None)
                self._pg_assign[name] = reserved_pg
                self._pgs[reserved_pg]["occupancy"] += 1
                self._pgs[reserved_pg]["idle_since"] = None

                now = time.time()
                self._pgs[reserved_pg]["last_activity"] = now
            
            # 配置“後”に、(used + warm_cap) を満たす PG 数まで前倒し増設
            if bool(self._pg_cfg.get("enable", False)):
                try:
                    self._reconcile_pg_pool()
                except Exception:
                    pass

            return agent_handle
        except Exception:
            self._pending_children.discard(name)
            if reserved_pg is not None:
                self._pg_pending[reserved_pg] = max(0, self._pg_pending.get(reserved_pg, 1) - 1)
                if self._pg_pending[reserved_pg] == 0:
                    self._pg_pending.pop(reserved_pg, None)
            raise
    
    async def destroy_agent(self, name: str):
        """Scheduler 専用: 子 Agent を kill しキャパを解放。"""
        if name not in self._children:
            raise KeyError(f"{name} not on {self.node_id}")
        
        await call(name).kill()
        self.unregister_child(name)
       
    def unregister_child(self, name: str):
        # ローカルマイグレーション中なら「元 PG」を減算してから assign を切替える
        if name in self._local_migrating:
            src = self._local_migrating[name]["src"]
            if src in self._pgs:
                self._pgs[src]["occupancy"] = max(0, self._pgs[src]["occupancy"] - 1) # occupancy減算
                if self._pg_used(src) == 0:
                    now = time.time()
                    self._pgs[src]["idle_since"] = now
                    self._pgs[src]["last_activity"] = now
            self._local_migrating.pop(name, None)
        else:
            self._children.discard(name)
            self._specs.pop(name, None)

            # 通常の削除（assign を見てその PG を減算）
            pg = self._pg_assign.pop(name, None)
            if pg and pg in self._pgs:
                self._pgs[pg]["occupancy"] = max(0, self._pgs[pg]["occupancy"] - 1)
                if self._pg_used(pg) == 0:
                    now = time.time()
                    self._pgs[pg]["idle_since"] = now
                    self._pgs[pg]["last_activity"] = now

    def get_agent_spec(self, name: str):
        """Scheduler 専用： alias, args, kwargs を返す"""
        return self._specs[name]
    
    def set_pg_policy(self, policy: str):
        """PG 配置ポリシーを動的に変更する ('binpack' | 'spread')。"""
        self._pg_cfg["policy"] = policy
        return policy

    def ready(self):
        return True

    # ---------- [PG] basic management API ----------
    async def maintenancec_pg_loop(self):
        itv = float(self._pg_cfg.get("janitor", {}).get("interval_sec", 5.0))
        self._janitor_on = True

        while self._janitor_on:
            try:
                _ = self._maintenance(force=True)
            except Exception as e:
                print(f"[Node:{self.node_id}] janitor error: {e}")
            await asyncio.sleep(itv)

    def _maintenance(self, *, force: bool = False) -> dict:
        out = {}
        # PG ready状態の更新
        out["ready_update"] = self._refresh_pg_ready()
        # GC（idle_ttl/cooldown/min_age/target_pg_countを尊重）
        out["gc"] = self.gc_pgs()
        return out

    # メンテループの中でPG readyを反映（ブロックしない）
    def _refresh_pg_ready(self) -> dict:
        now_ready = []
        for name, info in self._pgs.items():
            if info.get("ever_ready"):
                continue

            # 未ready
            ref = info.get("ready_ref")
            if not ref:
                continue
            done, _ = ray.wait([ref], timeout=0.0)  # 非ブロッキングで確認
            if done:
                info["ever_ready"] = True
                info["first_ready_at"] = time.time()
                # 空のまま ready になったPGは idle_since を ready 時刻に更新
                if int(info.get("occupancy", 0)) == 0:
                    info["idle_since"] = info["first_ready_at"]
                now_ready.append(name)
        return {"now_ready": now_ready}

    def list_pgs(self) -> dict:
        """Return {pg: {capacity, used}} with capacity = agents_per_pg."""
        per = int(self._pg_cfg.get("agents_per_pg", 1))
        return {k: {"capacity": per, "used": v["occupancy"]} for k, v in self._pgs.items()}

    def pick_pg(self, exclude: Optional[str] = None) -> str:
        """Kept for compatibility; now identical to _pick_pg('spread')."""
        return self._pick_pg("spread")
    
    # --------- helper -----------------------------------
    def _pick_pg(self, policy: str = "binpack", exclude: Optional[str] = None) -> str:
        """agents_per_pg を満たす『空きあり PG』から選ぶ。無ければ RuntimeError。"""
        if not self._pgs:
            raise RuntimeError("no placement groups on this node")
        per = int(self._pg_cfg.get("agents_per_pg", 1))
        stats = []
        for name, info in self._pgs.items():
            if exclude and name == exclude:
                continue            
            used = self._pg_used(name)
            cap  = per
            if used < cap:
                stats.append((name, used, cap))
        if not stats:
            raise RuntimeError("no PG with free agent slots")
        if policy == "spread":
            name, _, _ = min(stats, key=lambda t: t[1] / max(1, t[2]))   # 使用率が低い＝ばらす
        else:
            name, _, _ = max(stats, key=lambda t: t[1] / max(1, t[2]))   # 使用率が高い＝詰める
        return name

    def _create_pg(self, pg_name: str, *, bundles: int = 1) -> Dict[str, int]:
        """Create a PG (1PG=1bundle固定). Returns {"pg": name, "bundles": 1}."""
        if pg_name in self._pgs:
            return {"pg": pg_name, "bundles": 1}

        # 指定specでPG確保
        spec = self._pg_cfg["spec"]
        spec[self.node_id] = 0.001
        pg = placement_group(bundles=[spec],strategy="PACK")

        now = time.time()
        self._pgs[pg_name] = {
                "pg": pg, 
                "occupancy": 0,
                "created_at": now,
                "idle_since": now,     # 0体なので "空になった時刻" = now
                "last_activity": now,  # spawn/destroyが起きた時刻を更新
                "ready_ref": pg.ready(),    # 非同期に ready になる
                "ever_ready": False,        # まだ実資源は確保されていない
                "first_ready_at": None,                        
            }
        return {"pg": pg_name, "bundles": 1}        

    def gc_pgs(self) -> dict:
        """空PGのうち、条件を満たすものを最大 rate_limit 個まで削除。"""
        if not self._pg_cfg.get("scale_in", {}).get("enabled", True):
            return {"deleted": []}
        si = self._pg_cfg["scale_in"]
        now = time.time()
        target_pg = self._target_pg_count()
        idle_ttl = float(si.get("idle_ttl_sec", 30))
        cooldown = float(si.get("cooldown_sec", 30))
        min_age  = float(si.get("min_pg_age_sec", 30))
        rate     = int(si.get("rate_limit", 1))

        # 候補: occupancy==0 のPG
        candidates = []
        for name, info in self._pgs.items():
            if self._pg_used(name) > 0:
                continue
            # 一度も ready になってない PG は GC しない
            if not info.get("ever_ready", False):

                continue                
            # min PG を割らない
            if len(self._pgs) - len(candidates) <= target_pg:
                break
            # 生成直後 or 直近アクティビティ直後 は不可
            if now - info["created_at"] < min_age:
                continue
            if now - info["last_activity"] < cooldown:
                continue
            # 空になってからの待機（Idle TTL）
            if info["idle_since"] is None or now - info["idle_since"] < idle_ttl:
                continue
            candidates.append(name)

        # 古い順に詰める（長く空のものから消す）
        candidates.sort(key=lambda n: self._pgs[n]["idle_since"] or 0.0)
        deleted = []
        for n in candidates[:rate]:
            self._delete_pg(n)  # 既存の削除API（occupancy==0を前提）
            deleted.append(n)
        return {"deleted": deleted, "remain": len(self._pgs)}

    def _delete_pg(self, pg_name: str) -> bool:
        info = self._pgs.get(pg_name)
        if not info: return False
        if self._pg_used(pg_name) > 0:
            # refuse while bundles are occupied
            return False
        remove_placement_group(info["pg"])
        self._pgs.pop(pg_name, None)
        return True

    # 自動命名でPGを1つ作る
    def _create_pg_auto(self) -> str:
        self._pg_seq += 1
        name = f"pg-{self.node_id}-{self._pg_seq}"
        self._create_pg(
            name,
            bundles=1
        )
        return name

    def _can_create_pg(self) -> bool:
        """pg_max を尊重して増設可能か判定。"""
        target = self._target_pg_count()
        return len(self._pgs) < target

    # ---- 余剰エージェント枠(warm_cap)ベースで PG を前倒し確保 ----
    def _target_pg_count(self) -> int:
        per   = int(self._pg_cfg.get("agents_per_pg", 1))
        used  = self._effective_children_count()         # 現在の稼働 + spawn 完了待ち
        warm  = int(self._pg_cfg.get("warm_cap", 0))      # 余剰として常時確保したいエージェント枠
        cap_target = used + warm                          # 余剰込みの目標キャパ
        target = ceil(cap_target / max(1, per))           # 何PG必要か
        return min(int(self._pg_cfg.get("pg_max", 1)), max(int(self._pg_cfg.get("pg_min", 1)), target))

    def _reconcile_pg_pool(self) -> dict:
        """不足分があれば PG を追加（削除は gc_pgs に委譲）。"""
        target = self._target_pg_count()
        created = []
        while len(self._pgs) < target:
            created.append(self._create_pg_auto())
        return {"target": target, "created": created, "total": len(self._pgs)}


    # --------- local migration / optimizer ---------------------------
    def _agents_in_pg(self, pg_name: str) -> List[str]:
        return [a for a, p in self._pg_assign.items() if p == pg_name]

    def _pg_occupancy(self, pg_name: str) -> int:
        return self._pg_used(pg_name)

    def migrate_local(self, name: str, to_pg: Optional[str] = None, *, policy: str = "binpack") -> Dict[str, Any]:
        """同一 Node 内で name を別 PG に移動（同名再 spawn → Migratable が引継ぎ）"""
        if name not in self._children:
            raise KeyError(f"{name} not on {self.node_id}")
        src = self._pg_assign.get(name)
        if not bool(self._pg_cfg.get("enable", False)) or src is None:
            return {"moved": False, "reason": "pg-disabled-or-unknown"}

        # 移動先 PG を決定
        if to_pg is None:
            to_pg = self._pick_pg(policy, exclude=src)
        if to_pg == src:
            return {"moved": False, "reason": "same-pg"}

        per = int(self._pg_cfg.get("agents_per_pg", 1))
        if self._pg_occupancy(to_pg) >= per:
            return {"moved": False, "reason": "dest-full"}

        if name in self._local_migrating:
            return {"moved": False, "reason": "already-migrating"}

        alias, args, kw = self._specs[name]
        # ここでは assign を書き換えない。まず「移動中」を記録し、先に dst の占有を+1する。
        self._local_migrating[name] = {"src": src, "dst": to_pg, "started_at": time.time()}

        try:
            # capacity 超過を一時許容しつつ、移動先 PG を強制
            self.spawn_agent(alias, name, *args, _force_pg=to_pg, _ignore_capacity=True, **kw)
            # donor 側は Migratable で自殺 → unregister_child() 側で src を減算し、assign を切替える
            return {"moved": True, "from": src, "to": to_pg}
        except Exception as e:
            # 失敗したのでロールバック（dst の +1 を取り消し、記録を消す）
            try:
                self._pgs[to_pg]["occupancy"] = max(0, self._pgs[to_pg]["occupancy"] - 1)
            except Exception:
                pass
            self._local_migrating.pop(name, None)
            return {"moved": False, "reason": f"{e}"}

    def _optimize_local(self, *, policy: str = "binpack", dry_run: bool = False,suggest_cand:bool = False) -> Dict[str, Any]:    
        if not bool(self._pg_cfg.get("enable", False)):
            # pg無効の場合、全agentを優先度なしで候補として返す
            return {"executed": 0, "moves": [], "candidates": list(self._children)}

        per = int(self._pg_cfg.get("agents_per_pg", 1))
        cfg = self._pg_cfg.get("post_optimize", {})
        max_occ = cfg.get("max_occ")          # binpack例: 0.50  以下をドナー候補に
        min_occ = cfg.get("min_occ")          # binpack例: 0.60  以上を受け側候補に
        max_moves = cfg.get("max_moves")

         # cap も一緒に持っておく（将来 PG ごとに cap を変える拡張にも備える）
        pgs = {
            name: {
                "used": info["occupancy"],
                "cap":  per,
                "agents": self._agents_in_pg(name),
            }
            for name, info in self._pgs.items()
        }

        #占有率
        def occ(pg: str) -> float:
            cap = max(1, int(pgs[pg]["cap"]))
            return float(pgs[pg]["used"]) / cap

        # --- ここで候補を作ってソート（ポリシーごとに完全分岐） ---
        if policy == "spread":
            # donor: 過密（高占有）。receiver: 疎（低占有）。
            srcs = [
                pg for pg, x in pgs.items()
                if x["used"] > 0                          # 空PGはdonorならない
                and (min_occ is None or occ(pg) >= min_occ)
            ]
            dsts = [
                pg for pg, x in pgs.items()
                if x["used"] < x["cap"]                  # 満杯は受け入れ不可
                and (max_occ is None or occ(pg) <= max_occ)
            ]
            # donorを占有率高→低、receiverを低→高
            srcs.sort(key=lambda pg: (-occ(pg), pg))
            dsts.sort(key=lambda pg: (occ(pg), pg))
        
        else: 
            # binpack: donorは低占有、receiverは高占有（詰める）
            srcs = [
                pg for pg, x in pgs.items()
                if 0 < x["used"] < x["cap"]              # 空/満杯 どちらもdonorにしない
                and (max_occ is None or occ(pg) <= max_occ)
            ]
            dsts = [
                pg for pg, x in pgs.items()
                if x["used"] < x["cap"]                  # 満杯は不可
                and x["used"] > 0                        # “意味のない空PG” は宛先から除外
                and (min_occ is None or occ(pg) >= min_occ)
            ]
            # donorを低→高、receiverを高→低
            srcs.sort(key=lambda pg: (occ(pg), pg))
            dsts.sort(key=lambda pg: (-occ(pg), pg))

        # srcに配置済みagentをグローバル移動用に提案
        if suggest_cand:
            candidates = []
            seen = set()

            # 1) srcs 優先（与えられた順を尊重）
            for src in srcs:
                for a in pgs.get(src, {}).get("agents", []):
                    if a not in seen:
                        candidates.append(a)
                        seen.add(a)

            # 2) 残りの PG 上の agent を末尾に（安定化のため PG 名でソート）
            for pg_name, info in sorted(pgs.items(), key=lambda kv: kv[0]):
                if pg_name in srcs:
                    continue
                for a in info.get("agents", []):
                    if a not in seen:
                        candidates.append(a)
                        seen.add(a)
            return {"candidates":candidates}
                

        # src dstどちらか候補がなければ終了
        if not srcs or not dsts:
            return {"planned": 0, "executed": 0, "results": [], "note": "no-candidates"}

        # 計画を作る
        moves: List[Tuple[str, str, str]] = []  # (agent, src, dst)
        for src in srcs:
            for dst in dsts:
                if src == dst: 
                    continue
                while (
                    pgs[src]["used"] > 0 and
                    pgs[dst]["used"] < pgs[dst]["cap"] and
                    len(moves) < max_moves
                    ):
                    if not pgs[src]["agents"]:
                        break
                    a = pgs[src]["agents"].pop()   # 任意の 1 体（末尾）
                    pgs[src]["used"] -= 1
                    pgs[dst]["used"] += 1
                    moves.append((a, src, dst))

        if dry_run:
            return {"planned": len(moves), "moves": moves, "executed": 0}

        executed = 0
        results = []
        for a, src, dst in moves:
            r = self.migrate_local(a, to_pg=dst, policy=policy)
            results.append(r)
            if r.get("moved"):
                executed += 1
        return {"planned": len(moves), "executed": executed, "results": results}

    def get_local_migration_candidates(self, limit: int = None):
        """
        ローカル最適化の結果から、優先度順の agent 名だけを返す。
        返り値: ["agentA", "agentB", ...] （limit 適用後）
        """
        policy = self._pg_cfg.get("policy", "binpack")
        candidates = self._optimize_local(policy=policy, suggest_cand=True)["candidates"]

        if limit is not None:
            candidates = candidates[:limit]

        return candidates

    # --------- for debug -----------------------------------
    def debug_pg_cfg(self):
        return dict(self._pg_cfg)

    def debug_pg_status(self):
        return {"pgs": self.list_pgs(), "children": list(self._children)}

    def debug_pg_detail(self):
        now = time.time()
        per = int(self._pg_cfg.get("agents_per_pg", 1))
        # 逆引き
        agents_by_pg = {pg: [] for pg in self._pgs}
        for a, pg in self._pg_assign.items():
            if pg in agents_by_pg: agents_by_pg[pg].append(a)
        out = {}
        for name, info in self._pgs.items():
            out[name] = {
                "capacity": per,
                "used": info["occupancy"],
                "agents": sorted(agents_by_pg.get(name, [])),
                "idle_for_sec": None if info["idle_since"] is None else int(now - info["idle_since"]),
                "last_activity_ago": int(now - info["last_activity"]),
                "age_sec": int(now - info["created_at"]),
            }
        return out

    def _log(self, *a):
        if self._pg_cfg.get("log_mig"):
            print(f"[Node:{self.node_id}]", *a)        
