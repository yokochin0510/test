import ray
from typing import Dict
from src.node import Node

@ray.remote
class Controller:
    def __init__(self, cfg: dict):
        self.nodes: Dict[str, ray.actor.ActorHandle] = {}

        for nid, spec in cfg["nodes"].items():
            self._create_node(nid,spec)

            
        for a, b, dist in cfg.get("links") or []:
            ray.get(self.nodes[a].add_neighbor.remote(b, dist))
            ray.get(self.nodes[b].add_neighbor.remote(a, dist))

    def _create_node(self, nid: str, spec: dict):
        capacity = spec.get("capacity", 1)
        modules  = spec.get("modules", {})
        pg_cfg   = spec.get("pg", None)  

        node = Node.options(
            name=nid,
            num_cpus=0,
            resources={nid:0.001}
            ).remote(nid, capacity, modules, pg_cfg)
        
        # pg周期監視起動
        node.maintenancec_pg_loop.remote()

        self.nodes[nid] = node

    # ==================================================================
    # ★ 追加: Scheduler から呼ばれるユーティリティ
    # ==================================================================
    def list_nodes(self) -> list[str]:
        """クラスタ内に存在する node_id を返す（順序は保証しない）。"""
        return list(self.nodes.keys())

    def get_node_handle(self, nid: str) -> ray.actor.ActorHandle:
        """指定 node_id の Node ActorHandle を返す。

        *Scheduler* は `get_node_handle()` 名で呼び出すため、既存の
        `get_node()` と同じ処理をエイリアスで公開する。
        """
        return self.nodes[nid]

    # --- 既存の exposed helper（後方互換） ---
    def get_node(self, nid):
        return self.nodes[nid]

    def ready(self):
        # すべての Node が生成済みかを確認
        return all(ray.get(n.ready.remote()) for n in self.nodes.values())
