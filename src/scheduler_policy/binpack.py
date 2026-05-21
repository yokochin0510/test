from typing import Dict, List
from ._base import PolicyBase, NodeLoad, Entry

class BinPackPolicy(PolicyBase):
    """Best‑fit‑decreasing bin‑packing by *count* (mitigates fragmentation).

    *New placement* – choose **most filled** node that still has free capacity.
    *Rebalance* – move from nodes with utilisation > ``hi`` to ones < ``lo``.
    """

    ALIAS = "binpack"

    def __init__(self, low_count: int = 1):
        self.low = low_count

    # ---------------- new placement ----------------
    def place(self, nodes, load, *, agents, meta) -> str:
        # ❶ "まだ 1 枠以上空いている" ノードのみ残す
        candidates = [n for n in nodes if load[n]["used"] < load[n]["capacity"]]
        if not candidates:
            raise RuntimeError("No node has free capacity")

        # ❷ 利用率が高い順（＝最も詰まっている）で 1 つ選ぶ
        return max(
            candidates,
            key=lambda n: load[n]["used"] / load[n]["capacity"]
        )

    # ------------------------------------------------------------
    # decide(load, agents) -> {agent_name: dst_node_id}
    #   load   : {node_id: (used, capacity)}
    #   agents : {agent_name: Entry(node_id=...)}
    # ------------------------------------------------------------
    async def decide(self, load, agents):
        # ── 1. low_count 未満のノード (source) を探す
        src = None
        for nid, entry in load.items():
            used = entry["used"]
            if 0 < used <= self.low:
                # いちばん空いているノードを優先
                if src is None or used < load[src]["used"]:
                    src = nid
        if src is None:
            return {}                      # 該当なし

        # ── 2. まだ空きのあるノードのうち最も詰まっている所 (dest)
        src_used = load[src]["used"]
        dst = None
        for nid, entry in load.items():
            used = entry["used"]
            cap = entry["capacity"]
            if used < cap and nid != src and used >= src_used:
                if dst is None or used > load[dst]["used"]:
                    dst = nid
        if dst is None:
            return {}  # 入れ先が無い

        # ── 3. src にいるエージェントを 1 人選ぶ
        victim = None

        # src nodeから優先度順候補を取得
        src_h = load[src]["handle"]
        victims = await src_h.get_local_migration_candidates.remote(limit=1) # policy内でremoteをやりたくなかったがやむを得ず
        if len(victims) > 0:
            victim = victims[0]

        if victim is None:
            return {}                      # レースで 0 人になっていた

        return {victim: dst}
