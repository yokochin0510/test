import ray
from typing import Dict, List
from ._base import PolicyBase, NodeLoad, Entry


class FriendsPolicy(PolicyBase):
    """Discovery の近傍グラフを使って「仲間(friends)を同じ Node に寄せる」ポリシー。

    - 重いノード → 軽いノード へ寄せる（軽い→重いは禁止）
    - friends のいるノードの中で util が最小のノードを優先
    - 1 tick あたり max_moves 件まで移動
    - 移動先ノードの利用率が max_util を超えない範囲で移動
    """

    ALIAS = "friends"

    def __init__(
        self,
        max_moves: int = 2,
        min_gain: int = 1,
        max_util: float = 1.0,
        util_eps: float = 0.4,
    ):
        self.max_moves = max_moves
        self.min_gain = min_gain
        self.max_util = max_util
        self.util_eps = util_eps

    def place(self, nodes: List[str], load: NodeLoad, *, agents=None, meta=None) -> str:
        return min(nodes, key=lambda n: load[n]["used"] / max(1, load[n]["capacity"]))

    def _accept_by_max_util(self, used: Dict[str, int], cap: Dict[str, int], dest_nid: str) -> bool:
        if self.max_util is None:
            return True
        dest_used = used[dest_nid] + 1
        dest_cap = max(1, cap[dest_nid])
        return (dest_used / dest_cap) <= self.max_util

    async def decide(
        self,
        load: NodeLoad,
        agents: Dict[str, Entry],
    ) -> Dict[str, str]:
        try:
            disc = ray.get_actor("AgentDiscovery")
        except Exception:
            return {}

        try:
            snap = await disc.snapshot.remote()
        except Exception:
            return {}

        edges = snap.get("edges") or []
        if not edges:
            return {}

        # agent -> 近傍 agent 集合
        neighbors: Dict[str, set] = {name: set() for name in agents.keys()}
        for a, b in edges:
            if a in neighbors and b in neighbors:
                neighbors[a].add(b)
                neighbors[b].add(a)

        if not any(neighbors.values()):
            return {}

        node_of: Dict[str, str] = {name: entry.node_id for name, entry in agents.items()}

        used: Dict[str, int] = {}
        cap: Dict[str, int] = {}
        cap_left: Dict[str, int] = {}
        util: Dict[str, float] = {}
        for nid, info in load.items():
            u = int(info["used"])
            c = max(1, int(info["capacity"]))
            used[nid] = u
            cap[nid] = c
            cap_left[nid] = c - u
            util[nid] = u / c

        def recompute_util(nid: str) -> None:
            util[nid] = used[nid] / max(1, cap[nid])

        migrations: Dict[str, str] = {}

        agent_order = sorted(
            agents.keys(),
            key=lambda a: (util.get(node_of[a], 0.0), a),
            reverse=True,
        )

        for name in agent_order:
            friends = neighbors.get(name)
            if not friends:
                continue

            cur_nid = node_of[name]
            u_cur = util.get(cur_nid, 0.0)

            counts: Dict[str, int] = {}
            for f in friends:
                nid = node_of.get(f)
                if not nid:
                    continue
                counts[nid] = counts.get(nid, 0) + 1
            if not counts:
                continue

            cur_friends = counts.get(cur_nid, 0)

            cands: List[str] = []
            for nid in counts.keys():
                if nid == cur_nid:
                    continue
                if cap_left.get(nid, 0) <= 0:
                    continue
                if not self._accept_by_max_util(used, cap, nid):
                    continue
                if util.get(nid, 0.0) > u_cur + self.util_eps:
                    continue
                cands.append(nid)

            if not cands:
                continue

            cands.sort(key=lambda nid: (util.get(nid, 0.0), -counts.get(nid, 0), nid))
            best_nid = cands[0]

            best_friends = counts.get(best_nid, 0)
            friend_gain = best_friends - cur_friends

            if friend_gain < self.min_gain:
                continue

            migrations[name] = best_nid

            node_of[name] = best_nid
            used[cur_nid] = max(0, used[cur_nid] - 1)
            used[best_nid] = used[best_nid] + 1
            cap_left[cur_nid] = cap[cur_nid] - used[cur_nid]
            cap_left[best_nid] = cap[best_nid] - used[best_nid]
            recompute_util(cur_nid)
            recompute_util(best_nid)

            if len(migrations) >= self.max_moves:
                break

        return migrations
