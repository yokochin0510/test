from typing import Dict, List
from ._base import PolicyBase, NodeLoad, Entry

class FairnessPolicy(PolicyBase):
    """Maintain similar utilisation across nodes (variance < ε)."""

    ALIAS = "fairness"

    def __init__(self, epsilon: float = 0.1):
        self.epsilon = epsilon

    def place(self, nodes: List[str], load: NodeLoad, *, agents=None, meta=None) -> str:
        # pick least utilised node
        return min(nodes, key=lambda n: load[n]["used"] / load[n]["capacity"])

    def decide(
        self,
        load: NodeLoad,
        agents: Dict[str, Entry],
    ) -> Dict[str, str]:
        migrations = {}
        if not load:
            return migrations
        avg_util = sum(v["used"] / v["capacity"] for v in load.values()) / len(load)
        for nid, info in load.items():
            used = info["used"]
            cap = info["capacity"]
            util = used / cap
            if util <= avg_util + self.epsilon:
                continue
            tgt = min(load, key=lambda n: load[n]["used"] / load[n]["capacity"])
            if tgt == nid:
                continue
            for wname, entry in agents.items():
                if entry.node_id == nid:
                    migrations[wname] = tgt
                    break
        return migrations
