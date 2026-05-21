from typing import List
import ray
from src.discovery_strategy import StrategyBase, get_strategy_class

"""agent_discovery.py (Ray‑only)

A minimal, pluggable discovery controller exposed as a Ray actor.
Currently ships with one concrete strategy – ``GeoGridStrategy`` – that
returns all actors located in the *same* spatial grid cell.

To switch strategies (once you add more) call ``set_strategy`` with the
strategy name and parameters.

Example (Ray):
    discovery = AgentDiscovery.options(name="AgentDiscovery").remote(
        cell_size=5.0  # forwarded to GeoGridStrategy
    )
"""


# ---------------------------------------------------------------------------
# Strategy factory (delegates to discovery_strategy package)
# ---------------------------------------------------------------------------
def make_strategy(name: str, **kwargs) -> StrategyBase:
    cls = get_strategy_class(name)
    return cls(**kwargs)


# ---------------------------------------------------------------------------
# Ray Actor controller
# ---------------------------------------------------------------------------

@ray.remote
class AgentDiscovery:
    """Ray actor that delegates discovery logic to a pluggable strategy."""

    async def __init__(self, strategy: str = "geo_grid", **kwargs):
        self._strategy: StrategyBase = make_strategy(strategy, **kwargs)

    # --- public API ----------------------------------------------------
    async def set_strategy(self, name: str, **kwargs):
        """Replace the underlying strategy (drops existing state)."""
        self._strategy = make_strategy(name, **kwargs)

    async def register(self, actor_id: str, x: float, y: float):
        self._strategy.register(actor_id, x, y)

    async def update(self, actor_id: str, x: float, y: float):
        self._strategy.update(actor_id, x, y)

    async def deregister(self, actor_id: str):
        self._strategy.deregister(actor_id)

    async def neighbors(self, actor_id: str) -> List[str]:
        return self._strategy.neighbors(actor_id)

    async def neighbors_by_position(self, x: float, y: float) -> List[str]:
        return self._strategy.neighbors_by_position(x, y)

    async def get_positions(self):
        return self._strategy.get_positions()

    async def snapshot(self) -> dict:
        """UI 用：位置 + 近傍エッジのスナップショットを返す。"""
        pos_list = self._strategy.get_positions()
        positions = {aid: {"x": x, "y": y} for aid, x, y in pos_list}

        seen = set()
        edges = []
        for aid, x, y in pos_list:
            for nb in self._strategy.neighbors(aid):
                if aid == nb:
                    continue
                key = tuple(sorted((aid, nb)))
                if key not in seen:
                    seen.add(key)
                    edges.append(list(key))

        return {
            "nodes": list(positions.keys()),
            "positions": positions,
            "edges": edges,
        }

    async def ready(self):
        return True
