"""GeoGridStrategy -- spatial hash grid (same-cell neighbours only)."""

import math
from collections import defaultdict
from typing import Dict, List, Set, Tuple

from ._base import StrategyBase


class GeoGridStrategy(StrategyBase):
    """Spatial hash grid that considers only same-cell actors as neighbours."""

    ALIAS = "geo_grid"

    def __init__(self, cell_w_size: float = 5.0, cell_h_size: float = None):
        self.cell_w = cell_w_size
        self.cell_h = cell_h_size if cell_h_size is not None else cell_w_size
        self.grid: Dict[Tuple[int, int], Set[str]] = defaultdict(set)
        self.actors: Dict[str, Tuple[float, float, int, int]] = {}

    # --- helpers --------------------------------------------------------
    def _hash(self, x: float, y: float) -> Tuple[int, int]:
        return int(math.floor(x / self.cell_w)), int(math.floor(y / self.cell_h))

    # --- StrategyBase API -----------------------------------------------
    def register(self, actor_id: str, x: float, y: float) -> None:
        gx, gy = self._hash(x, y)
        self.grid[(gx, gy)].add(actor_id)
        self.actors[actor_id] = (x, y, gx, gy)

    def update(self, actor_id: str, x: float, y: float) -> None:
        if actor_id not in self.actors:
            # deregister 済みの agent が時間差で再登録されるのを防ぐ
            return
        _, _, gx_old, gy_old = self.actors[actor_id]
        gx_new, gy_new = self._hash(x, y)
        if (gx_new, gy_new) != (gx_old, gy_old):
            self.grid[(gx_old, gy_old)].discard(actor_id)
            self.grid[(gx_new, gy_new)].add(actor_id)
        self.actors[actor_id] = (x, y, gx_new, gy_new)

    def deregister(self, actor_id: str) -> None:
        if actor_id in self.actors:
            _, _, gx, gy = self.actors.pop(actor_id)
            self.grid[(gx, gy)].discard(actor_id)

    def neighbors(self, actor_id: str) -> List[str]:
        if actor_id not in self.actors:
            return []
        _, _, gx, gy = self.actors[actor_id]
        return [aid for aid in self.grid[(gx, gy)] if aid != actor_id]

    def neighbors_by_position(self, x: float, y: float) -> List[str]:
        gx, gy = self._hash(x, y)
        return list(self.grid.get((gx, gy), set()))

    def get_positions(self) -> List[Tuple[str, float, float]]:
        return [(aid, x, y) for aid, (x, y, _, _) in self.actors.items()]
