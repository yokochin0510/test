import math
from collections import defaultdict
from typing import Dict, List, Set, Tuple

from ._base import StrategyBase

# ---------------------------------------------------------------------------
# Euclidean-distance strategy (within radius = neighbor_distance)
# ---------------------------------------------------------------------------

class EuclideanDistanceStrategy(StrategyBase):
    """
    ユークリッド距離で半径 neighbor_distance 以内を近い順に返す
    """

    ALIAS = "euclidean_distance"

    def __init__(self, neighbor_distance: float = 100.0):
        self.neighbor_distance = float(neighbor_distance)
        self.actors: Dict[str, Tuple[float, float]] = {}  # actor_id -> (x, y)
    # --- helpers --------------------------------------------------------
    def _hash(self, x: float, y: float) -> Tuple[int, int]:
        return int(math.floor(x / self.cell_w)), int(math.floor(y / self.cell_h))

    # --- StrategyBase API -----------------------------------------------
    def register(self, actor_id: str, x: float, y: float) -> None:
        self.actors[actor_id] = (float(x), float(y))

    def update(self, actor_id: str, x: float, y: float) -> None:
        if actor_id not in self.actors:
            # deregister 済みの agent が時間差で再登録されるのを防ぐ
            return
        self.actors[actor_id] = (float(x), float(y))

    def deregister(self, actor_id: str) -> None:
        if actor_id in self.actors:
            self.actors.pop(actor_id, None)

    def neighbors(self, actor_id: str) -> List[str]:
        """
        actor_id の現在位置を基準に、半径 neighbor_distance 以内を距離順で返す（自分は除外）
        """
        if actor_id not in self.actors:
            return []
        x, y = self.actors[actor_id]
        return [aid for aid in self.neighbors_by_position(x, y) if aid != actor_id]

    def neighbors_by_position(self, x: float, y: float) -> List[str]:
        """
        指定位置 (x, y) からユークリッド距離が近い順に actor_id を返す。
        ※ ユークリッド距離が neighbor_distance メートル以内のもののみ返す。
        """
        if not self.actors:
            return []

        x = float(x)
        y = float(y)
        max_d2 = self.neighbor_distance * self.neighbor_distance

        ranked: List[Tuple[float, str]] = []
        for aid, (ax, ay) in self.actors.items():
            dx = ax - x
            dy = ay - y
            d2 = dx * dx + dy * dy
            if d2 <= max_d2:
                ranked.append((d2, aid))

        ranked.sort(key=lambda t: (t[0], t[1]))
        return [aid for _, aid in ranked]

    def get_positions(self) -> List[Tuple[str, float, float]]:
        return [(aid, xy[0], xy[1]) for aid, xy in self.actors.items()]
