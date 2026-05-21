import ray
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, Tuple, List, Optional, TypedDict
import time

# ---------------------------------------------------------------------------
# Helpers / type aliases
# ---------------------------------------------------------------------------
class NodeLoadEntry(TypedDict):
    used: int
    capacity: int
    handle: ray.actor.ActorHandle

NodeLoad = Dict[str, NodeLoadEntry]

@dataclass
class Entry:
    node_id: str                 # ← 必須：どの Node に載っているか
    ts: float              # ← 追加（spawn 時刻）
    meta:    Optional[dict[str, Any]] = None   # ← 任意：必要に応じて付加情報

    """
    # デバッグ用
    def priority(self) -> int:
        if self.meta is None:
            raw = None
        else:
            raw = self.meta.get("priority", None)
        return PriorityNormalizer.normalize(raw)
    """

# ---------------------------------------------------------------------------
# Policy abstraction (with auto-registration via __init_subclass__)
# ---------------------------------------------------------------------------
class PolicyBase(ABC):
    """Scheduling‑policy interface.

    Concrete policies must implement:
    * ``place(nodes, load)``  – choose the target node for a **new** agent.
    * ``decide(load, agents)`` – return migrations mapping ``{agent: new_node}``.

    Subclasses that declare ``ALIAS = "name"`` are automatically registered
    in ``PolicyBase._registry`` for dynamic lookup.
    """

    _registry: Dict[str, type] = {}

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        alias = getattr(cls, "ALIAS", None)
        if alias is not None:
            PolicyBase._registry[alias] = cls

    @abstractmethod
    def place(self, nodes: List[str], load: NodeLoad, *, agents: Dict[str, Entry], meta: dict) -> str:
        """Return node id for *new* agent."""

    @abstractmethod
    def decide(
        self,
        load: NodeLoad,
        agents: Dict[str, Entry],
    ) -> Dict[str, str]:
        """Return migrations ``{agent_name: new_node_id}``.¨"""
