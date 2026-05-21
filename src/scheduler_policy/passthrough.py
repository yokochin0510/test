from typing import Any, Dict, List, Optional
from ._base import PolicyBase, NodeLoad, Entry

class PassThroughPolicy(PolicyBase):
    """Place a new agent on the node explicitly requested in spawn metadata."""

    ALIAS = "passthrough"

    def place(self, nodes, load, *, agents, meta) -> str:
        requested = self._requested_node_name(meta)
        if requested is None:
            raise RuntimeError("PassThroughPolicy requires kwargs.meta.node_name")

        if requested not in nodes:
            raise RuntimeError(f"Requested node '{requested}' is not in scheduler candidates")

        if load[requested]["used"] >= load[requested]["capacity"]:
            raise RuntimeError(f"Requested node '{requested}' has no free capacity")

        return requested

    def decide(
        self,
        load: NodeLoad,
        agents: Dict[str, Entry],
    ) -> Dict[str, str]:
        return {}

    def _requested_node_name(self, meta: dict[str, Any]) -> Optional[str]:
        nested = meta.get("meta")
        if not isinstance(nested, dict):
            return None

        value = nested.get("node_name")
        if value is None:
            return None
        return str(value)
