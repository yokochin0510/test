"""Base class for discovery strategies.

Every concrete strategy must:
1. Subclass ``StrategyBase``
2. Declare a class-level ``ALIAS = "some_name"`` string

``__init_subclass__`` automatically registers each subclass
in ``StrategyBase._registry[ALIAS]``.
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Tuple


class StrategyBase(ABC):
    """Uniform interface for discovery logic implementations."""

    _registry: Dict[str, type] = {}
    ALIAS: str = ""

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        alias = getattr(cls, "ALIAS", "")
        if alias:
            StrategyBase._registry[alias] = cls

    @abstractmethod
    def register(self, actor_id: str, x: float, y: float) -> None: ...

    @abstractmethod
    def update(self, actor_id: str, x: float, y: float) -> None: ...

    @abstractmethod
    def deregister(self, actor_id: str) -> None: ...

    @abstractmethod
    def neighbors(self, actor_id: str) -> List[str]: ...

    @abstractmethod
    def neighbors_by_position(self, x: float, y: float) -> List[str]: ...

    @abstractmethod
    def get_positions(self) -> List[Tuple[str, float, float]]: ...
