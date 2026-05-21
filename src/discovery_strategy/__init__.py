"""discovery_strategy package -- pluggable discovery strategies.

Each strategy subclasses ``StrategyBase`` and declares ``ALIAS = "name"``
to be auto-registered in ``StrategyBase._registry``.

**ストラテジーの追加・削除手順:**

  追加: このディレクトリに .py ファイルを置き、StrategyBase を継承して
        ALIAS = "my_strategy" を宣言するだけ。__init__.py の変更は不要。

  削除: 該当の .py ファイルを削除するだけ。

Usage::

    from .discovery_strategy import get_strategy_class, REGISTRY

    cls = get_strategy_class("geo_grid")   # -> GeoGridStrategy
    print(REGISTRY)                        # all registered aliases
"""

import importlib
import pathlib

from ._base import StrategyBase

# ---------------------------------------------------------------------------
# Auto-discover: _base.py 以外の .py を全てインポートし、
# __init_subclass__ でレジストリに自動登録させる
# ---------------------------------------------------------------------------
_pkg_dir = pathlib.Path(__file__).resolve().parent

for _path in sorted(_pkg_dir.glob("*.py")):
    _name = _path.stem
    if _name.startswith("_"):          # _base.py, __init__.py はスキップ
        continue
    importlib.import_module(f".{_name}", __package__)


def get_strategy_class(name: str) -> type[StrategyBase]:
    """Look up a strategy class by its ALIAS name."""
    try:
        return StrategyBase._registry[name]
    except KeyError:
        raise KeyError(
            f"Unknown strategy '{name}'. "
            f"Available: {sorted(StrategyBase._registry)}"
        )


# For convenience
REGISTRY = StrategyBase._registry

__all__ = [
    "StrategyBase",
    "get_strategy_class", "REGISTRY",
]
