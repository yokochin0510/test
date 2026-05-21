"""scheduler_policy package -- pluggable scheduling policies.

Each policy subclasses ``PolicyBase`` and declares ``ALIAS = "name"``
to be auto-registered in ``PolicyBase._registry``.

**ポリシーの追加・削除手順:**

  追加: このディレクトリに .py ファイルを置き、PolicyBase を継承して
        ALIAS = "my_policy" を宣言するだけ。__init__.py の変更は不要。

  削除: 該当の .py ファイルを削除するだけ。

Usage::

    from .scheduler_policy import get_policy_class, REGISTRY

    cls = get_policy_class("binpack")   # -> BinPackPolicy
    print(REGISTRY)                     # all registered aliases
"""

import importlib
import pathlib

from ._base import NodeLoadEntry, NodeLoad, Entry, PolicyBase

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


def get_policy_class(name: str) -> type[PolicyBase]:
    """Look up a policy class by its ALIAS name."""
    try:
        return PolicyBase._registry[name]
    except KeyError:
        raise KeyError(
            f"Unknown policy '{name}'. "
            f"Available: {sorted(PolicyBase._registry)}"
        )


# For convenience
REGISTRY = PolicyBase._registry

__all__ = [
    "NodeLoadEntry", "NodeLoad", "Entry", "PolicyBase",
    "get_policy_class", "REGISTRY",
]
