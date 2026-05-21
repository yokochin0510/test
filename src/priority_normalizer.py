from typing import Any, Dict

class PriorityNormalizer:
    """
    priorityのセーフティネットを提供するユーティリティ。

    * 有効なの範囲に正規化
    * Noneや異常値はデフォルト値に置き換え
    * Node / Scheduler どこからでも利用できる
    """

    DEFAULT_PRIORITY = 50
    MIN_PRIORITY = 0
    MAX_PRIORITY = 100

    # 外部設定 (Scheduler経由でconfig反映)
    @classmethod
    def configure(cls, cfg: Dict[str, Any]):
        # YAMLなどの設定からdefault/min/max値を上書き可能
        if not cfg:
            return

        cls.DEFAULT_PRIORITY = int(cfg.get("default_priority", cls.DEFAULT_PRIORITY))
        cls.MIN_PRIORITY = int(cfg.get("min_priority", cls.MIN_PRIORITY))
        cls.MAX_PRIORITY = int(cfg.get("max_priority", cls.MAX_PRIORITY))
  
    @classmethod
    def normalize(cls, value: Any) -> int:
        """
        入力されたpriority値を有効な値に正規化して返す。
        int変換できない → DEFAULT
        under未満 → under
        over超 → over
        """
        try:
            n = int(value)
        except (TypeError, ValueError):
            return cls.DEFAULT_PRIORITY

        if n < cls.MIN_PRIORITY:
            return cls.MIN_PRIORITY

        if n > cls.MAX_PRIORITY:
            return cls.MAX_PRIORITY

        return n

    @classmethod
    def inject_default_if_missing(cls, meta: Dict[str, Any]) -> Dict[str, Any]:
        """
        meta["priority"] が存在しなければ DEFAULT_PRIORITY を補完。
        既に存在する場合は normalize して正規化した値に置換する。
        """
        meta = dict(meta) 

        if "priority" not in meta:
            meta["priority"] = cls.DEFAULT_PRIORITY
        else:
            meta["priority"] = cls.normalize(meta["priority"])

        return meta
