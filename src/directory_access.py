import ray
from functools import lru_cache

DIRECTORY_NAME = "AgentDirectory"   # 一旦固定

@lru_cache
def directory() -> ray.actor.ActorHandle:
    """クラスタで一意の AgentDirectory ハンドルを返す（キャッシュ付）"""
    return ray.get_actor(DIRECTORY_NAME)
