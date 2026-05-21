import ray
from functools import lru_cache

DISCOVERY_NAME = "AgentDiscovery"   # 一旦固定

@lru_cache
def discovery() -> ray.actor.ActorHandle:
    """クラスタで一意の AgentDiscovery ハンドルを返す（キャッシュ付）"""
    return ray.get_actor(DISCOVERY_NAME)