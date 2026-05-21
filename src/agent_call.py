# src/agent_call.py
from .agent_handle import AgentHandle
from functools import lru_cache

@lru_cache
def call(name: str) -> AgentHandle:
    return AgentHandle(name)
