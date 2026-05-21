import ray
from typing import Dict, Optional

###############################################################
# AgentDirectory – centrally maps agent names -> actor handles #
###############################################################

@ray.remote
class AgentDirectory:
    """A lightweight directory service for mobile agents.

    Map: `name -> ActorHandle`
    Serialised ‑ safe because every call is executed inside the Ray
    actor thread, so no explicit locking is required.
    """

    def __init__(self):
        self._agents: Dict[str, ray.actor.ActorHandle] = {}

    # CRUD -----------------------------------------------------------
    def register(self, name: str, handle: ray.actor.ActorHandle):
        self._agents[name] = handle

    def resolve(self, name: str) -> Optional[ray.actor.ActorHandle]:
        return self._agents.get(name)

    def unregister(self, name: str):
        self._agents.pop(name, None)
    
    def ready(self):
        return True