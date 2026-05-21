import ray
from src.directory_access import directory
from src.discovery_access import discovery

class AgentHandle:
    """
    ・毎メソッド呼び出し直前に Directory.resolve(name)
    ・.remote() を自動付与
    """
    def __init__(self, name: str, *, validate: bool = False):
        self._name = name
        if validate:
            # この時点で Directory に無ければ例外
            if ray.get(directory().resolve.remote(name)) is None:
                raise ValueError(f"peer '{name}' not found in directory")        
    
    async def kill(self, *, no_restart: bool = True):
            try:
                await discovery().deregister.remote(self._name)
            except Exception:
                pass
            
            actor_handle = await directory().resolve.remote(self._name)
            if actor_handle is None:
                raise RuntimeError(f"peer '{self._name}' not found in directory")
            actor_handle.cleanup.remote()
            
            # killだとinit中(migration中)でも強制終了し残骸が残るのでやめる
            #ray.kill(actor_handle, no_restart=no_restart)

    # ---------- メソッドラッパ -----------------
    def __getattr__(self, meth):
        def _call(*args, **kw):
            actor_handle = ray.get(directory().resolve.remote(self._name))
            if actor_handle is None:
                raise RuntimeError(f"peer '{self._name}' not found in directory")

            attr = getattr(actor_handle, meth)

            # ActorMethod かどうかを remote 属性で判定
            if callable(attr) and hasattr(attr, "remote"):
                return attr.remote(*args, **kw)   # ObjectRef を返す

            return attr            # options(), _ray_actor_creationなど        
        return _call
    
    def __getstate__(self):
        """Return minimal state for cloudpickle (just the name)."""
        return {"_name": self._name}

    def __setstate__(self, state):
        self._name = state["_name"]