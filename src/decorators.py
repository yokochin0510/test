# src/decorators.py  （フルバージョン）
import uuid, ray
from functools import wraps
from typing import Dict, Optional, Type

from .migratable      import Migratable
from .agent_handle    import AgentHandle

AGENT_REGISTRY: Dict[str, ray.actor.ActorClass] = {}

def _make_remote_class(user_cls: Type, **ray_opts):

    # 1) ユーザーの __init__ を退避
    user_init = user_cls.__init__

    # 2) Augmented class を生成（Migratable先頭）
    augmented_cls = type(
        user_cls.__name__,
        (Migratable, user_cls),
        dict(user_cls.__dict__),
    )

    # 3) ラッパ __init__
    def _init(self, name: str, home: Optional[str] = None, *args, **kwargs):
        # 0) name を先に露出（user_init が self.name を参照できるように）
        self.name = name
        self._home = home

        # 1. ユーザの初期化をコールバック化
        def _user_init(*a, **k):
            if user_init is not object.__init__:
                user_init(self, *a, **k)

        # 2. Migratable がマイグレーション判定し、初回なら user_init をコール
        Migratable.__init__(
            self,
            user_init=_user_init,
            user_args=args,
            user_kwargs=kwargs,
        )
        
    _init.__name__ = user_init.__name__
    _init.__doc__  = user_init.__doc__
    augmented_cls.__init__ = _init

    # 4) ready() シグナル
    def ready(self):
        return True
    augmented_cls.ready = ready

    # 5) Ray ActorClass 化
    remote_cls = ray.remote(**ray_opts)(augmented_cls) if ray_opts else ray.remote(augmented_cls)

    # ------------------------------------------------------------------
    # 6-A) ベース spawn (remote_cls 直呼び)
    # ------------------------------------------------------------------
    async def _spawn_impl(cls_like, name: str, home: Optional[str] = None, *a, **kw):
        # cls_like : ActorClass or ActorOptionWrapper
        h = cls_like.remote(name,home, *a, **kw)    # すでに lifetime=detached が入っている
        #ray.get(h.ready.remote())
        await h.ready.remote()
        return AgentHandle(name)

    # ActorClass 直下の spawn
    remote_cls.spawn = lambda name,home=None, *a, **kw: _spawn_impl(
        remote_cls.options(lifetime="detached"), name,home, *a, **kw)

    # ------------------------------------------------------------------
    # 6-B) options(...).spawn できるように wrapper に inject
    # ------------------------------------------------------------------
    orig_options = remote_cls.options

    def options_with_spawn(*o_args, **o_kw):
        # lifetime=detached をデフォルト追加（ユーザが渡せば上書き可）
        o_kw.setdefault("lifetime", "detached")
        wrapper = orig_options(*o_args, **o_kw)      # ActorOptionWrapper

        if not hasattr(wrapper, "spawn"):
            wrapper.spawn = lambda name, *a, **kw: _spawn_impl(wrapper, name, *a, **kw)
        return wrapper

    remote_cls.options = options_with_spawn


    # 7) レジストリ登録
    AGENT_REGISTRY[user_cls.__name__] = remote_cls
    return remote_cls

def agent(_cls: Optional[Type] = None, **ray_opts):
    """@agent  /  @agent(num_cpus=0.1) 両対応"""
    if _cls is not None and isinstance(_cls, type):
        return _make_remote_class(_cls, **ray_opts)     # 引数なし
    return lambda cls: _make_remote_class(cls, **ray_opts)  # 引数あり
