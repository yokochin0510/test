import ray
from typing import Dict, Any, Optional, Callable, Tuple
from src.directory_access import directory

#####################################################################
#  Migratable – mix‑in that hides all migration boilerplate         #
#####################################################################
class Migratable:
    """A mix‑in that endows **any** Ray actor with migration capability.

    The constructor implements *auto‑migration* when resolve name:

    1. `donor = directory.resolve(name)` で旧ハンドルを取得
    2. `directory.register(name, self)` で自身を上書き
    3. `state = donor._export_state()` を pull し `_restore_state()`
    4. `donor._finalize_migration()` を呼んで donor を終了
    5. `self._after_migration(**kwargs)` フックを実行

    外部からの `.migrate()` 呼び出しは不要。転送先での生成のみで完結。
    """

    # ---------------- constructor -----------------------------------
    def __init__(
        self,
        *,
        user_init: Optional[Callable[..., None]] = None,
        user_args: Tuple = (),
        user_kwargs: Optional[Dict[str, Any]] = None,
        **kwargs,
    ):
        if user_kwargs is None:
            user_kwargs = {}
        self._ready: bool = False  # probe flag

        # 1️⃣ donor を先に取得
        donor = ray.get(directory().resolve.remote(self.name))
        # 別人判定
        if donor and donor._actor_id != ray.get_runtime_context().get_actor_id():
            # donorが存在する場合migration

            # 2️⃣ 自分をディレクトリに上書き登録
            ray.get(directory().register.remote(self.name, ray.get_runtime_context().current_actor))

            # 3️⃣ donor から状態 pull & 復元
            if donor is not None:
                try:
                    state: Dict[str, Any] = ray.get(donor._export_state.remote())

                    self._restore_state(state)
                    # 4️⃣ donor に終了依頼
                    # 同期するとリモートコール先でexitして例外になるので、いったん非同期
                    donor.cleanup.remote()

                except Exception as exc:
                    # donor が途中で死んだ場合など
                    print(f"[WARN] Migration donor access failed: {exc}")

        else:
            # 先に user_init を実行（従来と同じ順序感）
            if user_init is not None:
                user_init(*user_args, **user_kwargs)

            ray.get(directory().register.remote(self.name, ray.get_runtime_context().current_actor))
            

        # 5️⃣ 移行後 or 通常起動後の後処理フック
        self._after_migration(**kwargs)
        self._ready = True

    # ----------------------------------------------------------------
    # Hooks                                                             
    # ----------------------------------------------------------------
    def _after_migration(self, **kwargs):
        """Sub‑classes override for post‑init logic (runs once)."""
        pass

    # ----------------------------------------------------------------
    # State serialisation utilities                                     
    # ----------------------------------------------------------------
    def _export_state(self) -> Dict[str, Any]:
        """Override to export *shallow* public attributes."""
        # _xxxを内部パラメータとして除外
        return {k: v for k, v in self.__dict__.items() if not k.startswith("_")} 

    def _restore_state(self, state: Dict[str, Any]):
        self.__dict__.update(state)

    # ----------------------------------------------------------------
    # Donor cleanup                                                     
    # ----------------------------------------------------------------
    def cleanup(self):
        # --- Home Node 通知（任意） -------------------------------
        if self._home:
            try:
                home_handle=ray.get_actor(self._home)
                home_handle.unregister_child.remote(self.name)
            except RuntimeError:
                # Node が既に死んでいる等
                pass

        # --- Directory から自分を削除（現役の場合のみ） ----------
        try:
            dir_handle = ray.get(directory().resolve.remote(self.name))
            if (dir_handle is not None and
                dir_handle._actor_id == ray.get_runtime_context().get_actor_id()):
                directory().unregister.remote(self.name)   # fire-and-forget
        except Exception:
            # Directory が死んでいる・通信失敗など
            pass

        ray.actor.exit_actor()

    # Diagnostic ------------------------------------------------------
    def _probe(self) -> bool:
        return self._ready

    # public api -----------------------------------------------------
    def get_name(self) -> str:
        return self.name
    
