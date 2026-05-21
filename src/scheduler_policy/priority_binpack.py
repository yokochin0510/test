import time
from typing import Any, Dict, List, Optional
from ._base import PolicyBase, NodeLoad, Entry
from ..priority_normalizer import PriorityNormalizer

class PriorityBinPackPolicy(PolicyBase):
    """優先度あり・MEC優先binpack＋Cloud補完ポリシー"""

    ALIAS = "priority_binpack"

    def __init__(
        self,
        overload_threshold=0.9,
        underload_threshold=0.3,
        migration_buffer: float = 0.2,
        cooldown_sec=60,
        locations: dict[str, list[str]] = None,
        *,
        default_priority: int = 50,
        min_priority: int = 0,
        max_priority: int = 100,
        **_
    ):

        self.over = overload_threshold
        self.under = underload_threshold
        self.cooldown = cooldown_sec
        self.migration_buffer = migration_buffer
        self.history = []  # 稼働率履歴

        self.groupmap = locations or {}
        self.node_to_group = {
            nid: g for g, nodes in self.groupmap.items() for nid in nodes
        }

        PriorityNormalizer.configure({
            "default_priority": default_priority,
            "min_priority": min_priority,
            "max_priority": max_priority,
        })

    def place(self, nodes, load, *, agents: Dict[str, Entry], meta: dict) -> str:
        raw_prio = meta.get("priority", None)
        prio = PriorityNormalizer.normalize(raw_prio)

        # location は load から判定
        mec_nodes   = self.groupmap.get("MEC", [])
        cloud_nodes = self.groupmap.get("CLOUD", [])

        # クラスタ別の稼働率を計算
        mec_used = sum(load[n]["used"] for n in mec_nodes)
        mec_cap  = sum(load[n]["capacity"] for n in mec_nodes)
        mec_rate = mec_used / mec_cap if mec_cap else 1.0

        cloud_used = sum(load[n]["used"] for n in cloud_nodes)

        # MEC / Cloud それぞれの priority 一覧を meta から再構築する
        def prios_in(nodeset):
            prios = []
            for ent in agents.values():
                if ent.node_id in nodeset:
                    raw = ent.meta.get("priority", None)
                    prios.append(PriorityNormalizer.normalize(raw))
            return prios

        # place() は agents を受け取らないため Scheduler 側で set してもらう
        mec_prios   = prios_in(mec_nodes)
        cloud_prios = prios_in(cloud_nodes)

        # ============================================================
        # 1. Cloud が完全に空の時
        # ============================================================
        if cloud_used == 0:
            # MEC に余裕あり（未オーバーロード）→ MEC 偏重（通常の binpack）
            if mec_rate < self.over:
                target_pool = mec_nodes
            else:
                # MEC がオーバーロードなので、次のリバランスで(over - migration_buffer) まで戻す必要がある
                # これを考慮して配置を行う
                target_rate = max(0.0, self.over - self.migration_buffer)
                target_used = int(target_rate * mec_cap)   # 小数点以下切り捨て

                # 現在の使用数から target_used まで戻すのに必要な"退避"個数
                needed = max(0, mec_used - target_used)

                if needed == 0:
                    # バッファーまで戻す必要は実質なし → MEC でOK
                    target_pool = mec_nodes
                else:
                    mec_sorted = sorted(mec_prios)  # 低→高
                    if needed >= len(mec_sorted):
                        # MEC 内の全員（以上）を出す必要がある = 新規は Cloud 行き一択
                        target_pool = cloud_nodes
                    else:
                        # pivot = 新規1体を入れる影響を見越し、下から (needed+1) 番目
                        pivot = mec_sorted[needed]
                        # 新規の priority が pivot より高ければ MEC に置いても
                        # "退避対象群" には入らない。低ければ Cloud 側へ。
                        target_pool = mec_nodes if prio > pivot else cloud_nodes

            # 最終的な配置先プールから binpack を選ぶ
            candidates = [n for n in target_pool if load[n]["used"] < load[n]["capacity"]]

            # MEC が満杯の場合、Cloud へフォールバック
            if not candidates:
                # MEC を狙っていたなら Cloud に切り替え
                if target_pool == mec_nodes:
                    candidates = [n for n in cloud_nodes if load[n]["used"] < load[n]["capacity"]]

            # Cloud も満杯なら例外
            if not candidates:
                raise RuntimeError("No node available for placement")   # 現状Scheduler側にキュー機能がないため

            return max(candidates, key=lambda n: load[n]["used"] / load[n]["capacity"])

        # ============================================================
        # 2. Cloud にすでに Agent がいる場合
        # ============================================================
        else:
            # Cloud の priority 一覧
            cloud_prios = sorted(cloud_prios)  # 低→高

            if not cloud_prios:
                # 保険
                target_pool = cloud_nodes
            else:
                # Cloud 側で "最も高い priority" の Agent
                cloud_highest = cloud_prios[-1]

                # 新規 spawn の priority が Cloud の最高より高いか
                if prio > cloud_highest:
                    # 優先度が Cloud より高い → MEC 側へ
                    target_pool = mec_nodes
                else:
                    # 優先度が Cloud 以下 → Cloud 側へ
                    target_pool = cloud_nodes

            # 最終的な配置先プールから binpack（最も詰まっている空きノード）を選ぶ
            candidates = [n for n in target_pool if load[n]["used"] < load[n]["capacity"]]

            # MEC が満杯の場合、Cloud へフォールバック
            if not candidates:
                # MEC を狙っていたなら Cloud に切り替え
                if target_pool == mec_nodes:
                    candidates = [n for n in cloud_nodes if load[n]["used"] < load[n]["capacity"]]

            # Cloud も満杯なら例外
            if not candidates:
                raise RuntimeError("No node available for placement")   # 現状Scheduler側にキュー機能がないため

            return max(candidates, key=lambda n: load[n]["used"] / load[n]["capacity"])

    def decide(
        self,
        load: NodeLoad,
        agents: Dict[str, Entry],
    ) -> Dict[str, str]:
        # place() と揃えるため、agents を内部にキャッシュ（place() で使う）
        self._agents_cache = agents
        actions = []

        # location判定
        mec_nodes   = self.groupmap.get("MEC", [])
        cloud_nodes = self.groupmap.get("CLOUD", [])

        # クラスタ別の稼働率を計算
        mec_used = sum(load[n]["used"] for n in mec_nodes)
        mec_cap  = sum(load[n]["capacity"] for n in mec_nodes)
        mec_rate = mec_used / mec_cap if mec_cap else 1.0

        cloud_used = sum(load[n]["used"] for n in cloud_nodes)
        cloud_cap  = sum(load[n]["capacity"] for n in cloud_nodes)
        cloud_rate = cloud_used / cloud_cap if cloud_cap else 1.0

        # 移動候補リストの準備
        # MEC 内の (agent_name, priority, node)
        mec_agents = []

        # Cloud 内の (agent_name, priority, node)
        cloud_agents = []

        for name, ent in agents.items():
            raw = ent.meta.get("priority", None)
            p = PriorityNormalizer.normalize(raw)

            if ent.node_id in mec_nodes:
                mec_agents.append((name, p, ent.node_id))
            elif ent.node_id in cloud_nodes:
                cloud_agents.append((name, p, ent.node_id))

        # =====================================================================
        # 1. MEC Overload ⇒ MEC → Cloud へ低priorityから逃がす
        # =====================================================================
        if mec_rate >= self.over:
            target_rate = max(0.0, self.over - self.migration_buffer)

            # 必要な退避数
            target_used = int(target_rate * mec_cap)
            needed = max(0, mec_used - target_used)

            if needed > 0 and cloud_nodes:
                # priority昇順（低→高）
                mec_sorted = sorted(mec_agents, key=lambda x: x[1])

                for name, pr, from_node in mec_sorted[:needed]:
                    # Cloud のうち 最も使用率が高いノードへ
                    to_node = max(cloud_nodes,
                                  key=lambda n: load[n]["used"] / load[n]["capacity"])
                    actions.append((name, to_node))

            return actions

        # =====================================================================
        # 2. MEC Underload ⇒ Cloud → MEC へ高priorityから回収（クールダウンあり）
        # =====================================================================
        if mec_rate < self.under:
            target_rate = min(1.0, self.under + self.migration_buffer)

            target_used = int(target_rate * mec_cap)
            needed = max(0, target_used - mec_used)

            if needed > 0 and cloud_nodes:
                now = time.time()

                # Cloud にいる Agent を priority（高→低）でソート
                cloud_sorted = sorted(cloud_agents, key=lambda x: x[1], reverse=True)

                for name, pr, from_node in cloud_sorted:
                    if needed <= 0:
                        break

                    # クールダウン適用（Cloud → MEC の場合のみ）
                    last = agents[name].ts
                    elapsed = now - last
                    if elapsed < self.cooldown:
                        print(f"[COOLDOWN] {name} skip ({elapsed:.1f}s/{self.cooldown}s)")
                        continue

                    # MEC のうち最も使用率が高いノードへ移動
                    to_node = max(
                        mec_nodes,
                        key=lambda n: load[n]["used"] / load[n]["capacity"]
                    )
                    actions.append((name, to_node))
                    needed -= 1

            return actions

        # =====================================================================
        # 3. 交換（Swap）フェーズ： MEC最小 < Cloud最大 の是正
        # =====================================================================
        if mec_agents and cloud_agents:
            # MEC: low priority, Cloud: high priority
            mec_min_agent = min(mec_agents, key=lambda x: x[1])       # (name, pr, node)
            cloud_max_agent = max(cloud_agents, key=lambda x: x[1])   # (name, pr, node)

            (mec_name,  mec_pr,  mec_node)  = mec_min_agent
            (cld_name, cld_pr, cloud_node)  = cloud_max_agent

            # swap条件: MECの最小 < Cloudの最大
            if mec_pr < cld_pr:
                # クールダウン判定(Cloud側のエージェントのみ)
                now = time.time()
                last = agents[cld_name].ts
                elapsed = now - last
                if elapsed < self.cooldown:
                    print(f"[COOLDOWN][SWAP] {cld_name} skip ({elapsed:.1f}s/{self.cooldown}s)")
                    return actions  # swapなし

                # swap 実施
                # Cloud → MEC
                to_mec = max(
                    mec_nodes,
                    key=lambda n: load[n]["used"] / load[n]["capacity"]
                )
                actions.append((cld_name, to_mec))

                # MEC → Cloud
                to_cloud = max(
                    cloud_nodes,
                    key=lambda n: load[n]["used"] / load[n]["capacity"]
                )
                actions.append((mec_name, to_cloud))

        return actions
