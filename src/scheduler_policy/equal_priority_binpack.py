import time
from typing import Dict, List
from ._base import PolicyBase, NodeLoad, Entry

class EqualPriorityBinPackPolicy(PolicyBase):
    """優先度一定・MEC優先binpack＋Cloud補完ポリシー"""

    ALIAS = "equal_priority_binpack"

    def __init__(self, overload_threshold=0.8, underload_threshold=0.5, cooldown_sec=60, locations: dict[str, list[str]] = None, **_):
        self.over = overload_threshold
        self.under = underload_threshold
        self.cooldown = cooldown_sec
        self.history = []  # 稼働率履歴

        # location グループ定義（YAML）
        self.groupmap = locations or {}
        self.node_to_group = {
            nid: g for g, nodes in self.groupmap.items() for nid in nodes
        }

    def place(self, nodes, load, *, agents, meta) -> str:
        # location判定
        mec_nodes   = self.groupmap.get("MEC", [])
        cloud_nodes = self.groupmap.get("CLOUD", [])

        requested = meta.get("location")
        # 明示 location があればそれを最優先
        if requested in self.groupmap:
            target_pool = [n for n in self.groupmap[requested] if n in nodes]
            candidates = [n for n in target_pool if load[n]["used"] < load[n]["capacity"]]
            if not candidates:
                raise RuntimeError(f"No node available for requested location={requested}")
            return max(candidates, key=lambda n: load[n]["used"] / load[n]["capacity"])
        
        # MEC全体の稼働率を計算
        mec_used = sum(load[n]["used"] for n in mec_nodes)
        mec_cap  = sum(load[n]["capacity"] for n in mec_nodes)
        mec_rate = mec_used / mec_cap if mec_cap else 1.0

        # MECがオーバーロード閾値以上ならCloudへ新規配置、未満ならMECへ配置する
        target_pool = cloud_nodes if mec_rate >= self.over else mec_nodes

        # 空きがあるノードだけを候補に抽出し、候補が1つもなければ配置不能としてRuntimeError
        candidates = [n for n in target_pool if load[n]["used"] < load[n]["capacity"]]
        if not candidates:
            raise RuntimeError("No node available for placement")

        # 候補の中で"利用率が最大"のノードを選択する
        return max(candidates, key=lambda n: load[n]["used"] / load[n]["capacity"])

    def decide(
        self,
        load: NodeLoad,
        agents: Dict[str, Entry],
    ) -> Dict[str, str]:
        mec_nodes   = self.groupmap.get("MEC", [])
        cloud_nodes = self.groupmap.get("CLOUD", [])

        # MEC全体の稼働率を再計算
        mec_used = sum(load[n]["used"] for n in mec_nodes)
        mec_cap  = sum(load[n]["capacity"] for n in mec_nodes)
        mec_rate = mec_used / mec_cap if mec_cap else 1.0

        now = time.time()
        migrations: Dict[str, str] = {}

        # MECがアンダーロードならCloud→MECへ移動(オーバーロード閾値に到達するまで移動可)
        if mec_rate < self.under:
            target_used = int(mec_cap * self.over)
            needed = target_used - mec_used
            if needed <= 0:
                return {}

            # Cloud全体でFIFO（dict挿入順）で拾う
            count = 0
            for name, entry in agents.items():
                if entry.node_id not in cloud_nodes:
                    continue

                last = entry.ts
                elapsed = now - last

                # クールダウン中
                if elapsed < self.cooldown:
                    print(f"[COOLDOWN] {name} skip ({elapsed:.1f}s/{self.cooldown}s)")
                    continue

                # MECに空きがあるノードへ移動
                candidates = [n for n in mec_nodes if load[n]["used"] < load[n]["capacity"]]
                if not candidates:
                    break

                target = max(candidates, key=lambda n: load[n]["used"] / load[n]["capacity"])
                migrations[name] = target

                count += 1
                if count >= needed:
                    break

        return migrations
