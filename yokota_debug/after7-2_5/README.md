# after7-2_5 (2026-05-20 保存)

7-2 ⑤ 達成後、2026-05-20 に行った 7-1 strict 試行の結果コード。

## 含まれるファイル
- `sync.py` … Co-SIM 側 (実体は /home/ubuntu/proto_demo_20260415_FB/yokotafolda/sync.py)
- `agent_serve.yaml` … 基盤側 config/test/

## 7-2 ⑤ からの追加変更
### sync.py
1. `_get_camera_pose_meta()` 戻り値を `{"camera": {"world-position":..., "world-euler":...}}` で包む (track_3d.py:237 が期待する形式に合わせる)
2. cam_0 の world position 取得: `vehicles_updated_data` から t_0 transform を引き、Y-flip + z+92 で基盤側座標系へ変換
3. `_recogs_to_detections()` 採用ロジックに `cam_spec == "cam0"` filter 追加 (cam_0 由来 recogs だけ JBC に流す。cam_5 等は NEIGHBOR_QUERY トリガー専用)

### agent_serve.yaml
- `discovery.neighbor_distance`: 100.0 → 100000.0 (cm/m 単位ズレ回避ハック、7-1 ハックの再適用)

## 7-1 strict 未到達の判明事項
- moving cam (cam_0) の `ingest_frame()` は recogs を返さない設計のため、上記 filter を入れても **cam_0 由来 recogs が /ingest レスポンスに存在しない**
- cam_0 の検知は `observe_frame_at` で計算され Track3DGlobal の内部 tracker に取り込まれるのみで、sync.py / JBC へ届く経路が無い
- 突破には track_3d.py の moving 分岐改修 (observe_frame_at の結果を保存 → 次回 ingest_frame レスポンスに乗せる) + image rebuild + push が必要

## バックアップ
revert 元 (=7-2 ⑤ EOD 状態):
- sync.py: `/home/ubuntu/proto_demo_20260415_FB/yokotafolda/sync.py.bak_before_camera_wrap_20260520_001134`
- agent_serve.yaml: `/home/ubuntu/agent-serve-multicam-tracking/config/test/agent_serve.yaml.bak_before_neighbor_distance_20260520_014926`
