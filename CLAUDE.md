# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

Ray + AgentServe + Triton を使った複数カメラによる 3D 物体追跡・速度推定のデモ実装。静的カメラによるイベント検出と移動カメラ群によるグローバルトラッキングを統合する。

## セットアップ・実行コマンド

**依存関係インストール**
```bash
pip install -r requirements.txt
```

**デモ実行（EKS クラスタへの接続前提）**
```bash
# ポート転送（別ターミナルで）
kubectl port-forward service/ray-cluster-head-svc 10001:10001
kubectl port-forward service/ray-cluster-head-svc 8000:8000
kubectl port-forward service/ray-cluster-head-svc 8265:8265

# メイン起動
python3 main.py --fps 10 --lookback-frames 10 -c config/test/agent_serve.yaml --output-path output/test/
```

**S3 からデータを再生**
```bash
python3 replay_s3_to_ingress.py \
  --bucket traffic-sim \
  --video-prefix processed/20260323_light/video \
  --anno-prefix processed/20260323_light/annotation \
  --ingest-url http://127.0.0.1:8000/ingest \
  --fps 10 --lookback-frames 10 --static-cameras 105,106,115
```

**1 フレームだけテスト送信**
```bash
python3 tools/test_post_frame.py
```

**出力動画の作成**
```bash
python3 tools/create_video.py traffic-sim/output/test/img/bev -o out.mp4 --fps 10
```

**新シミュレータ動画の変換**
```bash
python3 tools/extract_mp4_frames.py cam_X.mp4 traffic-sim/processed/input_dir/video/cam_X/ --metadata-json fixed.camX.json --dt 0.1 --fps 10 --overwrite
python3 tools/convert_annotation.py metadata_dir traffic-sim/processed/input_dir/annotation/ --dt 0.1 --overwrite --subdir-by-name
```

**Docker イメージ再ビルド**（`main.py` 以外を変更した場合）
```bash
aws ecr get-login-password --region ap-northeast-1 | docker login --username AWS --password-stdin 854143912713.dkr.ecr.ap-northeast-1.amazonaws.com
docker build -t proto_demo:latest -f docker/Dockerfile .
docker tag proto_demo:latest 854143912713.dkr.ecr.ap-northeast-1.amazonaws.com/ray_experiments:<タグ名>
docker push 854143912713.dkr.ecr.ap-northeast-1.amazonaws.com/ray_experiments:<タグ名>
# config/test/ray-cluster-test.yaml の image: フィールドも更新する
```

## アーキテクチャ

### データフロー

```
HTTP フレーム
  → IngestRouter (serve_ingress.py, Ray Serve)
  → AgentServe.request("spawn") でカメラごとに Track3D エージェントを生成
  → TimeKeeper.touch_camera() で global_frame_index を更新
  → Track3D エージェントに ingest_frame() を送信
  → TimeKeeper の tick ループが Track3DGlobal.receive() を呼び出してフュージョン
  → ArtifactExporter が BEV 画像を S3 に保存
```

### 主要コンポーネント

**`src/` — AgentServe フレームワーク**（エージェント管理基盤）

| ファイル | 役割 |
|---|---|
| `agent_serve.py` | 外部 API 窓口。spawn / kill / migrate / flush アクションを受け付け Scheduler に委譲 |
| `controller.py` | config の `nodes` 定義に基づいて Node アクターを生成・管理 |
| `scheduler.py` | エージェントの配置・マイグレーションを担当。スケジューリングポリシーを適用 |
| `agent_directory.py` | 稼働中エージェントの name → ActorHandle レジストリ |
| `agent_discovery.py` | 近傍エージェント探索（距離ベース） |
| `agent_handle.py` / `agent_call.py` | リモートエージェントへのプロキシ呼び出し |
| `migratable.py` | ライブマイグレーション対応エージェントの Mixin |
| `scheduler_policy/` | binpack / priority_binpack / fairness など配置ポリシー群 |
| `discovery_strategy/` | euclidean_distance / geo_grid など近傍探索アルゴリズム |

**アプリケーション層**（リポジトリルート）

| ファイル | 役割 |
|---|---|
| `main.py` | エントリーポイント。Ray クラスタ接続、AgentServe と TimeKeeper を起動 |
| `timekeeper.py` | グローバルフレームの tick ループと GC（アイドルカメラの Track3D を kill）を管理する Ray アクター |
| `serve_ingress.py` | Ray Serve デプロイメント。HTTP でフレームを受け取り Track3D に流す |
| `serve_bootstrap_ingress.py` | Ray Serve アプリの起動・デプロイ管理 |
| `track_3d.py` | カメラごとの 3D 追跡エージェント（DeepSORT3D） |
| `track_3d_global.py` | 全カメラ結果を統合するグローバルトラッキングエージェント |
| `utils.py` | `ArtifactExporter` Ray アクター。BEV 可視化画像を S3 へ出力 |

### エージェント配置ロジック

`config/test/agent_serve.yaml` でノード（`n1-mec`, `n2-cloud`）とスケジューリングポリシーを定義。

- **移動カメラ** (`role=moving`) → `MEC` ロケーション → `n1-mec` ノードに配置
- **静的カメラ** (`role=static`) → `CLOUD` ロケーション → `n2-cloud` ノードに配置
- **Track3DGlobal** → 常に `CLOUD` に配置

ノード名に `-cloud` を含む場合は Triton の cloud インスタンスを、それ以外は mec インスタンスを使用。

### 時間同期（TimeKeeper）

静的カメラが送信する `global_frame_index` をマスタークロックとして使用。`_tick_loop` は静的カメラから最新フレームインデックスを受け取った後にのみ動作し、Track3DGlobal のフュージョンを順序保証で駆動する。

### 主要な設定ファイル

| 設定項目 | ファイル |
|---|---|
| ノード構成・スケジューリングポリシー | `config/test/agent_serve.yaml` |
| EKS クラスタ・Kubernetes 構成 | `config/test/ray-cluster-test.yaml` |
| BEV 出力範囲（x_min/x_max など） | `timekeeper.py` の `TimeKeeper.__init__` |
| トラッカーパラメータ | `track_3d_global.py` |
| Triton モデル設定 | `models/fcos3d_and_osnet_x0_25/fcos3d_mmdetection3d/1/model_setting.py` |

## 依存関係

- Python 3.10.12
- ray\[default,client,serve\] == 2.51.1
- `src/` は `ray_proto` v0.0.6 の差分を `patches/` で上書きしたもの
