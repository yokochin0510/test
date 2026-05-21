# 速度推定デモの AgentServe 実装

本プロジェクトは **Ray + AgentServe + Triton** を活用して、複数カメラによる 3D 物体追跡・速度推定を行うデモ実装です。  
静的カメラによるイベント検出と、移動カメラ群によるグローバルトラッキングを統合した構成となっています。

---

## プロジェクト構成

```bash
proto_demo/
│
├── src/ # AgentServe（エージェント管理・配置基盤）
│ ├── scheduler_policy/     # 配置ポリシー群（binpack / priority など）
│ ├── discovery_strategy/   # 近傍探索アルゴリズム（距離ベースなど）
│ ├── agent_serve.py        # エントリーポイント（Controller / Scheduler / Directory を起動）
│ ├── controller.py         
│ ├── node.py               
│ ├── scheduler.py          
│ ├── agent_directory.py    
│ ├── directory_access.py  
│ ├── agent_discovery.py    
│ ├── discovery_access.py   
│ ├── agent_handle.py       
│ ├── agent_call.py         
│ ├── decorators.py         
│ ├── migratable.py         
│ ├── priority_normalizer.py 
│ └── __init__.py
│
├── timekeeper.py # 秒ループ管理
│
├── track_3d.py # 各カメラの 3D tracking（DeepSORT3D）
├── track_3d_global.py # グローバルトラッキング統合
│
├── utils.py # 出力結果の可視化
│
├── serve_ingress.py # HTTP で受け取ったフレームを各トラッキングに流す(RayServe)
├── serve_bootstrap_ingress.py # Ray Serve アプリの起動・デプロイ管理
├── replay_remote_launcher.py # S3 のデータを ingress に送る
│
├── docker/ # Docker ビルド環境
├── config/ # Ray cluster / AgentServe 設定
├── patches/ # 既存リポジトリを利用する際の変更点
│
├── tools/ # 補助用スクリプト
│ ├── test_post_frame.py # 画像を1フレームだけ送信
│ ├── convert_annotation.py # 新シミュレータのアノテーションを変換
│ ├── extract_mp4_frames.py # 新シミュレータの動画をjpgに分割
│ ├── create_video.py # 出力結果などの動画化
│ └── vis_gt_bev.py # メタデータのGTを動画化
│
└── main.py # デモ実行エントリポイント（リモート）
```

---

## 実行手順（リモート）

### 1.proto_demoとray_protoのクローン

CodeCommitからこのリポジトリとray_protoをクローンし、変更点を上書きする。
※ ray_protoはv0.0.6を利用

```bash
git clone https://git-codecommit.ap-northeast-1.amazonaws.com/v1/repos/proto_demo -b v0.0.4
cd proto_demo
git clone https://git-codecommit.ap-northeast-1.amazonaws.com/v1/repos/deep_sort_3d -b v1.0 --depth 1
git clone https://git-codecommit.ap-northeast-1.amazonaws.com/v1/repos/ray_proto -b v0.0.6 
cp -r patches/src/* ray_proto/src
cp -r ray_proto/src ./
```

### 2. EKS クラスタの起動

<https://ap-northeast-1.console.aws.amazon.com/eks/clusters?region=ap-northeast-1>

クラスター画面から「クラスターを作成」

|設定|パラメータ|
|:--|:--|
|名前|適当な名前|
|Kubernetes バージョン|1.34|
|クラスター IAM ロール|適当なロール|
|ノード IAM ロール|EKSNodeRole|
|VPC|vpc-0b5a54d213523ac7b / dpenv-vpc|
|サブネット|dpenv-private-subnet, dpenv-private-subnet-2|

クラスター画面に戻ったら「クラスター名→コンピューティング→ノードグループの追加→ノードグループの作成」から、2つのCPUノードと2つのGPUノードを作成。

※ノードグループの名前でリソースを指定しているため、名前の変更は不可。

#### GPU側
|設定|パラメータ|
|:--|:--|
|名前|gpu-group-mec, gpu-group-cloud|
|ノードIAMロール|EKSNodeRole|
|AMIタイプ|Bottlerocket NVIDIA(BOTTLEROCKET_x86_64_NVIDIA)|
|キャパシティータイプ|On-Demand|
|インスタンスタイプ|g4dn.xlarge|
|ディスクサイズ|100GB|
|ノード|1|
|サブネット|dpenv-private-subnet, dpenv-private-subnet-2|

#### CPU側
|設定|パラメータ|
|:--|:--|
|名前|cpu-group-mec, cpu-group-cloud|
|ノードIAMロール|EKSNodeRole|
|AMIタイプ|Bottlerocket (BOTTLEROCKET_x86_64)|
|キャパシティータイプ|On-Demand|
|インスタンスタイプ|m7i.4xlarge|
|ディスクサイズ|100GB|
|ノード|1|
|サブネット|dpenv-private-subnet, dpenv-private-subnet-2|

```bash
kubectl apply -f config/test/ray-cluster-test.yaml
kubectl get pods
```

すべてのポッドがRUNNING になったことを確認。

※GPU側は自動でRay Serve管理のTritonInferenceServerが立ち上がる。（詳細はray_serve_triton_buildリポジトリ参照）

### 3. ポート転送

別ターミナルで実行（クライアント接続：10001, ダッシュボード：8265, Ray Serve HTTP:8000）

```bash
kubectl port-forward service/ray-cluster-head-svc 10001:10001
kubectl port-forward service/ray-cluster-head-svc 8000:8000
kubectl port-forward service/ray-cluster-head-svc 8265:8265
```

### 4. デモ実行

※ クライアント側にPython 3.10.12, ray 2.51.1が必要

```bash
python3 main.py --fps 10 -c config/test/agent_serve.yaml --output-path output/test/
```

main.py が実行する内容：

- AgentServe 初期化
- TimeKeeper の秒ループ開始
- 標準出力を待機


```bash
python3 replay_remote_launcher.py \
  --ray-address ray://127.0.0.1:10001 \
  --namespace proto-demo \
  --resource-name n2-cloud \
  -- \
  --bucket traffic-sim \
  --video-prefix processed/20260323_light/video \
  --anno-prefix processed/20260323_light/annotation \
  --ingest-url http://ray-cluster-head-svc:8000/ingest \
  --fps 10 \
  --slowdown 3.0 \
  --static-cameras 105,106,115 \
  --output-dir output/test/
```
---

## 各種設定

|項目|ファイル|
|:--|:--|
|入出力ディレクトリ・動画設定|main.py|
|トラッカーのパラメータ|track_3d_global.py|
|Ray クラスタの設定|config/test/ray-cluster-test.yaml|
|AgentServe の設定（Node・Policy 等）|config/test/agent_serve.yaml|
|Triton モデル設定|models/fcos3d_and_osnet_x0_25/fcos3d_mmdetection3d/1/model_setting.py|
|出力の鳥観図の大きさなどの設定|timekeeper.py|

agent_serve.yamlで定義されたlocationsの名前に従って、TritonInferenceServerのhandleを使い分ける。

- 名前に「-cloud」が含まれる場合：cloud
- それ以外の名前：mec


---

## Docker イメージ作成手順

main.py以外のソースコードを変更した場合は再ビルドが必要。

### 1.AWS ECR にログイン

```bash
aws ecr get-login-password --region ap-northeast-1 \
  | docker login --username AWS \
    --password-stdin 854143912713.dkr.ecr.ap-northeast-1.amazonaws.com
```

### 2.Docker ビルド

```bash
docker build -t proto_demo:latest -f docker/Dockerfile .
```

※Dockerfileは.head, .workerに用途別で分かれている。

### 3. タグ付与

※ タグ名は既存と被らないように

```bash
docker tag proto_demo:latest \
  854143912713.dkr.ecr.ap-northeast-1.amazonaws.com/ray_experiments:〇〇
```

### 4. Push

```bash
docker push \
  854143912713.dkr.ecr.ap-northeast-1.amazonaws.com/ray_experiments:〇〇
```

### 5.configファイルの更新

config/test/ray-cluster-test.yamlでイメージ部分を更新。

```bash
image: 854143912713.dkr.ecr.ap-northeast-1.amazonaws.com/ray_experiments:〇〇
```

---

## システム出力の可視化

推論結果はエントリーポイントで指定したS3のoutput_pathに出力される。
img/bev/が追跡・速度推定の鳥観図である。
tools/create_video.pyで動画化が可能。

```bash
python3 tools/create_video.py traffic-sim/output/test/img/bev -o out.mp4 --fps 10
```

---

## 新シミュレータ動画の実行準備

新シミュレータの出力を読み込むには、動画の変換とアノテーションの変換が必要。

### 1.動画の変換

ローカルの動画を1フレームずつjpgに変換して、S3に保存する。
metadataのsumo_timeを参照して開始フレームを特定するため、metadataファイルも指定する。

```bash
python3 tools/extract_mp4_frames.py cam_〇.mp4 traffic-sim/processed/input_dir/video/cam_〇/ --metadata-json fixed.cam〇.json --dt 0.1 --fps 10 --overwrite
```

### 2.アノテーションの変換

ローカルのmetadataを1フレームごとのjsonに変換して、S3に保存する。

```bash
python3 tools/convert_annotation.py metadata_dir traffic-sim/processed/input_dir/annotation/ --dt 0.1 --overwrite --subdir-by-name
```