ARG PYTORCH="2.1.0"
ARG CUDA="11.8"
ARG CUDNN="8"

# pythonは3.8.12 pytorchのpythonバージョンは複雑 
FROM pytorch/pytorch:${PYTORCH}-cuda${CUDA}-cudnn${CUDNN}-devel

ENV TORCH_CUDA_ARCH_LIST="6.0 6.1 7.0 7.5 8.0 8.6+PTX" \
    TORCH_NVCC_FLAGS="-Xfatbin -compress-all" \
    CMAKE_PREFIX_PATH="$(dirname $(which conda))/../" \
    FORCE_CUDA="1" \
    DEBIAN_FRONTEND=noninteractive

# Avoid Public GPG key error
# https://github.com/NVIDIA/nvidia-docker/issues/1631
RUN apt-key del 7fa2af80 \
    && apt-key adv --fetch-keys https://developer.download.nvidia.com/compute/cuda/repos/ubuntu1804/x86_64/3bf863cc.pub \
    && apt-key adv --fetch-keys https://developer.download.nvidia.com/compute/machine-learning/repos/ubuntu1804/x86_64/7fa2af80.pub

# (Optional, use Mirror to speed up downloads)
# RUN sed -i 's/http:\/\/archive.ubuntu.com\/ubuntu\//http:\/\/mirrors.aliyun.com\/ubuntu\//g' /etc/apt/sources.list && \
#    pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple

# Install the required packages
RUN apt-get update \
    && apt-get install -y ffmpeg libsm6 libxext6 git ninja-build libglib2.0-0 libsm6 libxrender-dev libxext6 awscli\
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# Install MMEngine, MMCV and MMDetection
RUN pip install openmim && \
    mim install "mmengine" "mmcv>=2.0.0rc4" "mmdet>=3.0.0"

# AWS CLIの設定
ARG AWS_ACCESS_KEY_ID
ARG AWS_SECRET_ACCESS_KEY
ARG AWS_DEFAULT_REGION

# AWS CLIを使って認証ヘルパーを設定
RUN aws configure set aws_access_key_id $AWS_ACCESS_KEY_ID && \
    aws configure set aws_secret_access_key $AWS_SECRET_ACCESS_KEY && \
    aws configure set region $AWS_DEFAULT_REGION

# 認証ヘルパーを設定
RUN git config --global credential.helper '!aws codecommit credential-helper $@'
RUN git config --global credential.UseHttpPath true

# Install MMDetection3D
RUN conda clean --all \
    && git clone https://git-codecommit.ap-northeast-1.amazonaws.com/v1/repos/track_3d -b v1.0 --depth 1 /track_3d \
    && git clone https://git-codecommit.ap-northeast-1.amazonaws.com/v1/repos/deep_sort_3d -b v1.0 --depth 1 /track_3d/deep_sort_3d \
    && git clone https://github.com/open-mmlab/mmdetection3d.git -b v1.4.0 --depth 1 /track_3d/mmdetection3d \
    && cd /track_3d/mmdetection3d \
    && pip install --upgrade pip \
    && pip install --no-cache-dir -e . \
    && git clone https://github.com/mikel-brostrom/yolo_tracking.git -b v10.0.40 /track_3d/yolo_tracking \
    && cd /track_3d/yolo_tracking \
    && pip install -v -e . \
    && cp -r /track_3d/mmdetection3d_patch/mmdet3d/ /track_3d/mmdetection3d/
  
WORKDIR /track_3d
