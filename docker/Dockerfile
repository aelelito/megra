# MeGRA environment: Ubuntu 22.04, CUDA 12.8, Python 3.11, PyTorch 2.7.1 (cu128) and the exact package set of the
# environment the thesis results were produced with (docker/requirements.lock, from `pip freeze` of that image).
# The image holds the environment and the MeGRA code; models and data are mounted at run time (see README).
#
#   docker build -t megra -f docker/Dockerfile .
#
# Compiled extensions are built for TORCH_CUDA_ARCH_LIST (Ampere A100 8.0 / RTX 30xx, A40 8.6, Ada L40 / RTX 40xx 8.9,
# Hopper 9.0, + PTX). Building takes about 1 h (pytorch3d, detectron2, gsplat, torch-scatter are compiled).
FROM nvidia/cuda:12.8.1-devel-ubuntu22.04

ARG TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0+PTX"
ARG MAX_JOBS=8
ENV DEBIAN_FRONTEND=noninteractive \
    PATH=/opt/conda/bin:$PATH \
    CUDA_HOME=/usr/local/cuda \
    TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST} \
    FORCE_CUDA=1 \
    MAX_JOBS=${MAX_JOBS} \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    LIDRA_SKIP_INIT=true

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential git git-lfs wget curl ca-certificates pkg-config cmake ninja-build ffmpeg \
        libgl1 libglib2.0-0 libsm6 libxext6 libxrender1 libegl1 libglvnd0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Python 3.11 (Miniforge)
RUN wget -q https://github.com/conda-forge/miniforge/releases/download/25.3.1-0/Miniforge3-25.3.1-0-Linux-x86_64.sh -O /tmp/mf.sh \
    && bash /tmp/mf.sh -b -p /opt/conda && rm /tmp/mf.sh \
    && conda install -y python=3.11.15 pip=26.0.1 setuptools=69.5.1 wheel=0.46.3 && conda clean -afy

# PyTorch
RUN pip install --index-url https://download.pytorch.org/whl/cu128 \
        torch==2.7.1+cu128 torchvision==0.22.1+cu128 torchaudio==2.7.1+cu128

# every other pure / binary package at the exact version of the thesis environment (no resolver: exact set)
COPY docker/requirements.lock /tmp/requirements.lock
RUN pip install --no-deps -r /tmp/requirements.lock

# binary wheels built against torch 2.7 / CUDA 12
RUN pip install --no-deps xformers==0.0.31.post1 \
    && pip install --no-deps kaolin==0.18.0 -f https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.7.1_cu128.html \
    && pip install --no-deps \
        https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.7cxx11abiTRUE-cp311-cp311-linux_x86_64.whl \
    && pip install --no-deps spconv-cu126==2.3.8 cumm-cu126==0.7.11

# compiled from source at the commits of the thesis environment
RUN pip install --no-deps --no-build-isolation torch-scatter==2.1.2 \
    && pip install --no-deps --no-build-isolation \
        "git+https://github.com/facebookresearch/pytorch3d.git@75ebeeaea0908c5527e7b1e305fbc7681382db47" \
    && pip install --no-deps --no-build-isolation \
        "git+https://github.com/facebookresearch/detectron2.git@02b5c4e295e990042a714712c21dc79b731e8833" \
    && pip install --no-deps --no-build-isolation \
        "git+https://github.com/nerfstudio-project/gsplat.git@2323de5905d5e90e035f792fe65bad0fedd413e7" \
    && pip install --no-deps \
        "git+https://github.com/EasternJournalist/utils3d.git@3913c65d81e05e47b9f367250cf8c0f7462a0900" \
        "git+https://github.com/microsoft/MoGe.git@a8c37341bc0325ca99b9d57981cc3bb2bd3e255b"

# import check (no GPU needed)
RUN python -c "import torch, pytorch3d, detectron2, gsplat, kaolin, spconv, torch_scatter, xformers, flash_attn, sam3, \
moge, utils3d, nuscenes, hdbscan, open3d, sklearn, shapely, cv2; print('torch', torch.__version__, 'cuda', torch.version.cuda)"

# MeGRA code (also works mounted over /workspace/megra instead)
COPY . /workspace/megra
WORKDIR /workspace/megra
ENV PYTHONPATH=/workspace/megra \
    MEGRA_MODELS=/models \
    MEGRA_DATA=/data \
    TORCH_HOME=/models/cache/torch \
    HF_HOME=/models/cache/huggingface
CMD ["bash"]
