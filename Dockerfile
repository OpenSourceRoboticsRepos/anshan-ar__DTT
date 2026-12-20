# Replication image for DTT (Deep Tri-Training, RA-L 2022) on PASCAL VOC 2012, single GPU.
#
# Build:   docker build -t osrr/anshan-ar__dtt:demo .
# Data (official sources, ~3.4 GB download, ~4 GB after preparation): see docker/fetch_voc.sh
#   bash docker/fetch_voc.sh <data-dir>          # writes <data-dir>/pascal_voc
# Demo (smoke run of all four stages: 20 iterations each, 50 val images, ~5 min on one GPU):
#   docker run --rm --gpus all --shm-size=8g -v <data-dir>/pascal_voc:/data/pascal_voc:ro osrr/anshan-ar__dtt:demo
# Reduced experiment of the replication log (VOC 1/8, ResNet-50, crop 321, batch 8, 8000 iters/stage):
#   docker run --rm --gpus all --shm-size=8g -v <data-dir>/pascal_voc:/data/pascal_voc:ro -v <out>:/out \
#     -e DTT_ITERS=8000 -e DTT_TRI_CYCLES=200 -e DTT_N_EVAL=0 osrr/anshan-ar__dtt:demo
#
# The upstream training scripts need 4-8 GPUs, apex, a CPS checkpoint and hard-coded /DTT paths;
# docker/dtt_reduced.py re-runs their stages on one GPU with the repo's network, data loader,
# CutMix masks and evaluator (see CLAUDE.md).
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

RUN pip install --no-cache-dir easydict==1.13 opencv-python-headless==4.10.0.84 scipy==1.13.1 \
        "numpy<2" tqdm

RUN useradd -m -u 1000 dtt
# The repo's config.py requires its path to contain "TorchSemiSeg".
COPY --chown=dtt:dtt . /opt/TorchSemiSeg
ENV TORCH_HOME=/opt/torch DTT_DIR=/opt/TorchSemiSeg/voc8.res50v3+.DTT \
    DTT_DATA=/data/pascal_voc DTT_OUT=/out \
    DTT_ITERS=20 DTT_TRI_CYCLES=2 DTT_N_EVAL=50 PYTHONUNBUFFERED=1
# ImageNet ResNet-50 (torchvision) as the backbone initialisation.
RUN python -c "import torchvision; torchvision.models.resnet50(weights='IMAGENET1K_V1')" \
    && chmod -R a+rX /opt/torch && mkdir -p /out && chown dtt:dtt /out
USER dtt
WORKDIR /opt/TorchSemiSeg
CMD ["bash", "docker/run_demo.sh"]
