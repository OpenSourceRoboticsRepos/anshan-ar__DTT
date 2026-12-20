# CLAUDE.md

## What this is

Code for "Deep Tri-Training for Semi-Supervised Image Segmentation" (DTT, An et al., IEEE RA-L 2022).
DTT trains three DeepLabv3+ networks for semi-supervised semantic segmentation: each network is
updated with pseudo labels voted by the other two, batches with low two-teacher agreement are
skipped, and at test time the three networks vote. The code is a fork of the CPS codebase
(TorchSemiSeg, Chen et al., CVPR 2021).

## Layout

- `voc8.res50v3+.DTT/`, `city8.res50v3+.DTT/`: PASCAL VOC and Cityscapes experiments (despite the
  folder name, `network.py` builds ResNet-101 deep-stem backbones).
  - `config.py`: paths (`volna` env var, a folder whose path must contain `TorchSemiSeg`),
    labeled ratio, crop 512, batch 16, 40 epochs, lr 0.005.
  - `train.py`: two-branch supervised training (the CPS loss is replaced by the supervised loss).
  - `train_single.py` (stage 2): loads a CPS+CutMix checkpoint from TorchSemiSeg
    (`/DTT/exp.voc/voc8.res50v3+.CPS+CutMix/ckpt/1-4-R101/epoch-last.pth`, not released) into
    branches 1-2, trains a fresh branch 3 on the CutMix-mixed argmax of branch1+branch2 logits plus
    the labeled loss. Needs `torch.distributed` + apex.
  - `tri_training.py` (stage 3): loads the stage-2 checkpoint (`/DTT/CPS-101-1-4-single/...`), then
    cycles over the three branches; branch i is updated (lr 1e-6, pseudo-label loss only) on an
    unlabeled CutMix batch once the other two agree on > 90 % of pixels; evaluates the 3-branch
    vote every 10 cycles. Hard-coded `cuda:1`.
  - `network.py` / `network_3.py`, `dataloader.py` (VOC layout `train_aug/{image,label}`,
    `val/{image,label}`), `mask_gen.py` (CutMix boxes), `eval.py`.
- `furnace/`: CPS engine (evaluator, lr policy, logger, image utils, bundled apex).
- `DTT.yaml`: original conda env (Python 3.6, CUDA 9). No checkpoints are released.

## Replication files (untracked, added by OSRR)

- `Dockerfile`: PyTorch 2.5.1 / CUDA 12.4 image; downloads torchvision ImageNet ResNet-50 weights.
- `docker/fetch_voc.sh <dir>`: downloads VOC 2012 (Oxford), SBD (Berkeley) and the CPS 1/8 split
  lists (TorchSemiSeg GitHub), then runs `docker/prepare_voc.py` to build `<dir>/pascal_voc`.
- `docker/dtt_reduced.py`: single-GPU re-run of the stages with the repo's modules: supervised
  baseline, CPS+CutMix stage 1, `train_single.py` stage 2, `tri_training.py` stage 3; evaluates
  each with the repo's `Evaluator` on VOC val. Env vars: `DTT_ITERS`, `DTT_TRI_CYCLES`,
  `DTT_N_EVAL`, `DTT_CROP` (321), `DTT_BATCH` (8), `DTT_LR` (0.005), `DTT_RATIO` (8), `DTT_AMP` (1),
  `DTT_STAGES` (sup,cps,dtt2,dtt3), `DTT_OUT` (/out).
  Deviations from upstream: ResNet-50 with torchvision weights and a 7x7 stem (instead of the
  ResNet-101 deep-stem file), one GPU, plain BatchNorm, AMP, smaller crop and batch, fewer iterations.
- `docker/run_demo.sh`: default CMD; prints `[demo] RESULT: PASS|FAIL`.

## Docker

```
docker build -t osrr/anshan-ar__dtt:demo .
bash docker/fetch_voc.sh <data>
docker run --rm --gpus all --shm-size=8g -v <data>/pascal_voc:/data/pascal_voc:ro osrr/anshan-ar__dtt:demo
```
The default run is a smoke test (20 iterations per stage, 50 val images). Set `DTT_ITERS=8000
DTT_TRI_CYCLES=200 DTT_N_EVAL=0` and mount `-v <out>:/out` for the reduced experiment (~3 h on an
RTX 3080 Laptop). A GPU is required (no CPU path for training; evaluation alone could run on CPU
with code changes).
