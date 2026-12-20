---
venue: RAL
year: 2022
repo: anshan-ar__DTT
url: https://github.com/anshan-ar/DTT
commit: fe234b0
paper: Deep Tri-Training for Semi-Supervised Image Segmentation
languages: Python (PyTorch), CUDA (bundled apex)
ros: none
upstream_docker: none
replication_files: "CLAUDE.md, Dockerfile, docker/ (dtt_reduced.py, prepare_voc.py, fetch_voc.sh, run_demo.sh)"
base_image: pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime
gpu_required: "yes"
data: "downloaded (PASCAL VOC 2012 trainval 2.0 GB from Oxford, SBD benchmark.tgz 1.4 GB from Berkeley, CPS 1/8 split lists from the TorchSemiSeg GitHub repo; ~4 GB prepared)"
demo: "run_demo.sh -> docker/dtt_reduced.py: supervised baseline, CPS+CutMix stage 1, DTT stage 2 (train_single.py logic) and stage 3 (tri_training.py logic) on VOC 1/8 labels, each evaluated on VOC val with the repo's Evaluator; default is a 20-iteration smoke run, env vars give the reduced experiment"
run_command: "docker build -t osrr/anshan-ar__dtt:demo . && bash docker/fetch_voc.sh <data> && docker run --rm --gpus all --shm-size=8g -v <data>/pascal_voc:/data/pascal_voc:ro -v <out>:/out -e DTT_ITERS=6000 -e DTT_TRI_CYCLES=200 -e DTT_N_EVAL=0 osrr/anshan-ar__dtt:demo"
result: partial
result_detail: "No released checkpoints; the paper's VOC schedule (ResNet-101, crop 512, batch 16, 40 epochs x 3 stages) is ~50 GPU-h on this GPU, so a reduced run was made (1/8 labels, ResNet-50, crop 321, batch 8, 6000 iters/stage, ~1.8 GPU-h, 4.6 h wall). VOC val mIoU (1449 images): supervised 56.59, our CPS stage-1 reimplementation collapsed to 15.11 (branch1), DTT stage-2 branch 3 37.54, DTT 3-model vote 17.64 after stage 2 and 21.46 after stage 3. Pre-set criterion (DTT vote > supervised) FAILED [demo] RESULT: FAIL; the cause is likely the stage-1 collapse in our reimplementation (stage 1 is not in the DTT repo), so DTT itself was not fairly tested. Paper numbers not available (paywalled)"
fixes: "train_single.py/tri_training.py need 4-8 GPUs, apex, an unreleased CPS checkpoint and hard-coded /DTT paths and cuda:1 -> single-GPU driver docker/dtt_reduced.py reusing the repo's network, VOC loader, CutMix masks, lr policy and Evaluator; CPS+CutMix stage 1 (TorchSemiSeg) reimplemented; ResNet-101 deep-stem ImageNet file unavailable -> torchvision ResNet-50 IMAGENET1K_V1 with 7x7 stem; SyncBN -> BatchNorm2d; AMP; collections.Iterable removed in Python 3.10 -> alias to collections.abc; VOC palette PNGs and SBD .mat labels converted to index PNGs (docker/prepare_voc.py); GPU at 87 C -> thermal pause at 84 C, resume at 78 C"
image_size: 6.8 GB
build_minutes: 3
work_minutes: 380
date: "2026-12-20"
---

## Summary

DTT trains three DeepLabv3+ segmentation networks for semi-supervised segmentation. Each network is
updated with pseudo labels from a vote of the other two. Unlabeled batches where the two teachers
agree on too few pixels are skipped, and at test time all three networks vote. The repository is a
fork of the CPS codebase (TorchSemiSeg). It releases no checkpoints and trains in three stages:
1. CPS+CutMix from TorchSemiSeg. This stage is not in this repo; `train_single.py` loads its
   checkpoint from a hard-coded path.
2. `train_single.py`: a fresh third network learns from the CutMix-mixed vote of the first two.
3. `tri_training.py`: cyclic tri-training at lr 1e-6, with the agreement filter r > 0.9.

A speed test put the paper's PASCAL VOC schedule at about 50 GPU-hours on the RTX 3080 Laptop, so I
ran a clearly reduced experiment: VOC 1/8 labels, ResNet-50, crop 321, batch 8, 6000 iterations per
stage. It used a supervised-only baseline from the same code and budget, and a single-GPU
reimplementation of the stages. The pipeline ran end to end. Our stage-1 CPS model collapsed,
though: 15.1 mIoU against 56.6 for the supervised baseline. The DTT stages inherited the collapse
(3-model vote 17.6 after stage 2, 21.5 after stage 3), so the pass criterion set in advance failed.
Stage 1 is our reimplementation, not upstream code, so this run does not fairly test DTT. The
result is `partial`.

## Repository

- `voc8.res50v3+.DTT/` (VOC) and `city8.res50v3+.DTT/` (Cityscapes, not used: it needs
  registration). Despite the folder name, `network.py:44` builds a ResNet-101 deep-stem backbone
  (`resnet101_v1c.pth`, `config.py:56`).
- `config.py`: labeled ratio 4, crop 512, batch 16, lr 0.005, 40 epochs. `niters_per_epoch` is
  max(labeled, unlabeled) / batch.
- `train.py`: two-branch training whose "CPS" loss is replaced by the supervised loss
  (`cps_loss = loss_sup`).
- `train_single.py`: loads `/DTT/exp.voc/voc8.res50v3+.CPS+CutMix/ckpt/1-4-R101/epoch-last.pth`
  (TorchSemiSeg CPS+CutMix) into branches 1-2. It re-initialises branch 3's head and trains branch 3
  with CE(student on the CutMix image, argmax(t1 + t2)) plus the labeled CE. It needs
  `torch.distributed` and apex.
- `tri_training.py`: loads `/DTT/CPS-101-1-4-single/snapshot/epoch-last.pth` and uses `cuda:1`.
  For each branch i it draws unlabeled CutMix batches until branches j and k agree on more than
  90 % of pixels, then updates branch i on the voted label (lr 1e-6, labeled loss times 0). It
  evaluates the 3-branch logit sum every 10 cycles, for up to 500k cycles.
- No releases, no issues, no checkpoints. `DTT.yaml` is a Python 3.6 / CUDA 9 conda environment.

## Steps

1. **Checkpoints and paper.** README, the GitHub issues (none) and the repo tree have no weights
   or links. The paper is on IEEE Xplore only. Unpaywall reports no open-access copy, and the
   arXiv PDF that turned up (2309.12557) is a different paper (TriKD). So DTT's own VOC/Cityscapes
   numbers could not be read. The only external reference I used is CPS's published ResNet-50
   VOC-aug 1/8 result with CutMix, 73.67 mIoU, as quoted in arXiv 2304.11539.
2. **Cost estimate.** In `pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime` (already on the host) I
   timed one DTT stage-2 step with the repo's `SingleNetwork`: two teachers forward on two
   unlabeled batches, then the student forward/backward on the mixed and labeled batches.
   | backbone | batch | crop | AMP | s/step | s/image | peak memory |
   |---|---|---|---|---|---|---|
   | R101 | 2 | 512 | no | 0.423 | 0.211 | 4.8 GB |
   | R101 | 2 | 512 | yes | 0.246 | 0.123 | 3.5 GB |
   | R101 | 4 | 512 | yes | 0.453 | 0.113 | 5.5 GB |
   | R50 | 8 | 321 | yes | 0.333 | 0.042 | 3.7 GB |

   The paper's 1/4 schedule is 40 epochs x 496 iterations x 16 images, about 317k samples per
   stage. At fp32 that is about 18.6 h for stage 2 alone. Stage 1 (CPS, two students) costs about
   1.7x as much, roughly 31 h. Stage 3 runs up to 500k cycles and evaluates every 10. The total is
   about 50 GPU-hours (about 30 with AMP), far over the 4 GPU-hour limit.
3. **Reduced design and pass criterion, written before the run.** I used VOC 1/8 labels (1323
   labelled, 9259 unlabeled; the CPS split), ResNet-50 with torchvision ImageNet weights, crop 321,
   batch 8, lr 0.005 poly 0.9, AMP, seed 12345, and 6000 iterations per stage. That is 48k samples
   per stage, about 13 % of the paper's 1/8 schedule (40 x 578 x 16 = 370k). Stage 3 ran 200
   cycles. The same budget was used for:
   - (a) a supervised-only single branch;
   - (b) CPS+CutMix stage 1, two branches, CPS weight 1.5 (the TorchSemiSeg VOC value). I
     reimplemented it because the DTT repo lacks it;
   - (c) stage 2, branch 3 as in `train_single.py` (CPS weight 1);
   - (d) stage 3 as in `tri_training.py`.

   **Criterion: PASS if the DTT 3-model vote after stage 3 has higher val mIoU than the supervised
   baseline.** I would also report CPS against DTT.
4. **Data, from official sources only.**
   - VOC 2012 trainval from Oxford: `www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/voc2012/`, after
     the redirect from host.robots.ox.ac.uk.
   - SBD from Berkeley: the `www.eecs` URL in the README chain returns 404; the `www2.eecs` URL
     works.
   - The CPS split lists `train_aug_{labeled,unlabeled}_1-8.txt` come from the public TorchSemiSeg
     GitHub repo (`DATA/pascal_voc/subset_train_aug/`). Its `val.txt` is missing (404), so I used
     VOC's `ImageSets/Segmentation/val.txt`.
   - `docker/prepare_voc.py` builds `train_aug` (VOC train plus SBD train/val, minus VOC val) with
     10582 images and `val` with 1449. Every split-list ID is present. Labels are converted to
     index PNGs: VOC palette indices, or SBD `GTcls.Segmentation`. This matters because
     `dataloader.py` reads labels with `cv2.IMREAD_GRAYSCALE`, which would turn palette PNGs into
     luminance. Checked: `2007_000032` has classes {0, 1, 15, 255}.
5. **Driver.** `docker/dtt_reduced.py` imports the repo's `network.SingleNetwork`, `dataloader.VOC`
   and `get_U_loader`, `mask_gen.BoxMaskGenerator`, `custom_collate.SegCollate`, `WarmUpPolyLR`,
   `group_weight`/`init_weight` and `engine.evaluator.Evaluator`.
   - The backbone is swapped by monkeypatching `network.resnet101` with a torchvision ResNet-50
     loader. Every key loads; the script asserts that.
   - Python 3.11 fix: `collections.Iterable = collections.abc.Iterable` for `furnace/utils/img_utils.py:9`.
   - A smoke run on synthetic data passed all four stages.
6. **Thermal.** In the first real attempt the GPU sat at 87 °C with the SW thermal slowdown flag
   set. The guide advises stopping above 80 °C, so I added a guard: pause at 84 °C, resume at 78 °C.
   I restarted with 6000 iterations instead of the planned 8000 to keep the wall time near 4 h.
   Thermal pauses made up 103 of the 274 minutes; GPU work was about 1.8 h of compute.
7. **Run** (detached container, 4.6 h wall, `EXIT 0`). Training summary from the container log:
   | stage | wall | loss at iter 100 -> 6000 |
   |---|---|---|
   | sup | 26 min | loss_sup 1.45 -> 0.17 |
   | cps | 76 min | loss_sup (sum of 2 branches) 3.21 -> 1.49; loss_cps 5.52 -> 0.66 (iter 500) -> 1.0-1.75 |
   | dtt2 | 67 min | loss_sup 1.10 -> 0.26; loss_vote 0.59 -> 0.21 |
   | dtt3 | 104 min | 200 cycles; 600 of 30261 batches used |
8. **Stage-1 collapse: brief diagnosis, no rerun (usage gate).**
   - The CPS supervised loss stayed at 1.3-1.9 for the sum of two branches, about 0.65-0.95 per
     branch. The supervised baseline reached 0.2-0.4. So the labeled loss stopped falling while
     the CPS loss dropped to 0.66 within 500 iterations.
   - On val, CPS branch 1 gets pixel accuracy 79.2 % with mIoU 15.1. That pattern looks like a
     model predicting mostly background, the dominant VOC class.
   - Likely explanation, not confirmed: early confirmation collapse. Both randomly initialised
     heads start out agreeing on "background" on the unlabeled CutMix images, and with weight 1.5
     the CPS term outweighs the single labeled batch.
   - Candidate contributors, none tested:
     - Our setup differs from TorchSemiSeg's in BN (plain BatchNorm over 8 images, not SyncBN over
       16), the lr (0.005 at batch 8, the DTT config value; TorchSemiSeg's own VOC lr and batch
       were not checked), the smaller crop, and the 7x7-stem torchvision backbone.
     - The CPS weight and the CutMix masks follow the repo config, but they were not checked
       against a working CPS run.
     - AMP with one GradScaler shared by both optimisers was not ruled out either.
   - Stage 2: branch 3 also receives the labeled loss, so it recovered to 37.5. The 3-model vote
     sums logits and is dominated by the two collapsed teachers (17.6).
9. **Stage-3 detail.** The r > 0.9 filter rejected most batches. Collapsed teachers agree mostly
   on background, yet r stayed near 0.84-0.95 per batch. Our driver has a safety cap: after
   50 x 3 x 200 = 30000 tried batches, batches are accepted without the filter. The cap was reached
   at about cycle 120 (30021 tried, 360 accepted), so the last 80 cycles (240 updates) ran without
   the agreement filter. At lr 1e-6 these updates barely change the weights. The vote moved from
   17.64 to 21.46, probably through the BN running statistics (forwards in train mode); not
   confirmed.

## Result

```
[eval] supervised             mIoU=56.59 pixAcc=88.88 (1449 val images, 56s)
[eval] cps_branch1            mIoU=15.11 pixAcc=79.19 (1449 val images, 57s)
[eval] cps_branch1+2          mIoU=12.49 pixAcc=78.60 (1449 val images, 73s)
[eval] dtt2_branch3           mIoU=37.54 pixAcc=86.09 (1449 val images, 58s)
[eval] dtt2_vote3             mIoU=17.64 pixAcc=80.44 (1449 val images, 88s)
[eval] dtt3_vote3             mIoU=21.46 pixAcc=81.73 (1449 val images, 92s)
[demo] mIoU (%): supervised=56.59, cps_branch1=15.11, cps_branch1+2=12.49, dtt2_branch3=37.54, dtt2_vote3=17.64, dtt3_vote3=21.46
[demo] RESULT: FAIL
```

| VOC val mIoU (%), 1/8 labels | ours (reduced: R50, crop 321, batch 8, 6000 it/stage) | reference |
|---|---|---|
| supervised only | 56.59 | - |
| CPS+CutMix (stage 1) | 15.11 (branch 1), 12.49 (2-branch vote) | 73.67 (CPS paper, R50, full schedule; quoted in arXiv 2304.11539) |
| DTT stage 2, branch 3 | 37.54 | - |
| DTT 3-model vote (stage 2 / stage 3) | 17.64 / 21.46 | DTT paper: not available (paywalled) |

The pre-set criterion (DTT vote > supervised) failed: 21.46 vs 56.59.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/anshan-ar__DTT.git
cd anshan-ar__DTT
docker build -t osrr/anshan-ar__dtt:demo .
bash docker/fetch_voc.sh <data>      # VOC 2012 + SBD + CPS 1/8 lists -> <data>/pascal_voc
# smoke run (20 iterations per stage, 50 val images)
docker run --rm --gpus all --shm-size=8g -v <data>/pascal_voc:/data/pascal_voc:ro osrr/anshan-ar__dtt:demo
# the reduced experiment of this log (~1.8 GPU-h on an RTX 3080 Laptop, without thermal pauses)
docker run --rm --gpus all --shm-size=8g -v <data>/pascal_voc:/data/pascal_voc:ro -v <out>:/out \
  -e DTT_ITERS=6000 -e DTT_TRI_CYCLES=200 -e DTT_N_EVAL=0 \
  -e DTT_TEMP_MAX=84 -e DTT_TEMP_RESUME=78 osrr/anshan-ar__dtt:demo
```
`<out>` must be writable by uid 1000. Results go to `<out>/results.json` and checkpoints to
`<out>/*.pth`.

## Limitations / notes

- **DTT was not fairly tested.** Stage 1 (CPS+CutMix) is not in the DTT repository. I
  reimplemented it, and it collapsed. Stages 2-3 follow the repo's scripts but start from that
  collapsed model. A fair test needs a working CPS checkpoint, for example from TorchSemiSeg's own
  training (multi-GPU, about 30 GPU-h here at the paper's settings), followed by the DTT stages.
- The reduced schedule (13 % of the samples, ResNet-50 instead of ResNet-101, crop 321 instead of
  512, batch 8, plain BN, AMP) would give lower numbers than the paper even without the collapse.
- Stage 3 was truncated (200 cycles instead of up to 500k), and its last 80 cycles ran without
  the r > 0.9 filter after our safety cap was reached (step 9).
- The paper's numbers could not be read: no open-access copy.
- The default smoke run was only run on synthetic data. The real-data run used the same entry
  point with environment variables.
- A GPU is required for training. The evaluation code is CUDA-only as written, so there is no CPU
  path.
- Earlier triage flagged this repo for NN training. This is its first log.

## Review note (2026-12-20)
Kept as `partial` only because the repository's DTT stage-2/3 logic ran end to end on real VOC data. No part of the paper's claim was reproduced: the reduced run's DTT vote (21.46 mIoU) is far below the supervised baseline (56.59). The collapse starts in our own CPS stage-1 reimplementation (not upstream code), so this run neither confirms nor refutes DTT. A fair test needs the released CPS checkpoint or a working stage 1 plus a much longer schedule (~30-50 GPU-hours here).
