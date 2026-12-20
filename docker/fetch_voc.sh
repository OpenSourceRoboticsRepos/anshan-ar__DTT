#!/usr/bin/env bash
# Download PASCAL VOC 2012 (Oxford), SBD (Berkeley) and the CPS split lists, and build the
# layout docker/dtt_reduced.py expects. Usage: bash docker/fetch_voc.sh <data-dir>
set -euo pipefail
D=$(realpath "$1"); mkdir -p "$D/dl/splits"; cd "$D/dl"
curl -fSL -C - -o VOCtrainval_11-May-2012.tar \
  https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/voc2012/VOCtrainval_11-May-2012.tar
curl -fSL -C - -o benchmark.tgz \
  https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/semantic_contours/benchmark.tgz
for f in train_aug_labeled_1-8 train_aug_unlabeled_1-8; do
  curl -fsSL -o "splits/$f.txt" \
    "https://raw.githubusercontent.com/charlesCXK/TorchSemiSeg/main/DATA/pascal_voc/subset_train_aug/$f.txt"
done
mkdir -p voc sbd
tar -xf VOCtrainval_11-May-2012.tar -C voc
tar -xzf benchmark.tgz -C sbd
HERE=$(dirname "$(realpath "$0")")
docker run --rm --user "$(id -u):$(id -g)" -v "$D:/d" -v "$HERE:/s:ro" --entrypoint python osrr/anshan-ar__dtt:demo \
  /s/prepare_voc.py /d/dl/voc/VOCdevkit/VOC2012 /d/dl/sbd/benchmark_RELEASE/dataset /d/dl/splits /d/pascal_voc
echo "prepared $D/pascal_voc (the archives in $D/dl can be deleted)"
