"""Build the CPS/DTT PASCAL VOC layout from the official archives.

Usage: python prepare_voc.py <VOC2012 dir> <SBD benchmark_RELEASE/dataset dir> <splits dir> <out dir>

<out>/train_aug/{image,label}/<id>.{jpg,png}  10582 VOC train + SBD train/val images minus VOC val
<out>/val/{image,label}/<id>.{jpg,png}        1449 VOC 2012 val images
<out>/subset_train_aug/train_aug_{labeled,unlabeled}_1-N.txt  copied from the CPS (TorchSemiSeg) lists
<out>/val.txt
Labels are single-channel class indices (0-20, 255 = ignore): VOC palette PNGs are converted to
indices and SBD .mat files (GTcls.Segmentation) are written as PNG; VOC labels win when both exist.
"""
import os
import shutil
import sys

import numpy as np
from PIL import Image
from scipy.io import loadmat


def link_or_copy(src, dst):
    if os.path.exists(dst):
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


def main(voc, sbd, splits, out):
    os.makedirs(os.path.join(out, 'subset_train_aug'), exist_ok=True)
    for f in os.listdir(splits):
        shutil.copyfile(os.path.join(splits, f), os.path.join(out, 'subset_train_aug', f))
    seg_sets = os.path.join(voc, 'ImageSets', 'Segmentation')
    val = open(os.path.join(seg_sets, 'val.txt')).read().split()
    voc_train = open(os.path.join(seg_sets, 'train.txt')).read().split()
    sbd_ids = open(os.path.join(sbd, 'train.txt')).read().split() + open(os.path.join(sbd, 'val.txt')).read().split()
    val_set = set(val)
    train_aug = sorted((set(voc_train) | set(sbd_ids)) - val_set)
    print('train_aug images:', len(train_aug), 'val images:', len(val))
    with open(os.path.join(out, 'val.txt'), 'w') as f:
        f.write('\n'.join(val) + '\n')
    voc_labels = set(os.path.splitext(n)[0] for n in os.listdir(os.path.join(voc, 'SegmentationClass')))
    for split, ids in (('val', val), ('train_aug', train_aug)):
        os.makedirs(os.path.join(out, split, 'image'), exist_ok=True)
        os.makedirs(os.path.join(out, split, 'label'), exist_ok=True)
        for i in ids:
            link_or_copy(os.path.join(voc, 'JPEGImages', i + '.jpg'), os.path.join(out, split, 'image', i + '.jpg'))
            dst = os.path.join(out, split, 'label', i + '.png')
            if os.path.exists(dst):
                continue
            if i in voc_labels:
                lab = np.array(Image.open(os.path.join(voc, 'SegmentationClass', i + '.png')))  # palette indices
            else:
                lab = loadmat(os.path.join(sbd, 'cls', i + '.mat'))['GTcls'][0]['Segmentation'][0]
            Image.fromarray(lab.astype(np.uint8), mode='L').save(dst)
    listed = set()
    for f in os.listdir(os.path.join(out, 'subset_train_aug')):
        listed |= set(open(os.path.join(out, 'subset_train_aug', f)).read().split())
    missing = listed - set(train_aug)
    print('split-list ids missing from train_aug:', len(missing))
    if missing:
        sys.exit(1)


if __name__ == '__main__':
    main(*sys.argv[1:5])
