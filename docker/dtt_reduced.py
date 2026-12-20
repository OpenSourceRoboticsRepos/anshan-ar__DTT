"""Reduced single-GPU DTT experiment on PASCAL VOC 2012 (aug), built on the repo's VOC code.

Stages (each one follows an upstream script; see CLAUDE.md):
  sup   supervised-only baseline: one branch, labeled loss only
  cps   stage 1, CPS + CutMix (two branches; TorchSemiSeg exp.voc/voc8.res50v3+.CPS+CutMix,
        the checkpoint that voc8.res50v3+.DTT/train_single.py loads)
  dtt2  stage 2, voc8.res50v3+.DTT/train_single.py: branch 3 (fresh head) learns from the
        CutMix-mixed vote of branches 1 and 2 plus the labeled loss
  dtt3  stage 3, voc8.res50v3+.DTT/tri_training.py: the three branches are updated in turn on
        unlabeled batches whose two-teacher agreement r > 0.9 (lr 1e-6, pseudo-label loss only)
After each stage the model is evaluated on VOC val (1449 images) with the repo's Evaluator.

Settings come from environment variables (defaults: the reduced experiment of the log).
"""
import collections
import collections.abc
import json
import os
import shutil
import subprocess  # nosec B404 - fixed nvidia-smi query, no shell
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torchvision

# furnace/utils/img_utils.py uses collections.Iterable (removed in Python 3.10)
collections.Iterable = collections.abc.Iterable

DTT_DIR = os.environ.get('DTT_DIR', '/opt/TorchSemiSeg/voc8.res50v3+.DTT')
os.chdir(DTT_DIR)
sys.path.insert(0, DTT_DIR)

from config import config  # noqa: E402  (needs cwd under a TorchSemiSeg folder)
import network  # noqa: E402
import mask_gen  # noqa: E402
from base_model import resnet50  # noqa: E402
from custom_collate import SegCollate  # noqa: E402
from dataloader import VOC, ValPre, get_U_loader  # noqa: E402
from engine.evaluator import Evaluator  # noqa: E402
from engine.lr_policy import WarmUpPolyLR  # noqa: E402
from seg_opr.metric import hist_info, compute_score  # noqa: E402
from utils.init_func import init_weight, group_weight  # noqa: E402

ENV = os.environ.get
DATA = ENV('DTT_DATA', '/data/pascal_voc')
OUT = ENV('DTT_OUT', '/out')
STAGES = ENV('DTT_STAGES', 'sup,cps,dtt2,dtt3').split(',')
ITERS = int(ENV('DTT_ITERS', '8000'))
TRI_CYCLES = int(ENV('DTT_TRI_CYCLES', '200'))
RATIO = int(ENV('DTT_RATIO', '8'))
N_EVAL = int(ENV('DTT_N_EVAL', '0'))  # 0 = full val set
AMP = ENV('DTT_AMP', '1') == '1'

config.labeled_ratio = RATIO
config.dataset_path = config.img_root_folder = config.gt_root_folder = DATA
config.train_source = os.path.join(DATA, 'subset_train_aug/train_aug_labeled_1-%d.txt' % RATIO)
config.unsup_source = os.path.join(DATA, 'subset_train_aug/train_aug_unlabeled_1-%d.txt' % RATIO)
config.eval_source = os.path.join(DATA, 'val.txt')
config.image_height = config.image_width = int(ENV('DTT_CROP', '321'))
config.batch_size = int(ENV('DTT_BATCH', '8'))
config.lr = float(ENV('DTT_LR', '0.005'))
config.cps_weight_stage1 = float(ENV('DTT_CPS_WEIGHT', '1.5'))  # TorchSemiSeg VOC CPS weight
config.num_workers = int(ENV('DTT_WORKERS', '4'))
config.max_samples = ITERS * config.batch_size  # long enough sampler; we loop on iterations
config.eval_crop_size = 512
torch.manual_seed(config.seed)
np.random.seed(config.seed)
dev = torch.device('cuda')
crit = nn.CrossEntropyLoss(reduction='mean', ignore_index=255)
BN = nn.BatchNorm2d


def r50_imagenet(pretrained_model=None, **kw):
    """ResNet-50 with torchvision ImageNet weights (stand-in for CPS's resnet50_v1c deep-stem file)."""
    kw['deep_stem'] = False
    kw['stem_width'] = 32
    net = resnet50(None, **kw)
    sd = torchvision.models.resnet50(weights='IMAGENET1K_V1').state_dict()
    missing, unexpected = net.load_state_dict({k: v for k, v in sd.items() if not k.startswith('fc.')},
                                              strict=False)
    assert not missing and not unexpected, (missing, unexpected)
    return net


network.resnet101 = r50_imagenet  # SingleNetwork builds its backbone through this name


def new_branch():
    b = network.SingleNetwork(config.num_classes, crit, BN, None)
    init_weight(b.business_layer, nn.init.kaiming_normal_, BN, config.bn_eps, config.bn_momentum,
                mode='fan_in', nonlinearity='relu')
    return b.to(dev)


def sgd(branch, lr):
    params = []
    params = group_weight(params, branch.backbone, BN, lr)
    for m in branch.business_layer:
        params = group_weight(params, m, BN, lr)
    return torch.optim.SGD(params, lr=lr, momentum=config.momentum, weight_decay=config.weight_decay)


def forever(loader):
    while True:
        for batch in loader:
            yield batch


masker = mask_gen.BoxMaskGenerator(
    prop_range=config.cutmix_mask_prop_range, n_boxes=config.cutmix_boxmask_n_boxes,
    random_aspect_ratio=not config.cutmix_boxmask_fixed_aspect_ratio,
    prop_by_area=not config.cutmix_boxmask_by_size, within_bounds=not config.cutmix_boxmask_outside_bounds,
    invert=not config.cutmix_boxmask_no_invert)
mask_collate = SegCollate(batch_aug_fn=mask_gen.AddMaskParamsToBatch(masker))
plain_collate = SegCollate()


def loaders():
    X, _ = get_U_loader(VOC, train_source=config.train_source, unsupervised=False, collate_fn=plain_collate)
    U0, _ = get_U_loader(VOC, train_source=config.unsup_source, unsupervised=True, collate_fn=mask_collate)
    U1, _ = get_U_loader(VOC, train_source=config.unsup_source, unsupervised=True, collate_fn=plain_collate)
    return forever(X), forever(U0), forever(U1)


def cuda(t):
    return t.to(dev, non_blocking=True)


class Ensemble(nn.Module):
    """Test-time vote of several branches (sum of logits, as TriTraining.forward)."""

    def __init__(self, branches):
        super().__init__()
        self.branches = nn.ModuleList(branches)

    def forward(self, x):
        with torch.autocast('cuda', enabled=AMP):
            out = sum(b(x) for b in self.branches)
        return out.float()


class VocEvaluator(Evaluator):
    def func_per_iteration(self, data, device):
        pred = self.sliding_eval(data['data'], config.eval_crop_size, config.eval_stride_rate, device)
        h, lab, cor = hist_info(config.num_classes, pred, data['label'])
        return {'hist': h, 'labeled': lab, 'correct': cor}

    def compute_metric(self, results):
        hist = sum(r['hist'] for r in results)
        iu, miou, _, acc = compute_score(hist, sum(r['correct'] for r in results),
                                         sum(r['labeled'] for r in results))
        return iu, miou, acc


val_ds = VOC({'img_root': DATA, 'gt_root': DATA, 'train_source': config.train_source,
              'eval_source': config.eval_source}, 'val', ValPre(), training=False)
if N_EVAL:
    val_ds._file_names = val_ds._file_names[:N_EVAL]
RESULTS = {}


def evaluate(name, branches):
    model = Ensemble(branches).eval()
    ev = VocEvaluator(val_ds, config.num_classes, config.image_mean, config.image_std, model,
                      [1], False, [0], False, None, False)
    t = time.time()
    _, miou, acc = ev.tri_run(model)
    RESULTS[name] = {'mIoU': round(100 * float(miou), 2), 'pixel_acc': round(100 * float(acc), 2),
                     'n_val': val_ds.get_length()}
    print('[eval] %-22s mIoU=%.2f pixAcc=%.2f (%d val images, %.0fs)' %
          (name, 100 * miou, 100 * acc, val_ds.get_length(), time.time() - t), flush=True)
    with open(os.path.join(OUT, 'results.json'), 'w') as f:
        json.dump(RESULTS, f, indent=1)
    for b in branches:
        b.train()


TEMP_MAX = int(ENV('DTT_TEMP_MAX', '0'))  # pause when the GPU reaches this temperature (0 = off)
TEMP_RESUME = int(ENV('DTT_TEMP_RESUME', '72'))
NVSMI = shutil.which('nvidia-smi')
PAUSED = [0.0]


def gpu_temp():
    out = subprocess.run([NVSMI, '--query-gpu=temperature.gpu', '--format=csv,noheader,nounits', '-i', '0'],
                         capture_output=True, text=True, check=False).stdout  # nosec B603
    return int(out.split()[0]) if out.strip() else 0


def thermal_guard(it):
    """Laptop GPU: keep it below TEMP_MAX by pausing between iterations (records the pause time)."""
    if not (TEMP_MAX and NVSMI) or it % 10:
        return
    if gpu_temp() >= TEMP_MAX:
        t = time.time()
        while gpu_temp() > TEMP_RESUME:
            time.sleep(2)
        PAUSED[0] += time.time() - t


def log(stage, it, lr, **losses):
    thermal_guard(it)
    if it % 100 == 0 or it == 1:
        s = ' '.join('%s=%.4f' % (k, v) for k, v in losses.items())
        print('[%s] iter %d/%d lr=%.2e %s thermal_pause=%.0fs' % (stage, it, ITERS, lr, s, PAUSED[0]), flush=True)


def ckpt(name):
    return os.path.join(OUT, name + '.pth')


def train_sup():
    X, _, _ = loaders()
    b = new_branch().train()
    opt = sgd(b, config.lr)
    pol = WarmUpPolyLR(config.lr, config.lr_power, ITERS, 0)
    scaler = torch.amp.GradScaler(enabled=AMP)
    for it in range(1, ITERS + 1):
        mb = next(X)
        lr = pol.get_lr(it - 1)
        for g in opt.param_groups:
            g['lr'] = lr
        with torch.autocast('cuda', enabled=AMP):
            loss = crit(b(cuda(mb['data']))[1], cuda(mb['label']))
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        log('sup', it, lr, loss_sup=loss.item())
    torch.save(b.state_dict(), ckpt('sup'))
    evaluate('supervised', [b])


def train_cps():
    X, U0, U1 = loaders()
    b1, b2 = new_branch().train(), new_branch().train()
    o1, o2 = sgd(b1, config.lr), sgd(b2, config.lr)
    pol = WarmUpPolyLR(config.lr, config.lr_power, ITERS, 0)
    scaler = torch.amp.GradScaler(enabled=AMP)
    for it in range(1, ITERS + 1):
        mb, u0, u1 = next(X), next(U0), next(U1)
        imgs, gts = cuda(mb['data']), cuda(mb['label'])
        x0, x1, m = cuda(u0['data']), cuda(u1['data']), cuda(u0['mask_params'])
        xm = x0 * (1 - m) + x1 * m
        with torch.autocast('cuda', enabled=AMP):
            with torch.no_grad():
                t1 = b1(x0)[1] * (1 - m) + b1(x1)[1] * m
                t2 = b2(x0)[1] * (1 - m) + b2(x1)[1] * m
            s1, s2 = b1(xm)[1], b2(xm)[1]
            cps = (crit(s1, t2.argmax(1)) + crit(s2, t1.argmax(1))) * config.cps_weight_stage1
            sup = crit(b1(imgs)[1], gts) + crit(b2(imgs)[1], gts)
            loss = sup + cps
        lr = pol.get_lr(it - 1)
        for o in (o1, o2):
            for g in o.param_groups:
                g['lr'] = lr
            o.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(o1)
        scaler.step(o2)
        scaler.update()
        log('cps', it, lr, loss_sup=sup.item(), loss_cps=cps.item())
    torch.save({'branch1': b1.state_dict(), 'branch2': b2.state_dict()}, ckpt('cps'))
    evaluate('cps_branch1', [b1])
    evaluate('cps_branch1+2', [b1, b2])


def load_branches(names_files):
    out = []
    for fname, key in names_files:
        b = new_branch()
        sd = torch.load(ckpt(fname), map_location=dev)
        b.load_state_dict(sd[key] if key else sd)
        out.append(b.train())
    return out


def train_dtt2():
    """train_single.py: branch 3 learns from the summed, CutMix-mixed logits of branches 1 and 2."""
    X, U0, U1 = loaders()
    b1, b2 = load_branches([('cps', 'branch1'), ('cps', 'branch2')])
    b3 = new_branch().train()
    opt = sgd(b3, config.lr)
    pol = WarmUpPolyLR(config.lr, config.lr_power, ITERS, 0)
    scaler = torch.amp.GradScaler(enabled=AMP)
    for it in range(1, ITERS + 1):
        mb, u0, u1 = next(X), next(U0), next(U1)
        imgs, gts = cuda(mb['data']), cuda(mb['label'])
        x0, x1, m = cuda(u0['data']), cuda(u1['data']), cuda(u0['mask_params'])
        with torch.autocast('cuda', enabled=AMP):
            with torch.no_grad():  # teachers stay in train mode, as upstream (model.train())
                t1 = b1(x0)[1] * (1 - m) + b1(x1)[1] * m
                t2 = b2(x0)[1] * (1 - m) + b2(x1)[1] * m
                pl = (t1 + t2).argmax(1)
            cps = crit(b3(x0 * (1 - m) + x1 * m)[1], pl) * config.cps_weight  # cps_weight = 1
            sup = crit(b3(imgs)[1], gts)
            loss = sup + cps
        lr = pol.get_lr(it - 1)
        for g in opt.param_groups:
            g['lr'] = lr
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        log('dtt2', it, lr, loss_sup=sup.item(), loss_vote=cps.item())
    torch.save({'branch1': b1.state_dict(), 'branch2': b2.state_dict(), 'branch3': b3.state_dict()},
               ckpt('dtt2'))
    evaluate('dtt2_branch3', [b3])
    evaluate('dtt2_vote3', [b1, b2, b3])


def train_dtt3():
    """tri_training.py: cyclic updates, pseudo labels voted by the other two, kept only if r > 0.9."""
    _, U0, U1 = loaders()
    bs = load_branches([('dtt2', 'branch1'), ('dtt2', 'branch2'), ('dtt2', 'branch3')])
    lr = 1e-6  # tri_training.py base_lr
    opts = [sgd(b, lr) for b in bs]
    tried = accepted = 0
    for cyc in range(1, TRI_CYCLES + 1):
        for i in range(3):
            j, k = [n for n in range(3) if n != i]
            while True:
                u0, u1 = next(U0), next(U1)
                x0, x1, m = cuda(u0['data']), cuda(u1['data']), cuda(u0['mask_params'])
                with torch.no_grad(), torch.autocast('cuda', enabled=AMP):
                    pj = bs[j](x0)[1] * (1 - m) + bs[j](x1)[1] * m
                    pk = bs[k](x0)[1] * (1 - m) + bs[k](x1)[1] * m
                tried += 1
                r = (pj.argmax(1) == pk.argmax(1)).float().mean().item()
                if r > 0.9 or tried > 50 * TRI_CYCLES * 3:
                    break
            accepted += 1
            with torch.autocast('cuda', enabled=AMP):
                loss = crit(bs[i](x0 * (1 - m) + x1 * m)[1], (pj + pk).argmax(1))
            opts[i].zero_grad()
            loss.float().backward()  # fp32 loss; lr 1e-6 needs no scaler
            opts[i].step()
            thermal_guard(accepted * 10)
        if cyc % 20 == 0 or cyc == 1:
            print('[dtt3] cycle %d/%d loss=%.4f agreement_r=%.3f accepted %d/%d batches' %
                  (cyc, TRI_CYCLES, loss.item(), r, accepted, tried), flush=True)
    RESULTS['dtt3_acceptance'] = {'accepted': accepted, 'tried': tried}
    evaluate('dtt3_vote3', bs)


os.makedirs(OUT, exist_ok=True)
rf = os.path.join(OUT, 'results.json')
if os.path.exists(rf):
    with open(rf) as fh:
        RESULTS.update(json.load(fh))
print('[dtt] stages=%s iters=%d batch=%d crop=%d lr=%g ratio=1/%d amp=%s labeled=%s' %
      (STAGES, ITERS, config.batch_size, config.image_height, config.lr, RATIO, AMP, config.train_source), flush=True)
for st in STAGES:
    t0 = time.time()
    {'sup': train_sup, 'cps': train_cps, 'dtt2': train_dtt2, 'dtt3': train_dtt3}[st]()
    print('[dtt] stage %s done in %.1f min (thermal pauses so far %.1f min)' % (st, (time.time() - t0) / 60, PAUSED[0] / 60),
          flush=True)
print('[dtt] RESULTS ' + json.dumps(RESULTS), flush=True)
