"""
crosshazard_all_in_one.py
CrossHazard revision for OJCS-2026-09-1004: every experiment in one run.

Run this as ONE Colab cell on a GPU runtime (A100 recommended). It
  1. does a tiny dry run of every block first (PREFLIGHT, about 10 min, only once),
  2. runs every experiment with seeds 42/123/456, most important blocks first,
  3. writes every finished run to Drive at once; if the runtime stops, run the
     cell again and it continues where it stopped (nothing is trained twice),
  4. recomputes every number in the paper from the saved predictions and packs
     the results into global_damage/revision_bundle.zip.

Blocks (in the order they run)
  [INV]  data inventory and the image-level train/test split of every hazard
  [B0]   benchmark: 6 architectures x 7 hazards x 3 seeds, image-disjoint test sets
         (ResNet50 first, the other five architectures later)
  [B4]   remedies under one protocol: naive / DANN / CORAL from the best single source,
         pooling / DANN / CORAL from all six sources (unlabelled target without labels)
  [B1]   volume control with exactly matched per-class counts
  [B2]   few-shot adaptation, 5/10/20 labelled patches per class, all seven targets
  [B6]   HIDR (hazard-adversarial + supervised contrastive) vs the same network without them
  [B5]   DINOv2 frozen and LoRA under the six-source budget (leave-one-hazard-out), and
         DINOv2 trained on ONE source: frozen for every source hazard (7x7 matrix, source
         ranking under DINOv2) plus LoRA and full fine-tuning for hurricane (Table 4)
  [B3]   within-hazard controls: leave-one-event-out, image-grouped and random splits
  [B7]   end-to-end on full xBD scenes: our own U-Net localizer + the B0 damage classifiers,
         plus how much Grad-CAM mass falls on the building footprint. The raw xBD scenes are
         downloaded at the start of the run from the official xview2.org links pasted in the
         first cell (or global_damage/xbd_raw/ on Drive, or the Hugging Face mirror)
  [FIG]  Grad-CAM in-domain vs cross-hazard, t-SNE, silhouette / kNN feature geometry
  [ANA]  all tables and statistics: transfer matrices, HSM, CHTI with confidence
         intervals and out-of-sample checks, directional asymmetry, Kendall's W,
         dependence-aware tests, per-class, image- vs building-level, every block's table
  [PAPER] all 9 figures of the paper and the 7 of the supplement under their manuscript
         file names, the paper's tables in LaTeX (plus the new revision tables), and
         REVIEWER_MAP.md: which number answers which editor / reviewer comment

Training recipe (unchanged from the paper): ImageNet weights, 224x224, Adam lr 1e-4,
wd 1e-4, cosine schedule, batch 32, 20 epochs, inverse-frequency weighted cross-entropy,
final epoch kept. Mixed precision (bf16 on A100) is used for speed.
"""

import warnings, time, os, sys, json, gc, copy, random, subprocess, math, re, shutil, zipfile
import traceback, contextlib, io
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter, defaultdict


def _pip(pkg, mod=None):
    try:
        __import__(mod or pkg)
    except ImportError:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', pkg], check=True)


_pip('timm')
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, models
from sklearn.metrics import f1_score, recall_score, confusion_matrix
from PIL import Image, ImageDraw

CODE_VERSION = 'rev2.4-2026-12-01'

# ═══════════════════════════════════════════════════════════════
# SWITCHES (everything on = the full revision)
# ═══════════════════════════════════════════════════════════════
RUN = {'INV': True, 'B0': True, 'B4': True, 'B1': True, 'B2': True, 'B6': True,
       'B5': True, 'B3': True, 'B7': True, 'FIG': True, 'ANALYSIS': True}
PREFLIGHT = True        # tiny dry run of every block before the real run (once)
USE_AMP = True          # mixed precision; same results within noise, about 2x faster
B6_ABLATION = False     # also run HIDR without the adversarial / without the contrastive term

# ═══════════════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════════════
B0_ARCHS = ['ResNet50', 'EfficientNetB0', 'MobileNetV3', 'ViT_Small', 'ConvNeXt_Tiny', 'CBAM_ResNet50']
MAIN_ARCHS = ['ResNet50', 'EfficientNetB0', 'MobileNetV3', 'ViT_Small', 'ConvNeXt_Tiny']  # A = 5 in Eq. (1)
B0_TRAIN_PER_CLASS = 2000
B0_TEST_PER_CLASS = 500

IMG_SIZE = int(os.environ.get('CH_IMG', 224))
BATCH = 32
EPOCHS = int(os.environ.get('CH_EPOCHS', 20))
LR = 1e-4
SEEDS = [int(s) for s in os.environ.get('CH_SEEDS', '42,123,456').split(',')]
BUDGET_PER_CLASS = 1000      # six-source budget: 1000 // 6 = 166 per class per source (as E1/E2)
TEST_PER_CLASS = 200         # B3 within-hazard test sets
TEST_SEED = 999
SHOTS = [5, 10, 20]
FT_EPOCHS = 30
FT_LR = 1e-5
B3_MODES = ['event', 'image', 'random']
B3_MIN_TRAIN, B3_MIN_TEST = 100, 20

HIDR_EPOCHS, HIDR_WARMUP, HIDR_BATCH = 35, 8, 96        # HIDR full v2 settings
HIDR_LAMBDA_ADV, HIDR_LAMBDA_CON, HIDR_GAMMA, HIDR_TEMP, HIDR_EMB = 0.2, 0.15, 5.0, 0.07, 128

LOC_ITERS, LOC_BATCH, LOC_CROP, LOC_LR = 6000, 8, 512, 3e-4   # U-Net localizer
LOC_MIN_AREA, MATCH_IOU, CROP_PAD = 20, 0.5, 8
E2E_MAX_TEST_PER_HAZARD = 10 ** 6     # use every scene in xbd_e2e.zip
E2E_MAX_TRAIN_PER_HAZARD = 10 ** 6
E2E_TEST_SCENES, E2E_TRAIN_SCENES = 40, 80   # raw xBD scenes per hazard for B7 (test / localizer training)
E2E_ALLOW_MIRROR = True                        # no official links and nothing in Drive/xbd_raw -> HF mirror
XBD_MIRROR = 'iamzihan/xView2'
if 'OFFICIAL_URLS' not in globals():           # set in the first notebook cell
    OFFICIAL_URLS = []
CAM_MAX_PER_HAZARD = 150
TSNE_PER_CLASS = 40
BOOT_REPS = 1000
SPLIT_REPS = 20

NUM_WORKERS = int(os.environ.get('CH_WORKERS', min(10, os.cpu_count() or 2)))
NO_PRETRAIN = bool(os.environ.get('CH_NO_PRETRAIN'))     # offline tests only
FAKE_DINO = bool(os.environ.get('CH_FAKE_DINO'))         # offline tests only
STRICT = False                                           # True inside the preflight
HAZARDS = []
ERRORS = []

if os.environ.get('CH_OVERRIDES'):                       # offline tests only
    globals().update(json.loads(os.environ['CH_OVERRIDES']))
if os.environ.get('CH_PREFLIGHT') is not None:
    PREFLIGHT = os.environ['CH_PREFLIGHT'] == '1'

# ═══════════════════════════════════════════════════════════════
# SETUP
# ═══════════════════════════════════════════════════════════════
COLAB = 'google.colab' in sys.modules
if COLAB:
    from google.colab import drive
    drive.mount('/content/drive', force_remount=False)
    DRIVE_DIR = Path('/content/drive/MyDrive/global_damage')
    LOCAL = Path('/content')
    DATA_ROOT = LOCAL / 'xbd_data' / 'data' / 'processed'
    if not DATA_ROOT.exists():
        print('Unzipping processed_data.zip to local disk (a few minutes)...')
        os.makedirs(LOCAL / 'xbd_data', exist_ok=True)
        subprocess.run(['unzip', '-q', '-o', str(DRIVE_DIR / 'processed_data.zip'), '-d',
                        str(LOCAL / 'xbd_data')], check=True)
else:
    DRIVE_DIR = Path(os.environ.get('CH_DRIVE_DIR', str(Path.home() / 'global_damage')))
    LOCAL = Path(os.environ.get('CH_LOCAL', '/tmp/crosshazard_local'))
    DATA_ROOT = Path(os.environ.get('CH_DATA_ROOT', str(DRIVE_DIR / 'data' / 'processed')))

CKPT_DIR = DRIVE_DIR / 'ckpt_revision'
RESULTS_DIR = DRIVE_DIR / 'results_revision'
E2E_ZIP = DRIVE_DIR / 'xbd_e2e.zip'
E2E_DIR = LOCAL / 'xbd_e2e'


def ensure_dirs():
    for d in [CKPT_DIR, CKPT_DIR / 'weights', RESULTS_DIR, LOCAL]:
        Path(d).mkdir(parents=True, exist_ok=True)


DAMAGE_CLASSES = ['no-damage', 'minor-damage', 'major-damage', 'destroyed']
CLASS_TO_IDX = {c: i for i, c in enumerate(DAMAGE_CLASSES)}

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
CUDA = DEVICE.type == 'cuda'
if CUDA:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
AMP_DTYPE = torch.bfloat16 if (CUDA and torch.cuda.get_device_capability()[0] >= 8) else torch.float16
print(f'Device: {DEVICE}' + (f' ({torch.cuda.get_device_name(0)}, AMP {AMP_DTYPE})' if CUDA else ''))


def autocast():
    return torch.autocast('cuda', dtype=AMP_DTYPE) if (CUDA and USE_AMP) else contextlib.nullcontext()


class Stepper:
    """zero_grad + backward + step, with a gradient scaler when fp16 is used."""
    def __init__(self, opt):
        self.opt = opt
        self.scaler = None
        if CUDA and USE_AMP and AMP_DTYPE == torch.float16:
            try:
                self.scaler = torch.amp.GradScaler('cuda')
            except Exception:
                self.scaler = torch.cuda.amp.GradScaler()

    def __call__(self, loss):
        self.opt.zero_grad(set_to_none=True)
        if self.scaler is not None:
            self.scaler.scale(loss).backward()
            self.scaler.step(self.opt)
            self.scaler.update()
        else:
            loss.backward()
            self.opt.step()


def dev(x):
    x = x.to(DEVICE, non_blocking=True)
    return x.contiguous(memory_format=torch.channels_last) if (CUDA and x.dim() == 4) else x


def to_device(m):
    m = m.to(DEVICE)
    return m.to(memory_format=torch.channels_last) if CUDA else m


TRAIN_TF = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
TEST_TF = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def loader(ds, bs, shuffle, drop_last=False, keep=False):
    kw = dict(batch_size=bs, shuffle=shuffle, drop_last=drop_last,
              num_workers=NUM_WORKERS, pin_memory=CUDA)
    if NUM_WORKERS > 0:
        kw.update(persistent_workers=keep, prefetch_factor=4)
    return DataLoader(ds, **kw)


# ═══════════════════════════════════════════════════════════════
# DATA
# ═══════════════════════════════════════════════════════════════
def _open(p):
    try:
        return Image.open(p).convert('RGB')
    except Exception:
        return Image.new('RGB', (IMG_SIZE, IMG_SIZE))


class DS(Dataset):
    def __init__(self, files, tf):
        self.files, self.tf = files, tf
    def __len__(self):
        return len(self.files)
    def __getitem__(self, i):
        p, l = self.files[i]
        return self.tf(_open(p)), l


class DSDomain(Dataset):
    def __init__(self, files, tf, domain):
        self.files, self.tf, self.domain = files, tf, domain
    def __len__(self):
        return len(self.files)
    def __getitem__(self, i):
        p, l = self.files[i]
        return self.tf(_open(p)), l, self.domain


class DS3(Dataset):
    """(path, damage label, hazard index) triples for HIDR."""
    def __init__(self, files, tf):
        self.files, self.tf = files, tf
    def __len__(self):
        return len(self.files)
    def __getitem__(self, i):
        p, d, h = self.files[i]
        return self.tf(_open(p)), d, h


def get_hazards():
    return sorted([d.name for d in DATA_ROOT.iterdir() if d.is_dir() and (d / 'no-damage').exists()])


_POOL = {}
def pool(hazard, cls):
    """All patches of one hazard and class, in a fixed (sorted) order."""
    key = (hazard, cls)
    if key not in _POOL:
        cd = DATA_ROOT / hazard / cls
        files = (sorted(cd.glob('*.png')) + sorted(cd.glob('*.jpg'))) if cd.exists() else []
        _POOL[key] = [str(f) for f in files]
    return _POOL[key]


def event_of(path):
    # patch name = <event>_<image number>_<counter>.jpg, e.g. hurricane-harvey_00000123_0004.jpg
    return Path(path).stem.split('_')[0]


def image_of(path):
    return '_'.join(Path(path).stem.split('_')[:2])


def events_of(hazard):
    return sorted({event_of(p) for c in DAMAGE_CLASSES for p in pool(hazard, c)})


def take(paths, n, rng):
    paths = list(paths)
    if len(paths) <= n:
        return paths
    idx = rng.choice(len(paths), n, replace=False)
    return [paths[i] for i in sorted(idx)]


_B0 = {}
def b0_split(hazard):
    """Fixed for every seed, architecture and experiment: 20% of the hazard's IMAGES
    form the test pool, the rest the training pool. Test = up to B0_TEST_PER_CLASS per class.
    Returns (train_pool per class, test list, test image ids, all image ids)."""
    if hazard in _B0:
        return _B0[hazard]
    imgs = sorted({image_of(p) for c in DAMAGE_CLASSES for p in pool(hazard, c)})
    perm = np.random.RandomState(TEST_SEED).permutation(len(imgs))
    test_imgs = {imgs[i] for i in perm[:max(1, len(imgs) // 5)]}
    train_pool_, test = {}, []
    for c, ci in CLASS_TO_IDX.items():
        pl = pool(hazard, c)
        te = take([p for p in pl if image_of(p) in test_imgs], B0_TEST_PER_CLASS,
                  np.random.RandomState(TEST_SEED))
        train_pool_[c] = [p for p in pl if image_of(p) not in test_imgs]
        test += [(p, ci) for p in te]
    assert not ({image_of(p) for p, _ in test} &
                {image_of(p) for c in DAMAGE_CLASSES for p in train_pool_[c]})
    _B0[hazard] = (train_pool_, test, test_imgs, set(imgs))
    return _B0[hazard]


def train_pool(hazard, cls):
    """Patches of one class from the hazard's TRAINING images only."""
    return b0_split(hazard)[0][cls]


def test_set(hazard):
    """The fixed image-disjoint test set of a hazard (shared by every experiment except B3)."""
    return b0_split(hazard)[1]


def load_files(hazard, max_per_class, seed):
    """As load_files() of the E1/E2 script, restricted to the training images."""
    rng = np.random.RandomState(seed)
    out = []
    for cls, idx in CLASS_TO_IDX.items():
        pl = train_pool(hazard, cls)
        if len(pl) > max_per_class:
            sel = rng.choice(len(pl), max_per_class, replace=False)
            pl = [pl[i] for i in sel]
        out.extend([(p, idx) for p in pl])
    return out


def class_weights(labels):
    counts = Counter(labels)
    n = len(labels)
    cw = [n / (4 * max(counts.get(i, 1), 1)) for i in range(4)]
    return torch.tensor(cw, dtype=torch.float32, device=DEVICE)


def per_class_counts(files):
    c = Counter(f[1] for f in files)
    return {DAMAGE_CLASSES[i]: c.get(i, 0) for i in range(4)}


def q_per_source():
    return BUDGET_PER_CLASS // (len(HAZARDS) - 1)


# ═══════════════════════════════════════════════════════════════
# MODELS, TRAINING, EVALUATION
# ═══════════════════════════════════════════════════════════════
def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if CUDA:
        torch.cuda.manual_seed_all(seed)


class CBAM(nn.Module):
    """Convolutional Block Attention Module (Woo et al., ECCV 2018), as in q1_upgrade.py."""
    def __init__(self, c, ratio=16, k=7):
        super().__init__()
        self.avg, self.max = nn.AdaptiveAvgPool2d(1), nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(nn.Conv2d(c, c // ratio, 1, bias=False), nn.ReLU(),
                                 nn.Conv2d(c // ratio, c, 1, bias=False))
        self.conv = nn.Conv2d(2, 1, k, padding=k // 2, bias=False)
    def forward(self, x):
        x = x * torch.sigmoid(self.mlp(self.avg(x)) + self.mlp(self.max(x)))
        s = torch.cat([x.mean(1, keepdim=True), x.max(1, keepdim=True)[0]], 1)
        return x * torch.sigmoid(self.conv(s))


class CBAMResNet50(nn.Module):
    """ResNet50 + CBAM after the last conv block (HazardAwareResNet in q1_upgrade.py)."""
    def __init__(self, pretrained=True):
        super().__init__()
        base = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None)
        self.features = nn.Sequential(*list(base.children())[:-2])
        self.cbam = CBAM(2048)
        self.fc = nn.Linear(2048, 4)
    def forward(self, x):
        return self.fc(torch.flatten(F.adaptive_avg_pool2d(self.cbam(self.features(x)), 1), 1))


def new_model(arch='ResNet50'):
    """Same backbones as train_evaluate.py, ImageNet-pretrained, 4-way head."""
    pre = not NO_PRETRAIN
    if arch == 'ResNet50':
        m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1 if pre else None)
        m.fc = nn.Linear(m.fc.in_features, 4)
    elif arch == 'EfficientNetB0':
        m = timm.create_model('efficientnet_b0', pretrained=pre, num_classes=4)
    elif arch == 'MobileNetV3':
        m = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pre else None)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 4)
    elif arch == 'ViT_Small':
        m = timm.create_model('vit_small_patch16_224', pretrained=pre, num_classes=4, img_size=IMG_SIZE)
    elif arch == 'ConvNeXt_Tiny':
        m = timm.create_model('convnext_tiny', pretrained=pre, num_classes=4)
    elif arch == 'CBAM_ResNet50':
        m = CBAMResNet50(pretrained=pre)
    else:
        raise ValueError(arch)
    return to_device(m)


def train_plain(files, seed, epochs=None, arch='ResNet50'):
    """Same recipe as train_plain() in the E1/E2 script (final epoch is kept)."""
    set_seed(seed)
    m = new_model(arch)
    ld = loader(DS(files, TRAIN_TF), BATCH, True, drop_last=len(files) > BATCH, keep=True)
    opt = optim.Adam(m.parameters(), lr=LR, weight_decay=1e-4)
    step = Stepper(opt)
    crit = nn.CrossEntropyLoss(weight=class_weights([l for _, l in files]))
    ep_total = epochs or EPOCHS
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ep_total)
    for _ in range(ep_total):
        m.train()
        for x, y in ld:
            x, y = dev(x), y.to(DEVICE, non_blocking=True)
            with autocast():
                out = m(x)
            step(crit(out.float(), y))
        sched.step()
    return m


def freeze_bn(m):
    for mod in m.modules():
        if isinstance(mod, nn.BatchNorm2d):
            mod.eval()
            for p in mod.parameters():
                p.requires_grad = False


def finetune(base, shots, seed, mode='full'):
    """Few-shot fine-tuning. full: all layers, lr 1e-5, BatchNorm frozen (tiny batches).
    head: only the final linear layer, lr 1e-3."""
    set_seed(seed)
    m = copy.deepcopy(base)
    if mode == 'head':
        for p in m.parameters():
            p.requires_grad = False
        for p in m.fc.parameters():
            p.requires_grad = True
        lr = 1e-3
    else:
        lr = FT_LR
    opt = optim.Adam([p for p in m.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)
    step = Stepper(opt)
    crit = nn.CrossEntropyLoss()           # shots are class-balanced
    ld = loader(DS(shots, TRAIN_TF), min(16, len(shots)), True, keep=True)
    for _ in range(FT_EPOCHS):
        m.train(); freeze_bn(m)
        for x, y in ld:
            x, y = dev(x), y.to(DEVICE)
            with autocast():
                out = m(x)
            step(crit(out.float(), y))
    return m


@torch.no_grad()
def predict(m, files, bs=128):
    m.eval()
    ld = loader(DS(files, TEST_TF), bs, False)
    preds, labels = [], []
    for x, y in ld:
        with autocast():
            out = m(dev(x))
        preds.append(out.float().argmax(1).cpu().numpy())
        labels.append(y.numpy())
    return np.concatenate(labels), np.concatenate(preds)


def metrics(labels, preds):
    rec = recall_score(labels, preds, labels=[0, 1, 2, 3], average=None, zero_division=0)
    return {'f1_weighted': round(f1_score(labels, preds, average='weighted', zero_division=0), 4),
            'f1_macro': round(f1_score(labels, preds, average='macro', zero_division=0), 4),
            **{f'recall_{c}': round(float(r), 4) for c, r in zip(DAMAGE_CLASSES, rec)},
            'n_test': int(len(labels))}


def evaluate(m, files, return_preds=False):
    labels, preds = predict(m, files)
    out = metrics(labels, preds)
    if return_preds:
        cm = confusion_matrix(labels, preds, labels=[0, 1, 2, 3])
        out.update({f'cm_{i}{j}': int(cm[i, j]) for i in range(4) for j in range(4)})
        return out, preds.astype(np.int8)
    return out


def free(*objs):
    for o in objs:
        del o
    gc.collect()
    if CUDA:
        torch.cuda.empty_cache()


def save_weights(m, path):
    try:
        sd = {k: (v.half() if v.is_floating_point() else v) for k, v in m.state_dict().items()}
        tmp = Path(str(path) + '.tmp')
        torch.save(sd, tmp)
        os.replace(tmp, path)
    except Exception as e:
        print(f'  [warn] could not save weights {path}: {e}')


def load_weights(m, path):
    sd = torch.load(path, map_location=DEVICE)
    m.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()})
    return m


_BEST = {}
def best_source(target):
    """Strongest single source for a target, taken from the NEW B0 ResNet50 runs (mean weighted
    F1 over the seeds). Saved once to ckpt_revision/best_source.json, so every block and every
    resumed session uses the same choice. No value from the earlier experiments is used.
    (An oracle choice on the test sets: it favours the single-source baselines.)"""
    p = CKPT_DIR / 'best_source.json'
    if not _BEST and p.exists():
        _BEST.update(json.load(open(p)))
    if target in _BEST:
        return _BEST[target]
    def resnet_rows():
        d = pd.DataFrame(load_rows('b0_benchmark'))
        return d[d.arch == 'ResNet50'] if len(d) else d
    d = resnet_rows()
    have = set(zip(d.train_hazard, d.seed)) if len(d) else set()
    if not {(h, sd) for h in HAZARDS for sd in SEEDS} <= have:
        print('  [best source] B0 ResNet50 not complete yet, running it first')
        b0_benchmark(['ResNet50'])
        d = resnet_rows()
    M = d[d.seed.isin(SEEDS)].groupby(['train_hazard', 'test_hazard']).f1_weighted.mean()
    for t in HAZARDS:
        _BEST[t] = max((h for h in HAZARDS if h != t), key=lambda h: M[(h, t)])
    json.dump(_BEST, open(p, 'w'), indent=1)
    shutil.copy(p, RESULTS_DIR / 'best_source.json')
    print('  best single source per target (new B0 ResNet50):', _BEST)
    return _BEST[target]


def b0_train_set(hazard, seed):
    tp = b0_split(hazard)[0]
    out = []
    for c, ci in CLASS_TO_IDX.items():
        rng = np.random.RandomState(seed * 100 + HAZARDS.index(hazard) * 10 + ci)
        out += [(p, ci) for p in take(tp[c], B0_TRAIN_PER_CLASS, rng)]
    return out


def resnet_b0(hazard, seed):
    """The B0 ResNet50 trained on one hazard (loaded from Drive, retrained if missing)."""
    p = CKPT_DIR / 'weights' / f'ResNet50_{hazard}_seed{seed}.pt'
    if p.exists():
        m = load_weights(new_model('ResNet50'), p)
    else:
        print(f'  ResNet50 weights for {hazard} seed {seed} not found, training them again')
        m = train_plain(b0_train_set(hazard, seed), seed)
        save_weights(m, p)
    m.eval()
    return m


# ═══════════════════════════════════════════════════════════════
# CHECKPOINTS (one JSON per block on Drive, mirrored as CSV in results)
# ═══════════════════════════════════════════════════════════════
def load_rows(tag):
    p = CKPT_DIR / f'{tag}.json'
    return json.load(open(p)) if p.exists() else []


def save_rows(tag, rows):
    tmp = CKPT_DIR / f'{tag}.json.tmp'
    with open(tmp, 'w') as f:
        json.dump(rows, f, indent=1)
    os.replace(tmp, CKPT_DIR / f'{tag}.json')
    pd.DataFrame(rows).to_csv(RESULTS_DIR / f'{tag}.csv', index=False)


def banner(t):
    print('\n' + '=' * 72 + f'\n{t}\n' + '=' * 72, flush=True)


# ═══════════════════════════════════════════════════════════════
# [INV] DATA INVENTORY AND SPLIT
# ═══════════════════════════════════════════════════════════════
def inventory():
    banner('[INV] patches per hazard / event / class, and the image-level split')
    rows, split_rows = [], []
    for h in HAZARDS:
        per_event, images = defaultdict(Counter), defaultdict(set)
        for c in DAMAGE_CLASSES:
            for p in pool(h, c):
                e = event_of(p)
                per_event[e][c] += 1
                images[e].add(image_of(p))
        _, test, test_imgs, all_imgs = b0_split(h)
        for e in sorted(per_event):
            r = {'hazard': h, 'event': e, 'n_images': len(images[e]),
                 'n_test_images': len(images[e] & test_imgs),
                 **{c: per_event[e][c] for c in DAMAGE_CLASSES}}
            r['total'] = sum(per_event[e][c] for c in DAMAGE_CLASSES)
            rows.append(r)
        for im in sorted(all_imgs):
            split_rows.append({'hazard': h, 'image_id': im, 'split': 'test' if im in test_imgs else 'train'})
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / 'inventory.csv', index=False)
    pd.DataFrame(split_rows).to_csv(RESULTS_DIR / 'b0_split_images.csv', index=False)
    print(df.to_string(index=False))
    print('\ntest patches per hazard:', {h: len(test_set(h)) for h in HAZARDS})
    return df


# ═══════════════════════════════════════════════════════════════
# [B0] BENCHMARK
# ═══════════════════════════════════════════════════════════════
def write_manifest():
    man = []
    for h in HAZARDS:
        for p, l in test_set(h):
            man.append({'test_hazard': h, 'path': Path(p).name, 'label': l,
                        'image_id': image_of(p), 'event': event_of(p)})
    pd.DataFrame(man).to_csv(RESULTS_DIR / 'b0_test_manifest.csv', index=False)


def b0_benchmark(archs):
    banner(f'[B0] benchmark on image-disjoint test sets: {archs}')
    tag = 'b0_benchmark'
    rows = load_rows(tag)
    done = {(r['arch'], r['seed'], r['train_hazard']) for r in rows}
    pred_dir = RESULTS_DIR / 'b0_predictions'
    pred_dir.mkdir(exist_ok=True)
    write_manifest()
    for arch in archs:
        for seed in SEEDS:
            for h in HAZARDS:
                if (arch, seed, h) in done:
                    continue
                train = b0_train_set(h, seed)
                t0 = time.time()
                m = train_plain(train, seed, arch=arch)
                preds_all, new = {}, []
                for t in HAZARDS:
                    res, pr = evaluate(m, test_set(t), return_preds=True)
                    preds_all[t] = pr
                    new.append({'arch': arch, 'seed': seed, 'train_hazard': h, 'test_hazard': t,
                                'scenario': 'IN-DOMAIN' if t == h else 'CROSS-DOMAIN',
                                'n_train': len(train), **res})
                np.savez_compressed(pred_dir / f'{arch}_{h}_seed{seed}.npz', **preds_all)
                if arch == 'ResNet50':
                    save_weights(m, CKPT_DIR / 'weights' / f'ResNet50_{h}_seed{seed}.pt')
                mins = round((time.time() - t0) / 60, 2)
                for r in new:
                    r['minutes'] = mins
                rows += new
                save_rows(tag, rows)
                ind = [r['f1_weighted'] for r in new if r['scenario'] == 'IN-DOMAIN'][0]
                crs = np.mean([r['f1_weighted'] for r in new if r['scenario'] != 'IN-DOMAIN'])
                print(f'  {arch:14s} seed={seed} train={h:11s} in={ind:.4f} cross={crs:.4f} '
                      f'(n={len(train)}, {mins} min)', flush=True)
                free(m)
    df = pd.DataFrame(rows)
    if len(df):
        print('\n[B0] mean weighted F1, by architecture\n',
              df.pivot_table(index='arch', columns='scenario', values='f1_weighted',
                             aggfunc='mean').round(4).to_string())


# ═══════════════════════════════════════════════════════════════
# [B1] VOLUME CONTROL WITH EXACTLY MATCHED COUNTS
# ═══════════════════════════════════════════════════════════════
def b1_matched_volume():
    banner('[B1] volume control, matched per-class counts')
    tag = 'b1_matched_volume'
    rows = load_rows(tag)
    done = {(r['arm'], r['held_out'], r['seed']) for r in rows}
    q = q_per_source()
    for seed in SEEDS:
        for target in HAZARDS:
            if all((a, target, seed) in done for a in ('spread', 'single')):
                continue
            sources = [h for h in HAZARDS if h != target]
            best = best_source(target)
            test = test_set(target)
            rng = np.random.RandomState(seed)
            spread, single, counts = [], [], []
            for c, ci in CLASS_TO_IDX.items():
                sp = []
                for s in sources:
                    sp += [(p, s) for p in take(train_pool(s, c), q,
                                                np.random.RandomState(seed * 10 + HAZARDS.index(s)))]
                si = take(train_pool(best, c), BUDGET_PER_CLASS, rng)
                n_c = min(len(sp), len(si))
                sp_idx = sorted(rng.choice(len(sp), n_c, replace=False)) if len(sp) > n_c else range(len(sp))
                sp = [sp[i] for i in sp_idx]
                si = take(si, n_c, rng)
                spread += [(p, ci) for p, _ in sp]
                single += [(p, ci) for p in si]
                mix = Counter(s for _, s in sp)
                counts.append({'held_out': target, 'seed': seed, 'class': c, 'per_class_n': n_c,
                               'single_source': best, **{f'spread_from_{s}': mix.get(s, 0) for s in sources}})
            pd.DataFrame(counts).to_csv(RESULTS_DIR / f'b1_counts_{target}_{seed}.csv', index=False)
            for arm, files in [('spread', spread), ('single', single)]:
                if (arm, target, seed) in done:
                    continue
                t0 = time.time()
                m = train_plain(files, seed)
                res = evaluate(m, test)
                rows.append({'arm': arm, 'held_out': target, 'seed': seed,
                             'source': 'all six' if arm == 'spread' else best,
                             'n_train': len(files), **per_class_counts(files), **res,
                             'minutes': round((time.time() - t0) / 60, 2)})
                save_rows(tag, rows)
                print(f'  {arm:6s} {target:11s} seed={seed} n={len(files):5d} '
                      f'F1w={res["f1_weighted"]:.4f} ({rows[-1]["minutes"]} min)', flush=True)
                free(m)


# ═══════════════════════════════════════════════════════════════
# [B2] FEW-SHOT FOR ALL TARGETS (base = six-source pooling, as B4 pooling_six)
# ═══════════════════════════════════════════════════════════════
def b2_needed(target, seed):
    return [(target, seed, 0, 'none')] + [(target, seed, k, md) for k in SHOTS for md in ('full', 'head')]


def fewshot_from_base(base, target, seed, r0, base_minutes):
    """Writes the 0-shot row (r0 = base model on the target test set) and every k-shot row."""
    tag = 'b2_fewshot'
    rows = load_rows(tag)
    done = {(r['held_out'], r['seed'], r['shots'], r['mode']) for r in rows}
    test = test_set(target)
    test_paths = {p for p, _ in test}
    if (target, seed, 0, 'none') not in done:
        rows.append({'held_out': target, 'seed': seed, 'shots': 0, 'mode': 'none',
                     'n_shots_total': 0, **r0, 'minutes': base_minutes})
        save_rows(tag, rows)
    # nested shots: the 5-shot set is inside the 10-shot set, which is inside the 20-shot set;
    # shots come from the target's TRAINING images, never from its test images
    rng = np.random.RandomState(seed + 7)
    order = {}
    for c in DAMAGE_CLASSES:
        cand = [p for p in train_pool(target, c) if p not in test_paths]
        order[c] = [cand[i] for i in rng.permutation(len(cand))[:max(SHOTS)]]
    for k in SHOTS:
        shots = [(p, CLASS_TO_IDX[c]) for c in DAMAGE_CLASSES for p in order[c][:k]]
        assert not ({p for p, _ in shots} & test_paths)
        if len(shots) < 4:
            print(f'    {k}-shot: not enough target training patches, skipped')
            continue
        for mode in ('full', 'head'):
            if (target, seed, k, mode) in done:
                continue
            t1 = time.time()
            m = finetune(base, shots, seed, mode)
            rk = evaluate(m, test)
            rows.append({'held_out': target, 'seed': seed, 'shots': k, 'mode': mode,
                         'n_shots_total': len(shots),
                         **{f'shots_{c}': n for c, n in per_class_counts(shots).items()}, **rk,
                         'minutes': round((time.time() - t1) / 60, 2)})
            save_rows(tag, rows)
            print(f'    few-shot {target:11s} seed={seed} {k:2d}/class {mode:4s} '
                  f'F1w={rk["f1_weighted"]:.4f}', flush=True)
            free(m)


def six_source_files(target, seed):
    return [f for s in HAZARDS if s != target for f in load_files(s, q_per_source(), seed)]


def b2_fewshot():
    banner('[B2] few-shot adaptation, all targets')
    for seed in SEEDS:
        for target in HAZARDS:
            done = {(r['held_out'], r['seed'], r['shots'], r['mode']) for r in load_rows('b2_fewshot')}
            if all(n in done for n in b2_needed(target, seed)):
                continue
            t0 = time.time()
            base = train_plain(six_source_files(target, seed), seed)
            r0 = evaluate(base, test_set(target))
            print(f'  {target:11s} seed={seed} 0-shot F1w={r0["f1_weighted"]:.4f}', flush=True)
            fewshot_from_base(base, target, seed, r0, round((time.time() - t0) / 60, 2))
            free(base)


# ═══════════════════════════════════════════════════════════════
# [B4] REMEDIES UNDER ONE PROTOCOL (DANN / CORAL / pooling)
# ═══════════════════════════════════════════════════════════════
class GRL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)
    @staticmethod
    def backward(ctx, g):
        return -ctx.alpha * g, None


def resnet_trunk():
    w = None if NO_PRETRAIN else models.ResNet50_Weights.IMAGENET1K_V1
    return nn.Sequential(*list(models.resnet50(weights=w).children())[:-1])


class DANNNet(nn.Module):
    """As DANN in the E1/E2 script: sources = domain 0, target = domain 1."""
    def __init__(self):
        super().__init__()
        self.features = resnet_trunk()
        self.class_head = nn.Linear(2048, 4)
        self.domain_head = nn.Sequential(nn.Linear(2048, 256), nn.ReLU(), nn.Linear(256, 2))
    def forward(self, x, alpha=1.0):
        f = self.features(x).flatten(1)
        return self.class_head(f), self.domain_head(GRL.apply(f, alpha))


class CORALNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = resnet_trunk()
        self.class_head = nn.Linear(2048, 4)
    def forward(self, x):
        f = self.features(x).flatten(1)
        return self.class_head(f), f


class HeadOnly(nn.Module):
    """Wraps a two-output net so evaluate() sees class logits only."""
    def __init__(self, net):
        super().__init__()
        self.net = net
    def forward(self, x):
        return self.net(x)[0]


def coral_loss(fs, ft):
    d = fs.size(1)
    if fs.size(0) < 2 or ft.size(0) < 2:
        return torch.zeros((), device=fs.device)
    fs_c, ft_c = fs - fs.mean(0, keepdim=True), ft - ft.mean(0, keepdim=True)
    cs = fs_c.t() @ fs_c / (fs.size(0) - 1)
    ct = ft_c.t() @ ft_c / (ft.size(0) - 1)
    return ((cs - ct) ** 2).sum() / (4 * d * d)


def _loaders(src, tgt, domain=False):
    if domain:
        return (loader(DSDomain(src, TRAIN_TF, 0), BATCH, True, drop_last=len(src) > BATCH, keep=True),
                loader(DSDomain(tgt, TRAIN_TF, 1), BATCH, True, drop_last=len(tgt) > BATCH, keep=True))
    return (loader(DS(src, TRAIN_TF), BATCH, True, drop_last=len(src) > BATCH, keep=True),
            loader(DS(tgt, TRAIN_TF), BATCH, True, drop_last=len(tgt) > BATCH, keep=True))


def train_dann(src, tgt, seed):
    set_seed(seed)
    m = to_device(DANNNet())
    sl, tl = _loaders(src, tgt, domain=True)
    opt = optim.Adam(m.parameters(), lr=LR, weight_decay=1e-4)
    step = Stepper(opt)
    cls_c, dom_c = nn.CrossEntropyLoss(weight=class_weights([l for _, l in src])), nn.CrossEntropyLoss()
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    for ep in range(EPOCHS):
        m.train()
        alpha = 2.0 / (1.0 + np.exp(-10 * ep / EPOCHS)) - 1
        it = iter(tl)
        for xs, ys, ds in sl:
            try:
                xt, _, dt = next(it)
            except StopIteration:
                it = iter(tl); xt, _, dt = next(it)
            xs, ys, ds, xt, dt = dev(xs), ys.to(DEVICE), ds.to(DEVICE), dev(xt), dt.to(DEVICE)
            with autocast():
                co, dso = m(xs, alpha)
                _, dto = m(xt, alpha)
            loss = cls_c(co.float(), ys) + 0.5 * (dom_c(dso.float(), ds) + dom_c(dto.float(), dt))
            step(loss)
        sched.step()
    return HeadOnly(m)


def train_coral(src, tgt, seed, lam_max=1.0):
    set_seed(seed)
    m = to_device(CORALNet())
    sl, tl = _loaders(src, tgt)
    opt = optim.Adam(m.parameters(), lr=LR, weight_decay=1e-4)
    step = Stepper(opt)
    crit = nn.CrossEntropyLoss(weight=class_weights([l for _, l in src]))
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    for ep in range(EPOCHS):
        m.train()
        lam = lam_max * ep / max(EPOCHS - 1, 1)
        it = iter(tl)
        for xs, ys in sl:
            try:
                xt, _ = next(it)
            except StopIteration:
                it = iter(tl); xt, _ = next(it)
            xs, ys, xt = dev(xs), ys.to(DEVICE), dev(xt)
            with autocast():
                co, fs = m(xs)
                _, ft = m(xt)
            step(crit(co.float(), ys) + lam * coral_loss(fs.float(), ft.float()))
        sched.step()
    return HeadOnly(m)


def unlabelled_target(target, n, seed):
    """Random target TRAINING patches drawn without looking at their labels.
    The label stays in the tuple only because the loaders expect one; it is never used."""
    allp = [(p, CLASS_TO_IDX[c]) for c in DAMAGE_CLASSES for p in train_pool(target, c)]
    rng = np.random.RandomState(seed + 31)
    idx = rng.permutation(len(allp))[:n]
    return [allp[i] for i in sorted(idx)]


B4_METHODS = ['pooling_six', 'naive_single', 'dann_single', 'coral_single', 'dann_six', 'coral_six']


def b4_remedies():
    banner('[B4] remedies under one protocol (few-shot runs on each pooling model too)')
    tag = 'b4_remedies'
    rows = load_rows(tag)
    done = {(r['method'], r['held_out'], r['seed']) for r in rows}
    q = q_per_source()
    for seed in SEEDS:
        for target in HAZARDS:
            test = test_set(target)
            sources = [h for h in HAZARDS if h != target]
            best = best_source(target)
            single = load_files(best, BUDGET_PER_CLASS, seed)
            six = six_source_files(target, seed)
            tgt_u = unlabelled_target(target, 4 * q, seed)
            for meth in B4_METHODS:
                if (meth, target, seed) in done:
                    continue
                src = single if meth.endswith('single') else six
                t0 = time.time()
                if meth.startswith(('naive', 'pooling')):
                    m = train_plain(src, seed)
                elif meth.startswith('dann'):
                    m = train_dann(src, tgt_u, seed)
                else:
                    m = train_coral(src, tgt_u, seed)
                res = evaluate(m, test)
                mins = round((time.time() - t0) / 60, 2)
                rows.append({'method': meth, 'held_out': target, 'seed': seed,
                             'source': best if meth.endswith('single') else 'all six',
                             'n_train': len(src),
                             'n_target_unlabelled': 0 if meth.startswith(('naive', 'pooling')) else len(tgt_u),
                             **res, 'minutes': mins})
                save_rows(tag, rows)
                print(f'  {meth:13s} {target:11s} seed={seed} F1w={res["f1_weighted"]:.4f} ({mins} min)',
                      flush=True)
                if meth == 'pooling_six' and RUN.get('B2', True):
                    fewshot_from_base(m, target, seed, res, mins)
                free(m)


# ═══════════════════════════════════════════════════════════════
# [B5] DINOv2 UNDER THE SIX-SOURCE BUDGET
# ═══════════════════════════════════════════════════════════════
class LoRAWrappedQKV(nn.Module):
    """Same LoRA wrapper as DINOv2_CrossHazard_Colab_LoRA.ipynb (rank 8 on Q and V)."""
    def __init__(self, orig, dim, rank):
        super().__init__()
        self.orig, self.dim = orig, dim
        self.q_down, self.q_up = nn.Linear(dim, rank, bias=False), nn.Linear(rank, dim, bias=False)
        self.v_down, self.v_up = nn.Linear(dim, rank, bias=False), nn.Linear(rank, dim, bias=False)
        for dn, up in [(self.q_down, self.q_up), (self.v_down, self.v_up)]:
            nn.init.kaiming_uniform_(dn.weight, a=math.sqrt(5)); nn.init.zeros_(up.weight)
    def forward(self, x):
        qkv = self.orig(x)
        d = self.dim
        dq = self.q_up(self.q_down(x)); dv = self.v_up(self.v_down(x))
        return torch.cat([qkv[..., :d] + dq, qkv[..., d:2 * d], qkv[..., 2 * d:] + dv], dim=-1)


class DINOv2Clf(nn.Module):
    def __init__(self, mode):
        super().__init__()
        if FAKE_DINO:
            self.backbone = timm.create_model('vit_small_patch16_224', pretrained=False,
                                              num_classes=0, img_size=IMG_SIZE)
        else:
            self.backbone = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14', verbose=False, trust_repo=True)
        dim = self.backbone.embed_dim
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Dropout(0.1), nn.Linear(dim, 4))
        if mode != 'full':                       # full = every backbone weight is trained
            for p in self.backbone.parameters():
                p.requires_grad = False
        if mode == 'lora':
            for blk in self.backbone.blocks:
                blk.attn.qkv = LoRAWrappedQKV(blk.attn.qkv, blk.attn.qkv.in_features, 8)
    def forward(self, x):
        return self.head(self.backbone(x))


def train_dino(files, seed, mode):
    set_seed(seed)
    m = to_device(DINOv2Clf(mode))
    ld = loader(DS(files, TRAIN_TF), BATCH, True, drop_last=len(files) > BATCH, keep=True)
    opt = optim.AdamW([p for p in m.parameters() if p.requires_grad],
                      lr=1e-3 if mode == 'frozen' else 1e-4, weight_decay=1e-4)
    step = Stepper(opt)
    crit = nn.CrossEntropyLoss(weight=class_weights([l for _, l in files]))
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    for _ in range(EPOCHS):
        m.train()
        for x, y in ld:
            x, y = dev(x), y.to(DEVICE, non_blocking=True)
            with autocast():
                out = m(x)
            step(crit(out.float(), y))
        sched.step()
    return m


def b5_dinov2():
    banner('[B5] DINOv2 under the six-source budget')
    tag = 'b5_dinov2'
    rows = load_rows(tag)
    done = {(r['mode'], r['held_out'], r['seed']) for r in rows}
    for seed in SEEDS:
        for target in HAZARDS:
            six = six_source_files(target, seed)
            for mode in ('frozen', 'lora'):
                if (mode, target, seed) in done:
                    continue
                t0 = time.time()
                m = train_dino(six, seed, mode)
                res = evaluate(m, test_set(target))
                rows.append({'mode': mode, 'held_out': target, 'seed': seed, 'n_train': len(six),
                             **res, 'minutes': round((time.time() - t0) / 60, 2)})
                save_rows(tag, rows)
                print(f'  DINOv2-{mode:6s} {target:11s} seed={seed} F1w={res["f1_weighted"]:.4f}', flush=True)
                free(m)


def b5b_jobs():
    src = 'hurricane' if 'hurricane' in HAZARDS else HAZARDS[0]
    return [('frozen', h) for h in HAZARDS] + [('lora', src), ('full', src)]


def b5b_dinov2_single():
    banner('[B5b] DINOv2 trained on one source (B0 budget), tested on every hazard')
    tag = 'b5b_dinov2_single'
    rows = load_rows(tag)
    done = {(r['mode'], r['train_hazard'], r['seed']) for r in rows}
    pred_dir = RESULTS_DIR / 'b5b_predictions'
    pred_dir.mkdir(exist_ok=True)
    for seed in SEEDS:
        for mode, h in b5b_jobs():
            if (mode, h, seed) in done:
                continue
            train = b0_train_set(h, seed)
            t0 = time.time()
            m = train_dino(train, seed, mode)
            preds_all, new = {}, []
            for t in HAZARDS:
                res, pr = evaluate(m, test_set(t), return_preds=True)
                preds_all[t] = pr
                new.append({'mode': mode, 'seed': seed, 'train_hazard': h, 'test_hazard': t,
                            'scenario': 'IN-DOMAIN' if t == h else 'CROSS-DOMAIN', 'n_train': len(train), **res})
            np.savez_compressed(pred_dir / f'DINOv2-{mode}_{h}_seed{seed}.npz', **preds_all)
            mins = round((time.time() - t0) / 60, 2)
            for r in new:
                r['minutes'] = mins
            rows += new
            save_rows(tag, rows)
            ind = [r['f1_weighted'] for r in new if r['scenario'] == 'IN-DOMAIN'][0]
            crs = np.mean([r['f1_weighted'] for r in new if r['scenario'] != 'IN-DOMAIN'])
            print(f'  DINOv2-{mode:6s} seed={seed} train={h:11s} in={ind:.4f} cross={crs:.4f} ({mins} min)', flush=True)
            free(m)


# ═══════════════════════════════════════════════════════════════
# [B6] HIDR UNDER THE NEW PROTOCOL
# ═══════════════════════════════════════════════════════════════
class HIDRNet(nn.Module):
    """HIDR full v2: shared ResNet50 trunk + damage head, hazard head behind a gradient
    reversal layer, and a projection head for supervised contrastive learning."""
    def __init__(self, n_hazards):
        super().__init__()
        self.features = resnet_trunk()
        self.damage_head = nn.Sequential(nn.Linear(2048, 512), nn.ReLU(inplace=True), nn.Dropout(0.3),
                                         nn.Linear(512, 4))
        self.hazard_head = nn.Sequential(nn.Linear(2048, 512), nn.ReLU(inplace=True), nn.Dropout(0.3),
                                         nn.Linear(512, n_hazards))
        self.proj_head = nn.Sequential(nn.Linear(2048, 512), nn.ReLU(inplace=True), nn.Linear(512, HIDR_EMB))
    def forward(self, x, alpha=1.0):
        f = self.features(x).flatten(1)
        return self.damage_head(f), self.hazard_head(GRL.apply(f, alpha)), self.proj_head(f)


class DamageOnly(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net
    def forward(self, x):
        return self.net.damage_head(self.net.features(x).flatten(1))


def supcon_loss(emb, labels, temp):
    emb = F.normalize(emb, dim=1)
    B = emb.size(0)
    sim = emb @ emb.T / temp
    sim = sim - sim.max(dim=1, keepdim=True)[0].detach()
    self_mask = torch.eye(B, device=emb.device)
    pos = (labels.view(-1, 1) == labels.view(1, -1)).float() - self_mask
    pos = pos.clamp(min=0)
    exp_sim = torch.exp(sim) * (1 - self_mask)
    log_prob = sim - torch.log(exp_sim.sum(1, keepdim=True) + 1e-12)
    cnt = pos.sum(1)
    valid = cnt > 0
    if valid.sum() == 0:
        return torch.zeros((), device=emb.device)
    return -((pos * log_prob).sum(1)[valid] / cnt[valid]).mean()


def hidr_modes():
    return ['full', 'base'] + (['no_adv', 'no_con'] if B6_ABLATION else [])


def train_hidr(files, seed, mode):
    """mode: full = damage + adversarial + contrastive; base = damage loss only (same network,
    epochs and batch); no_adv / no_con = ablations."""
    set_seed(seed)
    n_h = len({h for _, _, h in files})
    m = to_device(HIDRNet(n_h))
    bs = min(HIDR_BATCH, len(files))
    ld = loader(DS3(files, TRAIN_TF), bs, True, drop_last=len(files) > bs, keep=True)
    opt = optim.Adam(m.parameters(), lr=LR, weight_decay=1e-4)
    step = Stepper(opt)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=HIDR_EPOCHS)
    ce_d = nn.CrossEntropyLoss(weight=class_weights([d for _, d, _ in files]))
    ce_h = nn.CrossEntropyLoss()
    use_adv, use_con = mode in ('full', 'no_con'), mode in ('full', 'no_adv')
    for ep in range(HIDR_EPOCHS):
        m.train()
        if not use_adv or ep < HIDR_WARMUP:
            alpha, adv_on = 0.0, False
        else:
            p = (ep - HIDR_WARMUP) / max(HIDR_EPOCHS - HIDR_WARMUP, 1)
            alpha, adv_on = 2.0 / (1.0 + math.exp(-HIDR_GAMMA * p)) - 1.0, True
        for x, d, h in ld:
            x, d, h = dev(x), d.to(DEVICE), h.to(DEVICE)
            with autocast():
                dl_, hl, emb = m(x, alpha)
            loss = ce_d(dl_.float(), d)
            if use_con:
                loss = loss + HIDR_LAMBDA_CON * supcon_loss(emb.float(), d, HIDR_TEMP)
            if adv_on:
                loss = loss + HIDR_LAMBDA_ADV * ce_h(hl.float(), h)
            step(loss)
        sched.step()
    return DamageOnly(m)


def b6_hidr():
    banner('[B6] HIDR vs the same network without the invariance terms (six-source budget)')
    tag = 'b6_hidr'
    rows = load_rows(tag)
    done = {(r['mode'], r['held_out'], r['seed']) for r in rows}
    for seed in SEEDS:
        for target in HAZARDS:
            sources = [h for h in HAZARDS if h != target]
            files = [(p, l, i) for i, s in enumerate(sources) for p, l in load_files(s, q_per_source(), seed)]
            for mode in hidr_modes():
                if (mode, target, seed) in done:
                    continue
                t0 = time.time()
                m = train_hidr(files, seed, mode)
                res = evaluate(m, test_set(target))
                rows.append({'mode': mode, 'held_out': target, 'seed': seed, 'n_train': len(files),
                             **res, 'minutes': round((time.time() - t0) / 60, 2)})
                save_rows(tag, rows)
                print(f'  HIDR-{mode:6s} {target:11s} seed={seed} F1w={res["f1_weighted"]:.4f} '
                      f'({rows[-1]["minutes"]} min)', flush=True)
                free(m)


# ═══════════════════════════════════════════════════════════════
# [B3] WITHIN-HAZARD SPLITS: leave-one-event-out / image-grouped / random
# ═══════════════════════════════════════════════════════════════
def split_hazard(hazard, mode, seed, held_event=None):
    """(train, test) for one hazard. Same budget in every mode: train up to
    BUDGET_PER_CLASS per class, test up to TEST_PER_CLASS per class."""
    rng = np.random.RandomState(seed)
    train, test = [], []
    if mode == 'image':
        imgs = sorted({image_of(p) for c in DAMAGE_CLASSES for p in pool(hazard, c)})
        perm = np.random.RandomState(TEST_SEED).permutation(len(imgs))
        test_imgs = {imgs[i] for i in perm[:max(1, len(imgs) // 5)]}
    for c, ci in CLASS_TO_IDX.items():
        pl = pool(hazard, c)
        if mode == 'random':
            perm = np.random.RandomState(TEST_SEED).permutation(len(pl))
            n_te = min(TEST_PER_CLASS, len(pl) // 5)
            te = [pl[i] for i in perm[:n_te]]
            tr = [pl[i] for i in perm[n_te:]]
        elif mode == 'image':
            te = take([p for p in pl if image_of(p) in test_imgs], TEST_PER_CLASS, np.random.RandomState(TEST_SEED))
            tr = [p for p in pl if image_of(p) not in test_imgs]
        else:  # event
            te = take([p for p in pl if event_of(p) == held_event], TEST_PER_CLASS, np.random.RandomState(TEST_SEED))
            tr = [p for p in pl if event_of(p) != held_event]
        tr = take(tr, BUDGET_PER_CLASS, rng)
        train += [(p, ci) for p in tr]
        test += [(p, ci) for p in te]
    assert not ({p for p, _ in train} & {p for p, _ in test})
    return train, test


def b3_jobs():
    jobs = []
    for mode in B3_MODES:
        for h in HAZARDS:
            if mode == 'event':
                ev = events_of(h)
                if len(ev) >= 2:
                    jobs += [(mode, h, e) for e in ev]
            else:
                jobs.append((mode, h, '-'))
    return jobs


def b3_splits():
    banner('[B3] within-hazard splits: event / image / random')
    tag = 'b3_splits'
    rows = load_rows(tag)
    done = {(r['mode'], r['hazard'], r['held_event'], r['seed']) for r in rows}
    for h in HAZARDS:
        if len(events_of(h)) < 2:
            print(f'  {h}: one event only ({events_of(h)}), no leave-one-event-out split possible')
    for seed in SEEDS:
        for mode, h, e in b3_jobs():
            if (mode, h, e, seed) in done:
                continue
            train, test = split_hazard(h, mode, seed, None if e == '-' else e)
            if len(test) < B3_MIN_TEST or len(train) < B3_MIN_TRAIN:
                print(f'  [too small] {mode} {h} {e}: train={len(train)} test={len(test)}')
                rows.append({'mode': mode, 'hazard': h, 'held_event': e, 'seed': seed,
                             'n_train': len(train), 'n_test': len(test), 'skipped': True})
                save_rows(tag, rows)
                continue
            t0 = time.time()
            m = train_plain(train, seed)
            res = evaluate(m, test)
            row = {'mode': mode, 'hazard': h, 'held_event': e, 'seed': seed, 'n_train': len(train),
                   **res, 'skipped': False, **{f'test_{c}': n for c, n in per_class_counts(test).items()}}
            row['cross_hazard_mean_f1'] = round(float(np.mean(
                [evaluate(m, test_set(o))['f1_weighted'] for o in HAZARDS if o != h])), 4)
            row['minutes'] = round((time.time() - t0) / 60, 2)
            rows.append(row)
            save_rows(tag, rows)
            print(f'  {mode:6s} {h:11s} {e:22s} seed={seed} F1w={res["f1_weighted"]:.4f} '
                  f'(train {len(train)}, test {len(test)}, {row["minutes"]} min)', flush=True)
            free(m)


# ═══════════════════════════════════════════════════════════════
# GRAD-CAM (used by B7 and FIG)
# ═══════════════════════════════════════════════════════════════
def gradcam(model, x):
    """Batched Grad-CAM on layer4 of a torchvision ResNet50 for its predicted class.
    Returns cam (B, H, W) normalised to sum 1, predicted class and softmax."""
    store = {}
    hook = model.layer4.register_forward_hook(lambda mod, i, o: store.__setitem__('a', o))
    model.eval()
    with torch.enable_grad():
        logits = model(x.float())
        pred = logits.argmax(1)
        a = store['a']
        g = torch.autograd.grad(logits.gather(1, pred[:, None]).sum(), a)[0]
    hook.remove()
    w = g.float().mean((2, 3), keepdim=True)
    cam = F.relu((w * a.float()).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode='bilinear', align_corners=False)[:, 0]
    cam = cam / cam.flatten(1).sum(1).clamp(min=1e-12)[:, None, None]
    return cam.detach(), pred.detach(), logits.softmax(1).detach()


# ═══════════════════════════════════════════════════════════════
# [B7] END-TO-END ON FULL xBD SCENES
# ═══════════════════════════════════════════════════════════════
try:
    from scipy import ndimage
except ImportError:
    ndimage = None
try:
    from skimage.segmentation import watershed as _watershed
except ImportError:
    _watershed = None


def parse_wkt(w):
    nums = re.findall(r'[-+]?\d*\.?\d+', w)
    return [(float(nums[i]), float(nums[i + 1])) for i in range(0, len(nums) - 1, 2)]


def read_polys(json_path):
    d = json.load(open(json_path))
    out = []
    for f in d.get('features', {}).get('xy', []):
        coords = parse_wkt(f.get('wkt', ''))
        if len(coords) >= 3:
            out.append((coords, f.get('properties', {}).get('subtype', 'un-classified')))
    return out


def gt_instances(polys, W, H):
    im = Image.new('I', (W, H), 0)
    dr = ImageDraw.Draw(im)
    for k, (coords, _) in enumerate(polys):
        dr.polygon(coords, fill=k + 1)
    return np.array(im, dtype=np.int32)


def loc_targets(inst):
    """Two channels: building mask and building core (mask minus a 2-pixel band at every
    edge), so that touching buildings can be separated again."""
    mask = inst > 0
    edge = (ndimage.maximum_filter(inst, 3) != ndimage.minimum_filter(inst, 3)) & mask
    edge = ndimage.binary_dilation(edge, iterations=1) & mask
    return np.stack([mask, mask & ~edge]).astype(np.uint8)


class _Up(nn.Module):
    def __init__(self, cin, cskip, cout):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(cin + cskip, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout),
                                  nn.ReLU(inplace=True), nn.Conv2d(cout, cout, 3, padding=1, bias=False),
                                  nn.BatchNorm2d(cout), nn.ReLU(inplace=True))
    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=False)
        return self.conv(torch.cat([x, skip], 1))


class UNet34(nn.Module):
    """U-Net with an ImageNet ResNet34 encoder; 2 outputs (building mask, building core)."""
    def __init__(self, pretrained=True):
        super().__init__()
        r = models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu)
        self.pool = r.maxpool
        self.l1, self.l2, self.l3, self.l4 = r.layer1, r.layer2, r.layer3, r.layer4
        self.d4, self.d3 = _Up(512, 256, 256), _Up(256, 128, 128)
        self.d2, self.d1 = _Up(128, 64, 64), _Up(64, 64, 32)
        self.head = nn.Sequential(nn.Conv2d(32, 16, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(16, 2, 1))
    def forward(self, x):
        s0 = self.stem(x)
        x1 = self.l1(self.pool(s0)); x2 = self.l2(x1); x3 = self.l3(x2); x4 = self.l4(x3)
        y = self.d1(self.d2(self.d3(self.d4(x4, x3), x2), x1), s0)
        return F.interpolate(self.head(y), size=x.shape[-2:], mode='bilinear', align_corners=False)


_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def seg_loss(out, t):
    bce = F.binary_cross_entropy_with_logits(out, t)
    p = torch.sigmoid(out)
    dice = 1 - (2 * (p * t).sum((2, 3)) + 1) / (p.sum((2, 3)) + t.sum((2, 3)) + 1)
    return bce + dice.mean()


def e2e_path(row, kind):
    base = E2E_DIR / 'e2e' / row.role
    return {'pre': base / f'{row.image_id}_pre_disaster.png',
            'post': base / f'{row.image_id}_post_disaster.png',
            'json': base / f'{row.image_id}_post_disaster.json'}[kind]


def e2e_manifest():
    """Unzips xbd_e2e.zip once and checks every scene against the B0 split:
    test scenes must be B0 test images, localizer scenes must be B0 training images."""
    man_p = E2E_DIR / 'e2e' / 'manifest.csv'
    if not man_p.exists():
        if not E2E_ZIP.exists():
            return None
        print(f'Unzipping {E2E_ZIP.name} ...')
        E2E_DIR.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(E2E_ZIP) as z:
            z.extractall(E2E_DIR)
    man = pd.read_csv(man_p)
    ok = []
    for r in man.itertuples():
        if r.hazard not in HAZARDS:
            ok.append(False); continue
        _, _, test_imgs, all_imgs = b0_split(r.hazard)
        good = (r.image_id in test_imgs) if r.role == 'test' else (r.image_id in all_imgs and r.image_id not in test_imgs)
        good = good and all(e2e_path(r, k).exists() for k in (['pre', 'post', 'json'] if r.role == 'test' else ['pre', 'json']))
        ok.append(good)
    ok = np.array(ok, dtype=bool)
    if (~ok).sum():
        print(f'  [e2e] {(~ok).sum()} scenes dropped (not in the right side of the B0 split, or files missing)')
    man = man[ok]
    te = man[man.role == 'test'].groupby('hazard').head(E2E_MAX_TEST_PER_HAZARD)
    tr = man[man.role == 'train'].groupby('hazard').head(E2E_MAX_TRAIN_PER_HAZARD)
    print(f'  [e2e] test scenes {dict(Counter(te.hazard))}, localizer scenes {dict(Counter(tr.hazard))}')
    return pd.concat([te, tr])


def train_localizer(train_rows, seed):
    set_seed(seed)
    rng = np.random.RandomState(seed)
    imgs, tgts = [], []
    for r in train_rows.itertuples():
        pre = np.array(Image.open(e2e_path(r, 'pre')).convert('RGB'))
        H, W = pre.shape[:2]
        t = loc_targets(gt_instances(read_polys(e2e_path(r, 'json')), W, H))
        imgs.append(torch.from_numpy(pre).permute(2, 0, 1).contiguous())
        tgts.append(torch.from_numpy(t))
    total = sum(i.numel() + t.numel() for i, t in zip(imgs, tgts))
    on_gpu = CUDA and total < 0.4 * torch.cuda.mem_get_info()[0]
    if on_gpu:
        imgs, tgts = [i.to(DEVICE) for i in imgs], [t.to(DEVICE) for t in tgts]
    m = to_device(UNet34(pretrained=not NO_PRETRAIN))
    opt = optim.AdamW(m.parameters(), lr=LOC_LR, weight_decay=1e-4)
    step = Stepper(opt)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=LOC_ITERS)
    mean, std = _MEAN.to(DEVICE), _STD.to(DEVICE)
    m.train()
    for it in range(LOC_ITERS):
        xb, tb = [], []
        for _ in range(LOC_BATCH):
            i = rng.randint(len(imgs))
            x, t = imgs[i], tgts[i]
            H, W = x.shape[1:]
            c = min(LOC_CROP, H, W) // 32 * 32
            y0, x0 = rng.randint(0, H - c + 1), rng.randint(0, W - c + 1)
            x, t = x[:, y0:y0 + c, x0:x0 + c], t[:, y0:y0 + c, x0:x0 + c]
            k = rng.randint(4)
            x, t = torch.rot90(x, k, (1, 2)), torch.rot90(t, k, (1, 2))
            if rng.rand() < 0.5:
                x, t = torch.flip(x, (2,)), torch.flip(t, (2,))
            xb.append(x); tb.append(t)
        X = torch.stack(xb).to(DEVICE).float() / 255
        X = X * torch.empty(X.size(0), 1, 1, 1, device=DEVICE).uniform_(0.8, 1.2)
        X = (X.clamp(0, 1) - mean) / std
        T = torch.stack(tb).to(DEVICE).float()
        with autocast():
            out = m(dev(X))
        step(seg_loss(out.float(), T))
        sched.step()
        if (it + 1) % 1000 == 0:
            print(f'    localizer seed={seed} iter {it + 1}/{LOC_ITERS}', flush=True)
    m.eval()
    return m


def get_localizer(train_rows, seed):
    p = CKPT_DIR / 'weights' / f'localizer_seed{seed}.pt'
    if p.exists():
        return load_weights(to_device(UNet34(pretrained=False)), p).eval()
    t0 = time.time()
    m = train_localizer(train_rows, seed)
    save_weights(m, p)
    rows = load_rows('b7_localizer')
    rows.append({'seed': seed, 'n_train_scenes': len(train_rows), 'iters': LOC_ITERS, 'batch': LOC_BATCH,
                 'crop': LOC_CROP, 'minutes': round((time.time() - t0) / 60, 2)})
    save_rows('b7_localizer', rows)
    return m


@torch.no_grad()
def localize(m, pre_np):
    H, W = pre_np.shape[:2]
    ph, pw = (32 - H % 32) % 32, (32 - W % 32) % 32
    x = torch.from_numpy(pre_np).permute(2, 0, 1)[None].float().div(255)
    x = F.pad((x - _MEAN) / _STD, (0, pw, 0, ph))
    x = x.to(DEVICE)
    with autocast():
        o = m(dev(x)).float() + torch.flip(m(dev(torch.flip(x, (3,)))).float(), (3,))
    p = torch.sigmoid(o / 2)[0, :, :H, :W].cpu().numpy()
    mask, core = p[0] > 0.5, p[1] > 0.5
    markers, n = ndimage.label(core)
    if _watershed is not None and n > 0:
        inst = _watershed(-p[0], markers, mask=mask).astype(np.int32)
    else:
        inst = markers.astype(np.int32)
    left = mask & (inst == 0)                     # mask blobs without a core: their own instance
    lab2, n2 = ndimage.label(left)
    inst[lab2 > 0] = lab2[lab2 > 0] + inst.max()
    areas = np.bincount(inst.ravel())
    small = np.where(areas < LOC_MIN_AREA)[0]
    small = small[small > 0]
    if len(small):
        inst[np.isin(inst, small)] = 0
    _, inv = np.unique(inst, return_inverse=True)
    inst = inv.reshape(inst.shape).astype(np.int32)
    if (inst == 0).sum() == 0:                    # no background pixel at all: shift labels
        inst = inst + 1
    return inst


def match_instances(pred, gt):
    npred, ngt = int(pred.max()), int(gt.max())
    if npred == 0 or ngt == 0:
        return []
    inter = np.bincount((pred.astype(np.int64) * (ngt + 1) + gt).ravel(),
                        minlength=(npred + 1) * (ngt + 1)).reshape(npred + 1, ngt + 1)
    ap, ag = inter.sum(1), inter.sum(0)
    I = inter[1:, 1:]
    iou = I / np.maximum(ap[1:, None] + ag[None, 1:] - I, 1)
    pi, gi = np.where(iou > MATCH_IOU)            # IoU > 0.5 is one-to-one
    return list(zip((pi + 1).tolist(), (gi + 1).tolist()))


def _jpeg(pil):
    """Training patches were stored as JPEG (quality 90); do the same round trip."""
    b = io.BytesIO()
    pil.save(b, 'JPEG', quality=90)
    b.seek(0)
    return Image.open(b).convert('RGB')


def crop_box(post, x1, y1, x2, y2):
    W, H = post.size
    x1, y1, x2, y2 = max(0, x1 - CROP_PAD), max(0, y1 - CROP_PAD), min(W, x2 + CROP_PAD), min(H, y2 + CROP_PAD)
    if x2 - x1 < 5 or y2 - y1 < 5:
        return None, None
    return _jpeg(post.crop((x1, y1, x2, y2)).resize((224, 224), Image.LANCZOS)), (x1, y1, x2, y2)


def crop_poly(post, coords):
    xs, ys = [c[0] for c in coords], [c[1] for c in coords]
    return crop_box(post, int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys)))


def poly_mask(coords, box, size=224):
    x1, y1, x2, y2 = box
    sx, sy = size / (x2 - x1), size / (y2 - y1)
    im = Image.new('L', (size, size), 0)
    ImageDraw.Draw(im).polygon([((x - x1) * sx, (y - y1) * sy) for x, y in coords], fill=1)
    return np.array(im, dtype=np.float32)


@torch.no_grad()
def classify(m, X, bs=256):
    out = []
    for i in range(0, len(X), bs):
        with autocast():
            out.append(m(dev(X[i:i + bs])).float().argmax(1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, dtype=np.int64)


def b7_end_to_end():
    banner('[B7] end-to-end on full xBD scenes (own localizer + B0 damage classifiers)')
    if ndimage is None:
        print('  scipy missing, B7 skipped'); return
    man = e2e_manifest()
    if man is None:
        print(f'  {E2E_ZIP} not found: B7 skipped (the raw xBD download at the start did not work; '
              f'see [E2E-DATA] in the log, fix the links in the first cell and run the notebook again).')
        return
    tag, ctag = 'b7_end_to_end', 'b7_cam_footprint'
    rows, crows = load_rows(tag), load_rows(ctag)
    done = {(r['seed'], r['source'], r['target']) for r in rows}
    cdone = {(r['seed'], r['source'], r['target']) for r in crows}
    test_rows, train_rows = man[man.role == 'test'], man[man.role == 'train']
    for seed in SEEDS:
        if all((seed, s, t) in done and (seed, s, t) in cdone for s in HAZARDS for t in HAZARDS):
            continue
        loc = get_localizer(train_rows, seed)
        clfs = {s: resnet_b0(s, seed) for s in HAZARDS}
        for t in HAZARDS:
            if all((seed, s, t) in done and (seed, s, t) in cdone for s in HAZARDS):
                continue
            t0 = time.time()
            acc = {s: defaultdict(list) for s in HAZARDS}
            L = Counter()
            cam_X, cam_M = [], []
            scenes = test_rows[test_rows.hazard == t]
            per_scene_cam = max(1, int(math.ceil(CAM_MAX_PER_HAZARD / max(len(scenes), 1))))
            for r in scenes.itertuples():
                pre = np.array(Image.open(e2e_path(r, 'pre')).convert('RGB'))
                post = Image.open(e2e_path(r, 'post')).convert('RGB')
                polys = read_polys(e2e_path(r, 'json'))
                W, H = post.size
                gt = gt_instances(polys, W, H)
                dmg = np.array([CLASS_TO_IDX.get(sub, -1) for _, sub in polys], dtype=np.int64)
                pred = localize(loc, pre)
                pairs = match_instances(pred, gt)
                ag = np.bincount(gt.ravel(), minlength=len(polys) + 1)
                valid_gt = [g for g in range(1, len(polys) + 1) if ag[g] > 0]
                mp, mg = {p for p, _ in pairs}, {g for _, g in pairs}
                n_pred = int(pred.max())
                L['tp'] += len(pairs); L['fp'] += n_pred - len(pairs); L['fn'] += len(valid_gt) - len(mg)
                pm, gm = pred > 0, gt > 0
                L['ptp'] += int((pm & gm).sum()); L['pfp'] += int((pm & ~gm).sum()); L['pfn'] += int((~pm & gm).sum())
                L['n_scenes'] += 1; L['n_gt'] += len(valid_gt); L['n_pred'] += n_pred
                L['n_gt_damage'] += int(sum(dmg[g - 1] >= 0 for g in valid_gt))
                sl = ndimage.find_objects(pred)
                items, missed = [], []
                for p, g in pairs:
                    lab = int(dmg[g - 1])
                    if lab < 0:
                        continue                          # un-classified building: no damage label
                    s_ = sl[p - 1]
                    c, _ = crop_box(post, s_[1].start, s_[0].start, s_[1].stop - 1, s_[0].stop - 1)
                    if c is None:
                        missed.append(lab)
                    else:
                        items.append(('m', lab, c))
                for p in range(1, n_pred + 1):
                    if p in mp or sl[p - 1] is None:
                        continue
                    s_ = sl[p - 1]
                    c, _ = crop_box(post, s_[1].start, s_[0].start, s_[1].stop - 1, s_[0].stop - 1)
                    if c is not None:
                        items.append(('fp', 4, c))
                missed += [int(dmg[g - 1]) for g in valid_gt if g not in mg and dmg[g - 1] >= 0]
                n_cam = 0
                for g in np.random.RandomState(0).permutation(len(polys)) + 1:
                    lab = int(dmg[g - 1])
                    if lab < 0:
                        continue
                    c, box = crop_poly(post, polys[g - 1][0])
                    if c is None:
                        continue
                    items.append(('o', lab, c))
                    if n_cam < per_scene_cam and len(cam_X) < CAM_MAX_PER_HAZARD:
                        cam_X.append(TEST_TF(c)); cam_M.append(poly_mask(polys[g - 1][0], box, IMG_SIZE)); n_cam += 1
                X = torch.stack([TEST_TF(c) for _, _, c in items]) if items else torch.zeros(0, 3, IMG_SIZE, IMG_SIZE)
                for s, mdl in clfs.items():
                    pr = classify(mdl, X)
                    a = acc[s]
                    for (kind, lab, _), pp in zip(items, pr):
                        if kind == 'm':
                            a['yt'].append(lab); a['yp'].append(int(pp)); a['mt'].append(lab); a['mp'].append(int(pp))
                        elif kind == 'fp':
                            a['yt'].append(4); a['yp'].append(int(pp))
                        else:
                            a['ot'].append(lab); a['op'].append(int(pp))
                    a['yt'] += missed; a['yp'] += [4] * len(missed)
            prec = L['tp'] / max(L['tp'] + L['fp'], 1); rec = L['tp'] / max(L['tp'] + L['fn'], 1)
            loc_f1 = 2 * prec * rec / max(prec + rec, 1e-12)
            pix_f1 = 2 * L['ptp'] / max(2 * L['ptp'] + L['pfp'] + L['pfn'], 1)
            for s in HAZARDS:
                if (seed, s, t) in done:
                    continue
                a = acc[s]
                f = lambda yt, yp, av: float(f1_score(yt, yp, labels=[0, 1, 2, 3], average=av, zero_division=0)) if len(yt) else float('nan')
                e2e_w = f(a['yt'], a['yp'], 'weighted')
                rows.append({'seed': seed, 'source': s, 'target': t,
                             'scenario': 'IN-DOMAIN' if s == t else 'CROSS-DOMAIN',
                             'n_scenes': L['n_scenes'], 'n_gt_buildings': L['n_gt'], 'n_pred_buildings': L['n_pred'],
                             'n_gt_damage_labelled': L['n_gt_damage'],
                             'loc_precision': round(prec, 4), 'loc_recall': round(rec, 4), 'loc_f1': round(loc_f1, 4),
                             'loc_pixel_f1': round(pix_f1, 4),
                             'e2e_f1_weighted': round(e2e_w, 4), 'e2e_f1_macro': round(f(a['yt'], a['yp'], 'macro'), 4),
                             'matched_f1_weighted': round(f(a['mt'], a['mp'], 'weighted'), 4),
                             'oracle_f1_weighted': round(f(a['ot'], a['op'], 'weighted'), 4),
                             'oracle_f1_macro': round(f(a['ot'], a['op'], 'macro'), 4),
                             'combined_score': round(0.3 * loc_f1 + 0.7 * e2e_w, 4),
                             'n_matched_damage': len(a['mt']), 'n_oracle': len(a['ot']),
                             'minutes': round((time.time() - t0) / 60, 2)})
            save_rows(tag, rows)
            done |= {(seed, s, t) for s in HAZARDS}
            if cam_X:
                Xc, Mc = torch.stack(cam_X), torch.from_numpy(np.stack(cam_M))
                for s in HAZARDS:
                    if (seed, s, t) in cdone:
                        continue
                    fr = []
                    for i in range(0, len(Xc), 32):
                        cam, _, _ = gradcam(clfs[s], dev(Xc[i:i + 32]))
                        fr.append((cam.cpu() * Mc[i:i + 32]).flatten(1).sum(1).numpy())
                    fr = np.concatenate(fr)
                    area = Mc.flatten(1).mean(1).numpy()
                    crows.append({'seed': seed, 'source': s, 'target': t,
                                  'scenario': 'IN-DOMAIN' if s == t else 'CROSS-DOMAIN', 'n': len(fr),
                                  'cam_on_footprint': round(float(fr.mean()), 4),
                                  'footprint_area': round(float(area.mean()), 4),
                                  'ratio': round(float(np.mean(fr / np.maximum(area, 1e-6))), 4)})
                save_rows(ctag, crows)
                cdone |= {(seed, s, t) for s in HAZARDS}
            ind = [r for r in rows if r['seed'] == seed and r['target'] == t and r['source'] == t]
            print(f'  seed={seed} target={t:11s} loc F1={loc_f1:.3f} (pixel {pix_f1:.3f}), '
                  f'in-domain e2e F1={ind[0]["e2e_f1_weighted"] if ind else float("nan"):.3f}, '
                  f'{round((time.time() - t0) / 60, 1)} min', flush=True)
        free(loc, *clfs.values())


# ═══════════════════════════════════════════════════════════════
# [E2E-DATA] RAW xBD SCENES FOR B7, DOWNLOADED INSIDE THIS RUN
# ═══════════════════════════════════════════════════════════════
# Where the raw xBD comes from (the first that applies is used):
#   1) archives or folders you put in Drive: global_damage/xbd_raw/
#   2) official xview2.org links pasted into OFFICIAL_URLS (cell above this one)
#   3) the Hugging Face mirror of the xview2.org download (only if E2E_ALLOW_MIRROR)
XBD_PAT = re.compile(r'(?:^|/)([^/]+?)_(pre|post)_disaster\.(png|json)$')
XBD_ARCH = ('.tar.gz', '.tgz', '.tar')


def _xbd_sources_in_zip(z, label):
    names = z.namelist()
    out = [('zip', z, None, label)] if any(XBD_PAT.search(n) for n in names) else []
    out += [('zip-tar', z, n, n) for n in names if n.endswith(XBD_ARCH)]
    out += [('zip-zip', z, n, n) for n in names if n.endswith('.zip')]
    return out


def _xbd_sources_in_dir(d):
    out, loose = [], False
    for p in sorted(Path(d).rglob('*')):
        if p.is_file() and p.name.endswith(XBD_ARCH):
            out.append(('tarpath', p, None, p.name))
        elif p.is_file() and p.suffix == '.zip':
            out += _xbd_sources_in_zip(zipfile.ZipFile(p), p.name)
        elif p.is_file() and XBD_PAT.search(p.name):
            loose = True
    if loose:
        out.append(('dir', Path(d), None, f'{d} (unpacked files)'))
    return out


def _xbd_walk(src, on_member, work):
    import tarfile
    kind, obj, name, _ = src
    if kind == 'zip':
        for n in obj.namelist():
            if XBD_PAT.search(n):
                on_member(n, lambda n=n: obj.read(n))
    elif kind in ('zip-tar', 'tarpath'):
        f = obj.open(name) if kind == 'zip-tar' else open(obj, 'rb')
        with f, tarfile.open(fileobj=f, mode='r|*') as t:          # streamed, nothing unpacked
            for ti in t:
                if ti.isfile() and XBD_PAT.search(ti.name):
                    on_member(ti.name, lambda ti=ti: t.extractfile(ti).read())
    elif kind == 'zip-zip':
        p = work / Path(name).name
        if not p.exists():
            with obj.open(name) as f, open(p, 'wb') as o:
                shutil.copyfileobj(f, o, 64 << 20)
        for sub in _xbd_sources_in_zip(zipfile.ZipFile(p), p.name):
            _xbd_walk(sub, on_member, work)
    elif kind == 'dir':
        for p in sorted(obj.rglob('*')):
            if p.is_file() and XBD_PAT.search(p.name):
                on_member(str(p), lambda p=p: p.read_bytes())


def _xbd_download_official(urls, work):
    out = []
    for k, u in enumerate(urls):
        name = re.sub(r'[?#].*$', '', u).rstrip('/').split('/')[-1] or f'xbd_{k}.tar.gz'
        dst = work / name
        if not dst.exists():
            print(f'  downloading {name} from the official xview2.org link ...', flush=True)
            r = subprocess.run(['curl', '-L', '--fail', '--retry', '5', '-sS', '-o', str(dst) + '.part', u])
            if r.returncode != 0:
                raise RuntimeError(f'official link {k + 1} failed (links expire: open xview2.org/download again, '
                                   f'copy fresh links into the first cell and run the notebook again)')
            os.replace(str(dst) + '.part', dst)
        if dst.stat().st_size < 1_000_000 or open(dst, 'rb').read(512).lstrip().startswith(b'<'):
            dst.unlink()
            raise RuntimeError(f'official link {k + 1} returned a web page, not the archive '
                               f'(expired, or not the download-button link)')
        print(f'  {name}: {dst.stat().st_size / 1e9:.1f} GB', flush=True)
        out += _xbd_sources_in_zip(zipfile.ZipFile(dst), name) if zipfile.is_zipfile(dst) else [('tarpath', dst, None, name)]
    return out


def _xbd_download_mirror(work):
    _pip('huggingface_hub')
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'huggingface_hub', 'hf_xet'], check=False)
    from huggingface_hub import list_repo_files, hf_hub_download
    big = work / 'xbd_all.zip'
    if not (big.exists() and zipfile.is_zipfile(big)):
        parts = sorted(f for f in list_repo_files(XBD_MIRROR, repo_type='dataset') if f.startswith('images_part_'))
        with open(str(big) + '.joining', 'wb') as out:
            for k, p in enumerate(parts):
                f = hf_hub_download(XBD_MIRROR, p, repo_type='dataset', local_dir=str(work / 'dl'))
                with open(f, 'rb') as s_:
                    shutil.copyfileobj(s_, out, 64 << 20)
                os.remove(f)
                print(f'  mirror part {k + 1}/{len(parts)} joined', flush=True)
        os.replace(str(big) + '.joining', big)
    return _xbd_sources_in_zip(zipfile.ZipFile(big), 'xBD mirror')


def prepare_e2e_data():
    """Builds global_damage/xbd_e2e.zip (the scenes B7 needs) unless it is already on Drive."""
    banner('[E2E-DATA] raw xBD scenes for the end-to-end block')
    if E2E_ZIP.exists():
        print(f'  {E2E_ZIP.name} is already on Drive.')
        return
    work = LOCAL / 'xbd_raw'
    work.mkdir(parents=True, exist_ok=True)
    print(f'  free local disk: {shutil.disk_usage(work).free / 1e9:.0f} GB (about 45 GB needed)')
    urls = [u.strip() for u in OFFICIAL_URLS if u and u.strip()]
    drive_raw = DRIVE_DIR / 'xbd_raw'
    if drive_raw.exists() and any(drive_raw.iterdir()):
        print(f'  using the xBD you put in {drive_raw}')
        srcs = _xbd_sources_in_dir(drive_raw)
    elif urls:
        print(f'  using {len(urls)} official xview2.org links')
        srcs = _xbd_download_official(urls, work)
    elif E2E_ALLOW_MIRROR:
        print('  no official links given: using the Hugging Face mirror of the xview2.org download')
        srcs = _xbd_download_mirror(work)
    else:
        print('  no xBD source given; B7 will be skipped')
        return
    if not srcs:
        raise RuntimeError('no xBD scene files (*_pre_disaster.png, *_post_disaster.json) found in the source')
    split = {h: (b0_split(h)[3], b0_split(h)[2]) for h in HAZARDS}       # (all image ids, test image ids)
    test_ids = set().union(*[t for _, t in split.values()])
    raw, dmg = defaultdict(dict), {}
    for si, src in enumerate(srcs):
        print(f'  indexing {src[3]} ...', flush=True)
        def p1(n, read, si=si):
            m = XBD_PAT.search(n)
            key, kind = m.group(1), f'{m.group(2)}_{m.group(3)}'
            raw[key][kind] = (si, n)
            if kind == 'post_json' and key in test_ids:
                try:
                    d = json.loads(read())
                    dmg[key] = sum(f.get('properties', {}).get('subtype') in ('minor-damage', 'major-damage', 'destroyed')
                                   for f in d.get('features', {}).get('xy', []))
                except Exception:
                    dmg[key] = -1
        _xbd_walk(src, p1, work)
    rng = np.random.RandomState(0)                    # same rule and random stream as select_xbd_for_e2e.py
    picks = []
    for h, (al, test) in split.items():
        te = [i for i in sorted(test) if {'pre_png', 'post_png', 'post_json'} <= raw.get(i, {}).keys()]
        tr = [i for i in sorted(al - test) if {'pre_png', 'post_json'} <= raw.get(i, {}).keys()]
        order = sorted(te, key=lambda i: (-dmg.get(i, -1), rng.rand()))
        n = min(E2E_TEST_SCENES, len(te))
        top = order[: n // 2]
        rest = [i for i in te if i not in set(top)]
        rnd = [rest[k] for k in rng.permutation(len(rest))[: n - len(top)]]
        sel_te = sorted(top + rnd)
        sel_tr = sorted(tr[k] for k in rng.permutation(len(tr))[: min(E2E_TRAIN_SCENES, len(tr))])
        picks += [(h, i, 'test', 'top-damage' if i in set(top) else 'random') for i in sel_te]
        picks += [(h, i, 'train', 'random') for i in sel_tr]
        print(f'  {h:11s}: test scenes {len(sel_te):3d} (of {len(te)} found, {len(test)} in the split), '
              f'localizer scenes {len(sel_tr):3d} (of {len(tr)} found)')
    want = {}
    for h, i, role, how in picks:
        for k in (['pre_png', 'post_png', 'post_json'] if role == 'test' else ['pre_png', 'post_json']):
            si, n = raw[i][k]
            want[(si, n)] = f'e2e/{role}/{Path(n).name}'
    local_zip = work / 'xbd_e2e.zip'
    with zipfile.ZipFile(local_zip, 'w', zipfile.ZIP_STORED) as zo:
        for si, src in enumerate(srcs):
            names = {n for (s_, n) in want if s_ == si}
            if names:
                def p2(n, read, si=si):
                    if n in names:
                        zo.writestr(want[(si, n)], read())
                _xbd_walk(src, p2, work)
        zo.writestr('e2e/manifest.csv', 'hazard,image_id,role,how_picked\n' +
                    ''.join(f'{h},{i},{role},{how}\n' for h, i, role, how in picks))
    with zipfile.ZipFile(local_zip) as zc:
        n_files = len(zc.namelist()) - 1
    if n_files != len(want) or not picks:
        raise RuntimeError(f'only {n_files} of {len(want)} scene files were written; nothing copied to Drive')
    part = E2E_ZIP.with_name(E2E_ZIP.name + '.part')
    shutil.copy(local_zip, part)
    os.replace(part, E2E_ZIP)
    print(f'  {E2E_ZIP} written: {len(picks)} scenes, {local_zip.stat().st_size / 1e9:.2f} GB', flush=True)
    for p in work.iterdir():                          # free the local disk again
        if p.is_file():
            p.unlink()
    shutil.rmtree(work / 'dl', ignore_errors=True)


# ═══════════════════════════════════════════════════════════════
# [FIG] GRAD-CAM, t-SNE AND FEATURE GEOMETRY
# ═══════════════════════════════════════════════════════════════
@torch.no_grad()
def penultimate(m, X, bs=256):
    store = {}
    hook = m.avgpool.register_forward_hook(lambda mod, i, o: store.__setitem__('f', o))
    out = []
    for i in range(0, len(X), bs):
        with autocast():
            m(dev(X[i:i + bs]))
        out.append(store['f'].float().flatten(1).cpu().numpy())
    hook.remove()
    return np.concatenate(out)


def _denorm(x):
    return (x.cpu() * _STD[0] + _MEAN[0]).clamp(0, 1).permute(1, 2, 0).numpy()


def figures():
    banner('[FIG] Grad-CAM in-domain vs cross-hazard, t-SNE, feature geometry')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.manifold import TSNE
    from sklearn.metrics import silhouette_score
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.model_selection import cross_val_score
    fd = RESULTS_DIR / 'figures'
    fd.mkdir(exist_ok=True)
    seed0 = SEEDS[0]
    mods = {h: resnet_b0(h, seed0) for h in HAZARDS}

    # 1) Grad-CAM: first destroyed test building of every target (manifest order is random),
    #    seen by the in-domain model and by the strongest single donor (best_source)
    fig, axes = plt.subplots(3, len(HAZARDS), figsize=(2.6 * len(HAZARDS), 8.4))
    for j, t in enumerate(HAZARDS):
        test = test_set(t)
        pick = None
        for want in (3, 2, 1, 0):
            cand = [p for p, l in test if l == want]
            if cand:
                pick, lab = cand[0], want
                break
        x = TEST_TF(_open(pick))[None]
        axes[0, j].imshow(_denorm(x[0])); axes[0, j].set_title(f'{t}\n(true: {DAMAGE_CLASSES[lab]})', fontsize=9)
        src_x = best_source(t)
        for row, src in [(1, t), (2, src_x)]:
            cam, pr, prob = gradcam(mods[src], dev(x))
            axes[row, j].imshow(_denorm(x[0]))
            axes[row, j].imshow(cam[0].cpu().numpy(), cmap='jet', alpha=0.45)
            kind = 'in-domain' if src == t else f'from {src}'
            axes[row, j].set_title(f'{kind}: {DAMAGE_CLASSES[int(pr[0])]} ({float(prob[0, pr[0]]):.2f})', fontsize=8)
        for r_ in range(3):
            axes[r_, j].axis('off')
    plt.tight_layout()
    plt.savefig(fd / 'fig_gradcam_in_vs_cross.png', dpi=150, bbox_inches='tight'); plt.close()

    # 2) feature geometry on a class-balanced sample of every test set
    rng = np.random.RandomState(0)
    files, hz, dg = [], [], []
    for t in HAZARDS:
        for ci in range(4):
            cand = [p for p, l in test_set(t) if l == ci]
            for i in rng.permutation(len(cand))[:TSNE_PER_CLASS]:
                files.append(cand[i]); hz.append(HAZARDS.index(t)); dg.append(ci)
    hz, dg = np.array(hz), np.array(dg)
    X = torch.stack([TEST_TF(_open(p)) for p in files])
    rows = []
    for seed in SEEDS:
        ms = mods if seed == seed0 else {h: resnet_b0(h, seed) for h in HAZARDS}
        for s in HAZARDS:
            f = penultimate(ms[s], X)
            f = f / np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-12)
            within = [silhouette_score(f[hz == k], dg[hz == k], metric='cosine')
                      for k in range(len(HAZARDS)) if len(set(dg[hz == k])) > 1 and (hz == k).sum() > len(set(dg[hz == k]))]
            cv = max(2, min(5, int(np.bincount(dg).min()), int(np.bincount(hz).min())))
            k_nn = max(1, min(10, len(f) // 5))
            rows.append({'seed': seed, 'source': s, 'n': len(f),
                         'silhouette_by_hazard': round(float(silhouette_score(f, hz, metric='cosine')), 4),
                         'silhouette_by_damage': round(float(silhouette_score(f, dg, metric='cosine')), 4),
                         'silhouette_damage_within_hazard': round(float(np.mean(within)), 4) if within else np.nan,
                         'knn_acc_hazard': round(float(cross_val_score(KNeighborsClassifier(k_nn), f, hz, cv=cv).mean()), 4),
                         'knn_acc_damage': round(float(cross_val_score(KNeighborsClassifier(k_nn), f, dg, cv=cv).mean()), 4)})
            if seed == seed0 and s == ('earthquake' if 'earthquake' in HAZARDS else HAZARDS[0]):
                emb = TSNE(n_components=2, random_state=42, perplexity=max(2, min(30, len(f) // 4)),
                           init='pca').fit_transform(f)
                fig, ax = plt.subplots(1, 2, figsize=(11, 4.8))
                cmap = plt.get_cmap('tab10')
                for k, h in enumerate(HAZARDS):
                    ax[0].scatter(emb[hz == k, 0], emb[hz == k, 1], s=8, color=cmap(k), label=h)
                for ci in range(4):
                    ax[1].scatter(emb[dg == ci, 0], emb[dg == ci, 1], s=8, color=cmap(ci), label=DAMAGE_CLASSES[ci])
                ax[0].set_title(f'ResNet50 trained on {s}: coloured by hazard'); ax[1].set_title('coloured by damage grade')
                for a in ax:
                    a.legend(fontsize=7, markerscale=2); a.set_xticks([]); a.set_yticks([])
                plt.tight_layout()
                plt.savefig(fd / 'fig_tsne.png', dpi=150, bbox_inches='tight'); plt.close()
        if seed != seed0:
            free(*ms.values())
    pd.DataFrame(rows).to_csv(RESULTS_DIR / 'fig_feature_geometry.csv', index=False)
    print(pd.DataFrame(rows).drop(columns=['n']).groupby('seed').mean(numeric_only=True).round(3).to_string())
    free(*mods.values())


# ═══════════════════════════════════════════════════════════════
# [ANA] ANALYSIS: every table and number of the paper from the saved runs
# ═══════════════════════════════════════════════════════════════
def wf1(y, p, K=4):
    cm = np.bincount(y * K + p, minlength=K * K).reshape(K, K)
    tp, sup, pc = np.diag(cm).astype(float), cm.sum(1).astype(float), cm.sum(0).astype(float)
    prec = np.divide(tp, pc, out=np.zeros(K), where=pc > 0)
    rec = np.divide(tp, sup, out=np.zeros(K), where=sup > 0)
    f = np.divide(2 * prec * rec, prec + rec, out=np.zeros(K), where=(prec + rec) > 0)
    return float((f * sup).sum() / max(sup.sum(), 1))


def kendall_w(scores):
    from scipy.stats import rankdata
    R = np.vstack([rankdata(r) for r in scores])
    m, n = R.shape
    S = ((R.sum(0) - R.sum(0).mean()) ** 2).sum()
    return float(12 * S / (m ** 2 * (n ** 3 - n)))


def bh(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    q = p[o] * len(p) / (np.arange(len(p)) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q)
    out[o] = np.minimum(q, 1)
    return out


class NoData(Exception):
    pass


def _sec(name, fn, report):
    try:
        fn()
    except NoData as e:
        report.append(f'[analysis] {name}: skipped, {e}')
    except Exception as e:
        msg = f'[analysis] section {name} failed: {type(e).__name__}: {e}'
        print(msg)
        report.append(msg)
        if STRICT and isinstance(e, (NameError, AttributeError, TypeError, ImportError, UnboundLocalError, SyntaxError)):
            raise


def analysis():
    banner('[ANA] analysis of everything that has finished so far')
    from scipy import stats
    A = RESULTS_DIR / 'analysis'
    A.mkdir(exist_ok=True)
    K = {}           # key numbers for the manuscript
    report = []
    H = HAZARDS
    nH = len(H)
    b0 = pd.DataFrame(load_rows('b0_benchmark'))
    ctx = {}

    def msd(s):
        return f'{s.mean():.3f} ± {s.std(ddof=1):.3f}' if len(s) > 1 else f'{s.mean():.3f}'

    def load_preds():
        man = pd.read_csv(RESULTS_DIR / 'b0_test_manifest.csv')
        lab = {t: man[man.test_hazard == t].label.values.astype(np.int64) for t in H}
        img = {t: man[man.test_hazard == t].image_id.values for t in H}
        P = {}
        for f in sorted((RESULTS_DIR / 'b0_predictions').glob('*.npz')):
            mt = re.match(r'(.+)_([a-z]+)_seed(\d+)$', f.stem)
            if not mt:
                continue
            z = np.load(f)
            P[(mt.group(1), mt.group(2), int(mt.group(3)))] = {t: z[t].astype(np.int64) for t in z.files}
        ctx.update(lab=lab, img=img, P=P)

    def mats(archs, seeds, idx=None):
        """mean F1 matrix [src, tgt] over (arch, seed) present in P, optionally on test subsets idx[t]."""
        P, lab = ctx['P'], ctx['lab']
        M, n = np.zeros((nH, nH)), np.zeros((nH, nH))
        for (a, s, sd), pr in P.items():
            if a not in archs or sd not in seeds:
                continue
            i = H.index(s)
            for j, t in enumerate(H):
                ii = slice(None) if idx is None else idx[t]
                M[i, j] += wf1(lab[t][ii], pr[t][ii]); n[i, j] += 1
        with np.errstate(invalid='ignore'):
            return M / n

    def complete(a, sd):
        return all((a, h, sd) in ctx['P'] for h in H)

    def chti_of(M):
        n = M.shape[0]
        return np.array([np.mean([M[i, j] for j in range(n) if j != i]) / M[i, i] for i in range(n)])

    def hsm_of(M):
        S = 0.5 * (M + M.T)
        np.fill_diagonal(S, np.diag(M))
        return S

    # ---------- B0 summary
    def s_b0():
        if not len(b0):
            raise NoData('no B0 rows yet')
        seedlvl = b0.groupby(['arch', 'seed', 'scenario']).f1_weighted.mean().unstack()
        tab = seedlvl.groupby('arch').agg(['mean', 'std', 'count']).round(4)
        tab.to_csv(A / 'a_b0_by_arch.csv')
        print('\nB0 by architecture (mean / std / seeds):\n', tab.to_string())
        main = b0[b0.arch.isin(MAIN_ARCHS)]
        for name, d in [('main5', main), ('resnet50', b0[b0.arch == 'ResNet50']), ('all6', b0)]:
            if not len(d):
                continue
            ind = d[d.scenario == 'IN-DOMAIN'].f1_weighted; crs = d[d.scenario != 'IN-DOMAIN'].f1_weighted
            cond = d.groupby(['arch', 'train_hazard', 'test_hazard', 'scenario']).f1_weighted.mean().reset_index()
            ci, cc = cond[cond.scenario == 'IN-DOMAIN'].f1_weighted, cond[cond.scenario != 'IN-DOMAIN'].f1_weighted
            sp = np.sqrt(((len(ci) - 1) * ci.var() + (len(cc) - 1) * cc.var()) / max(len(ci) + len(cc) - 2, 1))
            K[f'b0_{name}'] = {'in_domain_mean': round(ind.mean(), 4), 'cross_mean': round(crs.mean(), 4),
                               'gap': round(ind.mean() - crs.mean(), 4), 'cohens_d_conditions': round((ci.mean() - cc.mean()) / sp, 3),
                               'n_runs': int(d.groupby(['arch', 'seed', 'train_hazard']).ngroups),
                               'seeds': sorted(d.seed.unique().tolist()), 'archs': sorted(d.arch.unique().tolist())}
        for a in sorted(b0.arch.unique()):
            M = b0[b0.arch == a].pivot_table(index='train_hazard', columns='test_hazard', values='f1_weighted', aggfunc='mean')
            M.round(4).to_csv(A / f'a_matrix_{a}.csv')

    # ---------- HSM, CHTI, bootstrap CIs
    def s_hsm_chti():
        load_preds()
        seeds = sorted({k[2] for k in ctx['P']})
        archs = [a for a in MAIN_ARCHS if all(complete(a, sd) for sd in seeds)]
        if not archs:
            archs = [a for a in MAIN_ARCHS if any(complete(a, sd) for sd in seeds)]
            seeds = [sd for sd in seeds if all(complete(a, sd) for a in archs)]
        Fb = mats(archs, seeds)
        if np.isnan(Fb).any():
            raise NoData('transfer matrix incomplete')
        ctx.update(archs=archs, seeds=seeds, Fb=Fb)
        pd.DataFrame(Fb, index=H, columns=H).round(4).to_csv(A / 'a_matrix_Fbar.csv')
        S, C = hsm_of(Fb), chti_of(Fb)
        rng = np.random.RandomState(0)
        ui = {t: np.unique(ctx['img'][t], return_inverse=True) for t in H}
        Cb, Sb = [], []
        for _ in range(BOOT_REPS):
            idx = {}
            for t in H:
                u, inv = ui[t]
                pick = rng.randint(0, len(u), len(u))
                cnt = np.bincount(pick, minlength=len(u))
                idx[t] = np.repeat(np.arange(len(inv)), cnt[inv])
            Mb = mats(archs, seeds, idx)
            Cb.append(chti_of(Mb)); Sb.append(hsm_of(Mb))
        Cb, Sb = np.array(Cb), np.array(Sb)
        per_seed = np.array([chti_of(mats(archs, [s])) for s in seeds])
        ct = pd.DataFrame({'hazard': H, 'chti': C.round(4),
                           'ci_low': np.nanpercentile(Cb, 2.5, 0).round(4), 'ci_high': np.nanpercentile(Cb, 97.5, 0).round(4),
                           'seed_min': per_seed.min(0).round(4), 'seed_max': per_seed.max(0).round(4),
                           'in_domain': np.diag(Fb).round(4),
                           'mean_out': [round(np.mean([Fb[i, j] for j in range(nH) if j != i]), 4) for i in range(nH)],
                           'mean_in': [round(np.mean([Fb[j, i] for j in range(nH) if j != i]), 4) for i in range(nH)],
                           'rank_chti': (-C).argsort().argsort() + 1})
        ct.to_csv(A / 'a_chti.csv', index=False)
        pd.DataFrame(S, index=H, columns=H).round(4).to_csv(A / 'a_hsm.csv')
        pd.DataFrame(np.nanpercentile(Sb, 2.5, 0), index=H, columns=H).round(4).to_csv(A / 'a_hsm_ci_low.csv')
        pd.DataFrame(np.nanpercentile(Sb, 97.5, 0), index=H, columns=H).round(4).to_csv(A / 'a_hsm_ci_high.csv')
        print('\nCHTI (Fbar over', archs, 'seeds', seeds, '):\n', ct.to_string(index=False))
        K['chti'] = dict(zip(H, C.round(4).tolist()))
        K['hardest_source_Fbar'] = H[int(np.argmin(ct.mean_out))]
        K['hardest_target_Fbar'] = H[int(np.argmin(ct.mean_in))]
        hard = []
        for a in sorted({k[0] for k in ctx['P']}):
            for sd in seeds:
                if not complete(a, sd):
                    continue
                M = mats([a], [sd])
                mo = [np.mean([M[i, j] for j in range(nH) if j != i]) for i in range(nH)]
                mi = [np.mean([M[j, i] for j in range(nH) if j != i]) for i in range(nH)]
                hard.append({'arch': a, 'seed': sd, 'hardest_source': H[int(np.argmin(mo))],
                             'hardest_target': H[int(np.argmin(mi))], 'easiest_target': H[int(np.argmax(mi))]})
        hd = pd.DataFrame(hard)
        hd.to_csv(A / 'a_hardest_by_arch_seed.csv', index=False)
        K['hardest_target_counts'] = dict(Counter(hd.hardest_target))
        K['hardest_source_counts'] = dict(Counter(hd.hardest_source))

    # ---------- CHTI validation (old LOO-hazard; new leave-one-architecture-out on held-out test images)
    def s_chti_valid():
        Fb, archs, seeds = ctx['Fb'], ctx['archs'], ctx['seeds']
        yt, yp = [], []
        for k in range(nH):
            rest = [i for i in range(nH) if i != k]
            sub = Fb[np.ix_(rest, rest)]
            c6 = chti_of(sub)
            m6 = np.array([np.mean([sub[i, j] for j in range(len(rest)) if j != i]) for i in range(len(rest))])
            b1_, b0_ = np.polyfit(c6, m6, 1)
            crs = np.mean([Fb[k, j] for j in rest])
            yp.append(b1_ * (crs / Fb[k, k]) + b0_); yt.append(crs)
        yt, yp = np.array(yt), np.array(yp)
        pd.DataFrame({'held_out': H, 'realised_mean_transfer': yt.round(4), 'predicted': yp.round(4)}) \
          .to_csv(A / 'a_chti_loo_hazard.csv', index=False)          # Fig. 6 scatter
        out = {'loo_hazard': {'r2': round(1 - ((yt - yp) ** 2).sum() / ((yt - yt.mean()) ** 2).sum(), 4),
                              'spearman': round(stats.spearmanr(yt, yp)[0], 4),
                              'kendall': round(stats.kendalltau(yt, yp)[0], 4),
                              'note': 'old analysis, recomputed from B0 without new training; target and predictor share the same transfers'}}
        rng = np.random.RandomState(1)
        res = []
        if len(archs) >= 2:
            for rep in range(SPLIT_REPS):
                ia, ib = {}, {}
                for t in H:
                    u, inv = np.unique(ctx['img'][t], return_inverse=True)
                    half = rng.permutation(len(u))[: len(u) // 2]
                    mask = np.isin(inv, half)
                    ia[t], ib[t] = np.where(mask)[0], np.where(~mask)[0]
                for a in archs:
                    Ma = mats([x for x in archs if x != a], seeds, ia)
                    Mb = mats([a], seeds, ib)
                    c = chti_of(Ma)
                    real = np.array([np.mean([Mb[i, j] for j in range(nH) if j != i]) for i in range(nH)])
                    raw = np.array([np.mean([Ma[i, j] for j in range(nH) if j != i]) for i in range(nH)])
                    res.append({'rep': rep, 'held_arch': a,
                                'spearman_chti': stats.spearmanr(c, real)[0], 'kendall_chti': stats.kendalltau(c, real)[0],
                                'spearman_raw_mean_out': stats.spearmanr(raw, real)[0],
                                'spearman_in_domain_only': stats.spearmanr(np.diag(Ma), real)[0]})
            rd = pd.DataFrame(res)
            rd.to_csv(A / 'a_chti_validation_splits.csv', index=False)
            out['leave_one_arch_out_split_half'] = {k: round(float(rd[k].mean()), 4) for k in
                                                    ['spearman_chti', 'kendall_chti', 'spearman_raw_mean_out', 'spearman_in_domain_only']}
            out['leave_one_arch_out_split_half']['note'] = ('CHTI from 4 architectures on one half of the test images; '
                                                            'realised mean outgoing F1 of the held-out architecture on the other half')
        json.dump(out, open(A / 'a_chti_validation.json', 'w'), indent=1)
        K['chti_validation'] = out
        print('\nCHTI validation:', json.dumps(out, indent=1))

    # ---------- HSM reliability and directional asymmetry
    def s_asym():
        archs, seeds = ctx['archs'], ctx['seeds']
        raters = [(a, s) for a in archs for s in seeds if complete(a, s)]
        Ms = {r: mats([r[0]], [r[1]]) for r in raters}
        iu = np.triu_indices(nH, 1)
        rel = []
        rng = np.random.RandomState(2)
        if len(raters) >= 4:
            for _ in range(50):
                perm = rng.permutation(len(raters))
                g1, g2 = perm[: len(raters) // 2], perm[len(raters) // 2:]
                S1 = hsm_of(np.nanmean([Ms[raters[i]] for i in g1], 0))
                S2 = hsm_of(np.nanmean([Ms[raters[i]] for i in g2], 0))
                rel.append(stats.spearmanr(S1[iu], S2[iu])[0])
            K['hsm_split_half_spearman'] = round(float(np.mean(rel)), 4)
        rows = []
        for i, j in zip(*iu):
            d = np.array([Ms[r][i, j] - Ms[r][j, i] for r in raters])
            p = stats.wilcoxon(d)[1] if len(d) >= 5 and np.any(d != 0) else np.nan
            rows.append({'hazard_i': H[i], 'hazard_j': H[j], 'F_ij': round(ctx['Fb'][i, j], 4), 'F_ji': round(ctx['Fb'][j, i], 4),
                         'mean_diff': round(d.mean(), 4), 'sign_consistency': round(max((d > 0).mean(), (d < 0).mean()), 3),
                         'n_models': len(d), 'p_wilcoxon': p})
        ad = pd.DataFrame(rows)
        ad['p_bh'] = bh(ad.p_wilcoxon.fillna(1).values).round(4)
        ad.to_csv(A / 'a_directional_asymmetry.csv', index=False)
        K['asymmetric_pairs_bh05'] = int((ad.p_bh < 0.05).sum())
        K['n_pairs'] = int(len(ad))
        print(f'\nHSM split-half reliability: {K.get("hsm_split_half_spearman")}; '
              f'pairs with a reliable direction (BH 0.05): {K["asymmetric_pairs_bh05"]}/{len(ad)}')

    # ---------- Kendall's W
    def s_kendall():
        out = {}
        for name, archs in [('main5', ctx['archs']), ('resnet50', ['ResNet50']),
                            ('all6', sorted({k[0] for k in ctx['P']}))]:
            raters = [(a, s) for a in archs for s in ctx['seeds'] if complete(a, s)]
            if len(raters) < 2:
                continue
            tgt, src = [], []
            for a, s in raters:
                M = mats([a], [s])
                tgt.append([np.mean([M[j, i] for j in range(nH) if j != i]) for i in range(nH)])
                src.append([np.mean([M[i, j] for j in range(nH) if j != i]) for i in range(nH)])
            out[name] = {'raters': len(raters), 'W_target_difficulty': round(kendall_w(tgt), 4),
                         'W_source_transferability': round(kendall_w(src), 4)}
        K['kendall_w'] = out
        print('\nKendall W:', out)

    # ---------- dependence-aware statistics
    def s_stats():
        import statsmodels.formula.api as smf
        d = b0[b0.arch.isin(ctx['archs'])].copy()
        d['cross'] = (d.scenario != 'IN-DOMAIN').astype(int)
        rows = []
        cond = d.groupby(['arch', 'train_hazard', 'test_hazard', 'cross']).f1_weighted.mean().reset_index()
        u = stats.mannwhitneyu(cond[cond.cross == 0].f1_weighted, cond[cond.cross == 1].f1_weighted, alternative='two-sided')
        rows.append({'analysis': 'Mann-Whitney on seed-averaged conditions (treats conditions as independent)',
                     'n_units': len(cond), 'statistic': u.statistic, 'p_value': u.pvalue,
                     'effect': cond[cond.cross == 0].f1_weighted.mean() - cond[cond.cross == 1].f1_weighted.mean()})
        a_ = cond[cond.cross == 0].set_index(['arch', 'train_hazard']).f1_weighted
        b_ = cond[cond.cross == 1].groupby(['arch', 'train_hazard']).f1_weighted.mean()
        pr = pd.concat([a_, b_], axis=1, keys=['ind', 'cross']).dropna()
        for label, g in [('architecture x source hazard', pr), ('source hazard', pr.groupby(level=1).mean()),
                         ('architecture', pr.groupby(level=0).mean())]:
            if len(g) < 2:
                continue
            w = stats.wilcoxon(g['ind'], g['cross'])
            rows.append({'analysis': f'Wilcoxon signed-rank, unit = {label}', 'n_units': len(g),
                         'units_with_drop': int((g['ind'] > g['cross']).sum()), 'statistic': w.statistic,
                         'p_value': w.pvalue, 'effect': (g['ind'] - g['cross']).mean(),
                         'min_drop': (g['ind'] - g['cross']).min()})
        d['one'] = 1
        vc = {'arch': '0 + C(arch)', 'src': '0 + C(train_hazard)', 'tgt': '0 + C(test_hazard)', 'seed': '0 + C(seed)'}
        if d.arch.nunique() < 2:
            vc.pop('arch')
        if d.seed.nunique() < 2:
            vc.pop('seed')
        fit = smf.mixedlm('f1_weighted ~ cross', d, groups='one', re_formula='0', vc_formula=vc).fit(reml=True, method='lbfgs')
        ci = fit.conf_int().loc['cross'].tolist()
        rows.append({'analysis': 'Linear mixed model, crossed random intercepts (' + ', '.join(vc) + '), seed-level rows',
                     'n_units': len(d), 'statistic': fit.params['cross'] / fit.bse['cross'], 'p_value': fit.pvalues['cross'],
                     'effect': fit.params['cross'], 'ci_low': ci[0], 'ci_high': ci[1]})
        rng = np.random.default_rng(0)
        for col, lab_ in [('train_hazard', 'source'), ('test_hazard', 'target')]:
            hz = d[col].unique()
            groups = {h: d[d[col] == h] for h in hz}
            boot = []
            for _ in range(BOOT_REPS):
                s = pd.concat([groups[h] for h in rng.choice(hz, len(hz), replace=True)])
                boot.append(s[s.cross == 0].f1_weighted.mean() - s[s.cross == 1].f1_weighted.mean())
            boot = np.array(boot)
            rows.append({'analysis': f'Cluster bootstrap over {lab_} hazards ({BOOT_REPS} resamples)', 'n_units': len(hz),
                         'p_value': float((boot <= 0).mean()), 'effect': float(boot.mean()),
                         'ci_low': float(np.percentile(boot, 2.5)), 'ci_high': float(np.percentile(boot, 97.5))})
        st = pd.DataFrame(rows)
        st.to_csv(A / 'a_stats_dependence.csv', index=False)
        K['stats'] = st[['analysis', 'n_units', 'p_value', 'effect']].round(6).to_dict('records')
        print('\n', st.round(5).to_string(index=False))

    # ---------- per-class recall and confusion
    def s_perclass():
        d = b0.copy()
        cols = [f'recall_{c}' for c in DAMAGE_CLASSES]
        pc = d.groupby(['arch', 'scenario', 'seed'])[cols].mean().groupby(['arch', 'scenario']).agg(['mean', 'std']).round(4)
        pc.to_csv(A / 'a_perclass_recall.csv')
        cmc = [f'cm_{i}{j}' for i in range(4) for j in range(4)]
        cm = d[d.arch == 'ResNet50'].groupby('scenario')[cmc].sum()
        cm.to_csv(A / 'a_confusion_resnet50.csv')
        # Table 2: per-class precision / recall / F1 per condition, then averaged over pairs and seeds
        prf = []
        for _, r in d.iterrows():
            C = np.array([[r[f'cm_{i}{j}'] for j in range(4)] for i in range(4)], float)
            tp, sup, pcol = np.diag(C), C.sum(1), C.sum(0)
            pr_ = np.divide(tp, pcol, out=np.zeros(4), where=pcol > 0)
            rc_ = np.divide(tp, sup, out=np.zeros(4), where=sup > 0)
            f_ = np.divide(2 * pr_ * rc_, pr_ + rc_, out=np.zeros(4), where=(pr_ + rc_) > 0)
            for c in range(4):
                prf.append({'arch': r['arch'], 'seed': r['seed'], 'scenario': r['scenario'], 'class': DAMAGE_CLASSES[c],
                            'precision': pr_[c], 'recall': rc_[c], 'f1': f_[c]})
        prf = pd.DataFrame(prf)
        out = []
        for name, sub in [('ResNet50', prf[prf.arch == 'ResNet50']), ('main5', prf[prf.arch.isin(MAIN_ARCHS)])]:
            if not len(sub):
                continue
            t = sub.groupby(['seed', 'scenario', 'class'])[['precision', 'recall', 'f1']].mean() \
                   .groupby(['scenario', 'class']).agg(['mean', 'std']).round(4)
            t.to_csv(A / f'a_table2_perclass_prf_{name}.csv')
            out.append(name)
            # Fig. 3: row-normalised confusion pooled over every hazard pair and seed
            rows_cm = d[d.arch == 'ResNet50'] if name == 'ResNet50' else d[d.arch.isin(MAIN_ARCHS)]
            for sc, g in rows_cm.groupby('scenario'):
                C = np.array([[g[f'cm_{i}{j}'].sum() for j in range(4)] for i in range(4)], float)
                C = C / np.maximum(C.sum(1, keepdims=True), 1)
                pd.DataFrame(C.round(4), index=DAMAGE_CLASSES, columns=DAMAGE_CLASSES) \
                  .to_csv(A / f'a_confusion_rownorm_{name}_{"in" if sc == "IN-DOMAIN" else "cross"}.csv')
        if 'ResNet50' in out:
            print('\nTable 2, ResNet50 per-class P/R/F1:\n',
                  pd.read_csv(A / 'a_table2_perclass_prf_ResNet50.csv', header=[0, 1], index_col=[0, 1]).to_string())
        print('\nper-class recall (ResNet50):\n', pc.loc['ResNet50'].to_string() if 'ResNet50' in pc.index.get_level_values(0) else pc.to_string())

    # ---------- building level vs image level (ResNet50) and chance level
    def s_levels():
        P, lab, img = ctx['P'], ctx['lab'], ctx['img']
        rows = []
        for (a, s, sd), pr in P.items():
            if a != 'ResNet50':
                continue
            for t in H:
                y, p = lab[t], pr[t]
                per = [wf1(y[img[t] == u], p[img[t] == u]) for u in np.unique(img[t])]
                rows.append({'seed': sd, 'source': s, 'target': t, 'scenario': 'IN-DOMAIN' if s == t else 'CROSS-DOMAIN',
                             'building_level_f1': wf1(y, p), 'image_level_f1': float(np.mean(per)), 'n_images': len(per)})
        lv = pd.DataFrame(rows)
        lv.to_csv(A / 'a_levels_resnet50_rows.csv', index=False)
        tab = lv.groupby(['seed', 'scenario'])[['building_level_f1', 'image_level_f1']].mean().groupby('scenario').agg(['mean', 'std']).round(4)
        tab.to_csv(A / 'a_levels_resnet50.csv')
        K['levels_resnet50'] = lv.groupby('scenario')[['building_level_f1', 'image_level_f1']].mean().round(4).to_dict()
        ch = {t: round(float((np.bincount(lab[t], minlength=4) / len(lab[t])) ** 2 @ np.ones(4)), 4) for t in H}
        K['chance_weighted_f1_prior_matched'] = ch
        K['test_patches_per_hazard'] = {t: int(len(lab[t])) for t in H}
        print('\nbuilding vs image level (ResNet50):\n', tab.to_string())

    # ---------- block tables
    def table(tag, by, val='f1_weighted'):
        d = pd.DataFrame(load_rows(tag))
        if not len(d):
            raise NoData(f'no rows for {tag} yet')
        seedmean = d.groupby(by + ['seed'])[val].mean().reset_index()
        return d, seedmean

    def s_b4():
        d, _ = table('b4_remedies', ['method', 'held_out'])
        t = d.pivot_table(index='held_out', columns='method', values='f1_weighted', aggfunc='mean').round(4)
        t.loc['MEAN'] = t.mean()
        sd = d.groupby(['method', 'seed']).f1_weighted.mean().groupby('method').std().round(4)
        t.loc['SD over seeds'] = sd
        t.to_csv(A / 'a_b4_table3.csv')
        print('\nB4 (Table 3):\n', t.to_string())
        K['b4_mean'] = t.loc['MEAN'].to_dict()
        sm = d.groupby(['method', 'held_out']).f1_weighted.mean().unstack(0)
        six = [m for m in ['pooling_six', 'dann_six', 'coral_six'] if m in sm]
        tests = {}
        if len(six) == 3 and len(sm.dropna()) >= 3:
            tests['friedman_six_source_methods_p'] = float(stats.friedmanchisquare(*[sm[m].dropna() for m in six])[1])
        pair = d.pivot_table(index=['held_out', 'seed'], columns='method', values='f1_weighted')
        for a_, b_ in [('pooling_six', 'naive_single'), ('dann_six', 'pooling_six'), ('coral_six', 'pooling_six'),
                       ('dann_single', 'naive_single'), ('coral_single', 'naive_single')]:
            if a_ in pair and b_ in pair:
                x = pair[[a_, b_]].dropna()
                if len(x) >= 5 and np.any(x[a_] != x[b_]):
                    tests[f'{a_}_vs_{b_}'] = {'mean_diff': round(float((x[a_] - x[b_]).mean()), 4),
                                              'wins': f'{int((x[a_] > x[b_]).sum())}/{len(x)}',
                                              'p_wilcoxon': float(stats.wilcoxon(x[a_], x[b_])[1]), 'n_pairs': len(x)}
        K['b4_tests'] = tests
        if 'pooling_six' in sm:
            K['b4_hardest_target_pooling'] = sm['pooling_six'].idxmin()
        K['b4_hardest_target_by_method'] = {m: sm[m].idxmin() for m in sm.columns if sm[m].notna().any()}

    def s_b1():
        d, _ = table('b1_matched_volume', ['arm', 'held_out'])
        t = d.pivot_table(index='held_out', columns='arm', values='f1_weighted', aggfunc='mean')
        t['spread_minus_single'] = t['spread'] - t['single']
        sdv = d.pivot_table(index=['held_out', 'seed'], columns='arm', values='f1_weighted')
        sdv['diff'] = sdv['spread'] - sdv['single']
        t['diff_sd_over_seeds'] = sdv.groupby(level=0)['diff'].std()
        t['spread_wins_seeds'] = sdv.groupby(level=0)['diff'].apply(lambda s: f'{int((s > 0).sum())}/{len(s)}')
        t.round(4).to_csv(A / 'a_b1_matched_volume.csv')
        eq = bool((d.pivot_table(index=['held_out', 'seed'], columns='arm', values='n_train').eval('spread == single')).all())
        K['b1'] = {'mean_diff': round(float(t.spread_minus_single.mean()), 4), 'n_train_equal': eq,
                   'per_target_diff': t.spread_minus_single.round(4).to_dict()}
        x = sdv.dropna()
        if len(x) >= 5:
            K['b1']['p_wilcoxon_target_x_seed'] = float(stats.wilcoxon(x['spread'], x['single'])[1])
        print('\nB1:\n', t.round(4).to_string())

    def s_b2():
        d, _ = table('b2_fewshot', ['held_out', 'shots', 'mode'])
        out = {}
        for md in ('full', 'head'):
            x = d[d['mode'].isin(['none', md])]
            t = x.pivot_table(index='held_out', columns='shots', values='f1_weighted', aggfunc='mean').round(4)
            t.loc['MEAN'] = t.mean()
            t.to_csv(A / f'a_b2_fewshot_{md}.csv')
            out[md] = t.loc['MEAN'].round(4).to_dict()
            print(f'\nB2 few-shot ({md}):\n', t.to_string())
        K['b2_mean'] = out

    def s_b5():
        d, _ = table('b5_dinov2', ['mode', 'held_out'])
        t = d.pivot_table(index='held_out', columns='mode', values='f1_weighted', aggfunc='mean')
        b4 = pd.DataFrame(load_rows('b4_remedies'))
        if len(b4):
            t['pooling_six_resnet50'] = b4[b4.method == 'pooling_six'].groupby('held_out').f1_weighted.mean()
        t.loc['MEAN'] = t.mean()
        t.round(4).to_csv(A / 'a_b5_dinov2.csv')
        K['b5_mean'] = t.loc['MEAN'].round(4).to_dict()
        K['b5_hardest_target'] = {c: t.drop('MEAN')[c].idxmin() for c in t.columns if t.drop('MEAN')[c].notna().any()}
        print('\nB5:\n', t.round(4).to_string())

    def s_b5b():
        d = pd.DataFrame(load_rows('b5b_dinov2_single'))
        if not len(d):
            raise NoData('no rows for b5b_dinov2_single yet')
        src = b5b_jobs()[-1][1]
        x = d[d.train_hazard == src]
        t = x.groupby(['mode', 'seed', 'scenario'])[['f1_weighted', 'f1_macro']].mean() \
             .groupby(['mode', 'scenario']).agg(['mean', 'std']).round(4)
        t.to_csv(A / 'a_table4_dinov2_depth.csv')                     # Table 4
        print(f'\nTable 4, DINOv2 trained on {src}:\n', t.to_string())
        K['b5b_depth'] = x.groupby(['mode', 'scenario']).f1_weighted.mean().round(4).unstack().to_dict()
        fr = d[d['mode'] == 'frozen']
        M = fr.pivot_table(index='train_hazard', columns='test_hazard', values='f1_weighted', aggfunc='mean')
        M.round(4).to_csv(A / 'a_matrix_DINOv2_frozen.csv')
        if M.shape == (nH, nH):
            Mv = M.loc[H, H].values
            out_d = np.array([np.mean([Mv[i, j] for j in range(nH) if j != i]) for i in range(nH)])
            in_d = np.array([np.mean([Mv[j, i] for j in range(nH) if j != i]) for i in range(nH)])
            r = {'source_ranking_dinov2_frozen': [H[i] for i in np.argsort(-out_d)],
                 'hardest_target_dinov2_frozen': H[int(np.argmin(in_d))],
                 'chti_dinov2_frozen': dict(zip(H, chti_of(Mv).round(4).tolist()))}
            if 'Fb' in ctx:
                out_i = [np.mean([ctx['Fb'][i, j] for j in range(nH) if j != i]) for i in range(nH)]
                r['spearman_source_rank_vs_imagenet'] = round(float(stats.spearmanr(out_d, out_i)[0]), 4)
                r['spearman_chti_vs_imagenet'] = round(float(stats.spearmanr(chti_of(Mv), chti_of(ctx['Fb']))[0]), 4)
            K['b5b_frozen_matrix'] = r
            print('DINOv2 frozen source ranking:', r)

    def s_b6():
        d, _ = table('b6_hidr', ['mode', 'held_out'])
        t = d.pivot_table(index='held_out', columns='mode', values='f1_weighted', aggfunc='mean')
        b4 = pd.DataFrame(load_rows('b4_remedies'))
        if len(b4):
            t['pooling_six'] = b4[b4.method == 'pooling_six'].groupby('held_out').f1_weighted.mean()
        t.loc['MEAN'] = t.mean()
        t.round(4).to_csv(A / 'a_b6_hidr.csv')
        K['b6_mean'] = t.loc['MEAN'].round(4).to_dict()
        pv = d.pivot_table(index=['held_out', 'seed'], columns='mode', values='f1_weighted')
        if {'full', 'base'} <= set(pv.columns):
            x = pv[['full', 'base']].dropna()
            K['b6_full_minus_base'] = round(float((x['full'] - x['base']).mean()), 4)
            if len(x) >= 5 and np.any(x['full'] != x['base']):
                K['b6_p_wilcoxon'] = float(stats.wilcoxon(x['full'], x['base'])[1])
        print('\nB6 HIDR:\n', t.round(4).to_string())

    def s_b3():
        d = pd.DataFrame(load_rows('b3_splits'))
        if not len(d):
            raise NoData('no B3 rows yet')
        d = d[d.skipped == False]
        t = d.pivot_table(index='hazard', columns='mode', values='f1_weighted', aggfunc='mean')
        t2 = d.pivot_table(index='hazard', columns='mode', values='cross_hazard_mean_f1', aggfunc='mean').add_suffix('_cross')
        t = t.join(t2)
        t.loc['MEAN'] = t.mean()
        t.round(4).to_csv(A / 'a_b3_splits.csv')
        ev = d[d['mode'] == 'event'].groupby(['hazard', 'held_event']).f1_weighted.agg(['mean', 'std', 'count']).round(4)
        ev.to_csv(A / 'a_b3_per_event.csv')
        K['b3_mean'] = t.loc['MEAN'].round(4).to_dict()
        print('\nB3:\n', t.round(4).to_string())

    def s_b7():
        d = pd.DataFrame(load_rows('b7_end_to_end'))
        if not len(d):
            raise NoData('no B7 rows yet (xbd_e2e.zip uploaded?)')
        cols = ['loc_f1', 'loc_pixel_f1', 'e2e_f1_weighted', 'e2e_f1_macro', 'matched_f1_weighted',
                'oracle_f1_weighted', 'combined_score']
        t = d.groupby(['seed', 'scenario'])[cols].mean().groupby('scenario').agg(['mean', 'std']).round(4)
        t.to_csv(A / 'a_b7_end_to_end.csv')
        d.groupby(['target', 'scenario'])[cols].mean().round(4).to_csv(A / 'a_b7_by_target.csv')
        K['b7'] = d.groupby('scenario')[cols].mean().round(4).to_dict()
        print('\nB7 end-to-end:\n', t.to_string())
        c = pd.DataFrame(load_rows('b7_cam_footprint'))
        if len(c):
            ct = c.groupby(['seed', 'scenario'])[['cam_on_footprint', 'footprint_area', 'ratio']].mean() \
                  .groupby('scenario').agg(['mean', 'std']).round(4)
            ct.to_csv(A / 'a_b7_cam_footprint.csv')
            K['cam_footprint'] = c.groupby('scenario')[['cam_on_footprint', 'footprint_area', 'ratio']].mean().round(4).to_dict()
            pv = c.assign(cr=c.scenario != 'IN-DOMAIN').groupby(['seed', 'target', 'cr']).cam_on_footprint.mean().unstack()
            if pv.shape[1] == 2 and len(pv.dropna()) >= 5:
                x = pv.dropna()
                K['cam_footprint']['p_wilcoxon_target_x_seed'] = float(stats.wilcoxon(x[False], x[True])[1])
            print('\nGrad-CAM mass on the building footprint:\n', ct.to_string())

    def s_fig():
        p = RESULTS_DIR / 'fig_feature_geometry.csv'
        if not p.exists():
            raise NoData('no feature-geometry file yet')
        g = pd.read_csv(p)
        K['feature_geometry'] = g.drop(columns=['seed', 'source', 'n']).mean().round(4).to_dict()

    def s_quickfigs():
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        if 'Fb' in ctx:
            fig, ax = plt.subplots(figsize=(6.5, 5.5))
            im = ax.imshow(ctx['Fb'], vmin=0, vmax=1, cmap='viridis')
            ax.set_xticks(range(nH)); ax.set_xticklabels(H, rotation=45, ha='right')
            ax.set_yticks(range(nH)); ax.set_yticklabels(H)
            for i in range(nH):
                for j in range(nH):
                    ax.text(j, i, f'{ctx["Fb"][i, j]:.2f}', ha='center', va='center', fontsize=8,
                            color='w' if ctx['Fb'][i, j] < 0.6 else 'k')
            ax.set_xlabel('test hazard'); ax.set_ylabel('train hazard'); plt.colorbar(im)
            ax.set_title('weighted F1, mean over architectures and seeds')
            plt.tight_layout(); plt.savefig(A / 'quick_matrix_Fbar.png', dpi=130); plt.close()
        p = A / 'a_b4_table3.csv'
        if p.exists():
            t = pd.read_csv(p, index_col=0).drop(['MEAN', 'SD over seeds'], errors='ignore')
            t.plot.bar(figsize=(10, 4)); plt.ylabel('weighted F1'); plt.tight_layout()
            plt.savefig(A / 'quick_b4.png', dpi=130); plt.close()
        p = A / 'a_b2_fewshot_full.csv'
        if p.exists():
            t = pd.read_csv(p, index_col=0)
            t.T.plot(marker='o', figsize=(7, 4)); plt.xlabel('labelled target patches per class'); plt.ylabel('weighted F1')
            plt.tight_layout(); plt.savefig(A / 'quick_fewshot.png', dpi=130); plt.close()

    for name, fn in [('B0', s_b0), ('HSM/CHTI', s_hsm_chti), ('CHTI validation', s_chti_valid),
                     ('asymmetry', s_asym), ('Kendall W', s_kendall), ('statistics', s_stats),
                     ('per-class', s_perclass), ('levels', s_levels), ('B4', s_b4), ('B1', s_b1),
                     ('B2', s_b2), ('B5', s_b5), ('B5b', s_b5b), ('B6', s_b6), ('B3', s_b3), ('B7', s_b7), ('FIG', s_fig),
                     ('quick figures', s_quickfigs)]:
        if name == 'levels' and 'P' not in ctx:
            report.append(f'[analysis] section {name} skipped (needs B0 predictions)')
            continue
        if name in ('CHTI validation', 'asymmetry', 'Kendall W', 'statistics') and 'Fb' not in ctx:
            report.append(f'[analysis] section {name} skipped (needs a complete B0 transfer matrix)')
            continue
        _sec(name, fn, report)
    K['_report'] = report
    K['_code_version'] = CODE_VERSION
    K['_time'] = time.strftime('%Y-%m-%d %H:%M')
    json.dump(K, open(A / 'key_numbers.json', 'w'), indent=1, default=str)
    print('\n'.join(report) if report else '[analysis] every section ran')
    print(f'Analysis written to {A}')


# ═══════════════════════════════════════════════════════════════
# [PAPER] EVERY FIGURE AND TABLE OF THE MANUSCRIPT + REVIEWER MAP
# ═══════════════════════════════════════════════════════════════
def _pm(x, sd=None, d=3):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return '--'
    if sd is None or (isinstance(sd, float) and np.isnan(sd)):
        return f'{x:.{d}f}'
    return f'{x:.{d}f} $\\pm$ {sd:.{d}f}'


def _seed_ms(df, val='f1_weighted'):
    """mean over everything within a seed, then mean and sd across seeds."""
    s = df.groupby('seed')[val].mean()
    return float(s.mean()), (float(s.std(ddof=1)) if len(s) > 1 else float('nan'))


def paper_outputs():
    banner('[PAPER] every figure and table of the manuscript, and the reviewer map')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    A = RESULTS_DIR / 'analysis'
    P = RESULTS_DIR / 'paper_figures'
    P.mkdir(parents=True, exist_ok=True)
    H, nH = HAZARDS, len(HAZARDS)
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                         'savefig.dpi': 300, 'savefig.bbox': 'tight'})
    C_IN, C_CR, C3 = '#2b6cb0', '#dd6b20', ['#2b6cb0', '#38a169', '#dd6b20', '#805ad5', '#d53f8c', '#718096']
    report = []
    K = json.load(open(A / 'key_numbers.json')) if (A / 'key_numbers.json').exists() else {}
    b0 = pd.DataFrame(load_rows('b0_benchmark'))

    def need(p):
        if not Path(p).exists():
            raise NoData(f'{Path(p).name} not there yet')
        return p

    def rows(tag):
        d = pd.DataFrame(load_rows(tag))
        if not len(d):
            raise NoData(f'no rows for {tag} yet')
        return d

    def save(fig, name):
        fig.savefig(P / name)
        plt.close(fig)

    def heat(M, name, title, xl='test hazard', yl='train hazard'):
        fig, ax = plt.subplots(figsize=(6.0, 5.0))
        im = ax.imshow(M, vmin=0, vmax=1, cmap='viridis')
        ax.set_xticks(range(nH)); ax.set_xticklabels(H, rotation=40, ha='right')
        ax.set_yticks(range(nH)); ax.set_yticklabels(H)
        for i in range(nH):
            for j in range(nH):
                ax.text(j, i, f'{M[i, j]:.2f}', ha='center', va='center', fontsize=8,
                        color='w' if M[i, j] < 0.6 else 'k', fontweight='bold' if i == j else None)
        ax.set_xlabel(xl); ax.set_ylabel(yl); ax.set_title(title)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label='weighted F1')
        save(fig, name)

    # ---------------- main paper figures
    def fig1():
        M = pd.read_csv(need(A / 'a_matrix_Fbar.csv'), index_col=0).loc[H, H].values
        heat(M, 'fig1_cross_hazard_heatmap.png', 'Directional transfer, mean over 5 backbones x 3 seeds')

    def fig_conf():
        fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0))
        for ax, sc, ttl in zip(axes, ['in', 'cross'], ['In-domain', 'Cross-hazard']):
            C = pd.read_csv(need(A / f'a_confusion_rownorm_ResNet50_{sc}.csv'), index_col=0).values
            ax.imshow(C, vmin=0, vmax=1, cmap='Blues')
            for i in range(4):
                for j in range(4):
                    ax.text(j, i, f'{C[i, j]:.2f}', ha='center', va='center', fontsize=8, color='w' if C[i, j] > 0.55 else 'k')
            ax.set_xticks(range(4)); ax.set_xticklabels(DAMAGE_CLASSES, rotation=30, ha='right')
            ax.set_yticks(range(4)); ax.set_yticklabels(DAMAGE_CLASSES)
            ax.set_xlabel('predicted'); ax.set_ylabel('true'); ax.set_title(f'{ttl} (ResNet50, all pairs, all seeds)')
        save(fig, 'fig_perclass_confusion.png')

    def fig_hsm():
        S = pd.read_csv(need(A / 'a_hsm.csv'), index_col=0).loc[H, H].values
        heat(S, 'fig4_hazard_similarity_matrix.png', 'Hazard Similarity Matrix', xl='hazard', yl='hazard')

    def fig_chti():
        ct = pd.read_csv(need(A / 'a_chti.csv')).sort_values('chti', ascending=False)
        fig, ax = plt.subplots(figsize=(6.0, 3.4))
        err = np.vstack([ct.chti - ct.ci_low, ct.ci_high - ct.chti]).clip(min=0)
        ax.bar(ct.hazard, ct.chti, color=C_IN, yerr=err, capsize=3)
        ax.set_ylabel('CHTI'); ax.set_title('Cross-Hazard Transferability Index (95% image-bootstrap CI)')
        plt.setp(ax.get_xticklabels(), rotation=30, ha='right')
        save(fig, 'fig5_chti.png')

    def fig_loo():
        d = pd.read_csv(need(A / 'a_chti_loo_hazard.csv'))
        v = K.get('chti_validation', {})
        fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.8))
        ax = axes[0]
        ax.scatter(d.predicted, d.realised_mean_transfer, color=C_IN)
        for _, r in d.iterrows():
            ax.annotate(r.held_out, (r.predicted, r.realised_mean_transfer), fontsize=7, xytext=(3, 3), textcoords='offset points')
        lo = float(min(d.predicted.min(), d.realised_mean_transfer.min())); hi = float(max(d.predicted.max(), d.realised_mean_transfer.max()))
        ax.plot([lo, hi], [lo, hi], 'k--', lw=0.8)
        lh = v.get('loo_hazard', {})
        ax.set_title(f"Leave-one-hazard-out: R2={lh.get('r2', float('nan')):.2f}, rho={lh.get('spearman', float('nan')):.2f}")
        ax.set_xlabel('predicted mean transfer'); ax.set_ylabel('realised mean transfer')
        ax = axes[1]
        sp = A / 'a_chti_validation_splits.csv'
        if sp.exists():
            s = pd.read_csv(sp)
            cols = ['spearman_chti', 'spearman_raw_mean_out', 'spearman_in_domain_only']
            ax.boxplot([s[c].dropna() for c in cols])
            ax.set_xticks([1, 2, 3]); ax.set_xticklabels(['CHTI', 'raw mean\ntransfer', 'in-domain\nonly'])
            ax.axhline(0, color='k', lw=0.6)
            ax.set_ylabel('Spearman with held-out architecture')
            ax.set_title('Held-out architecture, held-out test images')
        else:
            ax.axis('off')
        save(fig, 'fig15_chti_predictive.png')

    def fig_gradcam():
        shutil.copy(need(RESULTS_DIR / 'figures' / 'fig_gradcam_in_vs_cross.png'), P / 'fig18_gradcam_hazard_patterns.png')

    def fig_event():
        d = rows('b3_splits')
        d = d[d.skipped == False]
        img = d[d['mode'] == 'image'].groupby('hazard').f1_weighted.mean()
        ev = d[d['mode'] == 'event'].groupby('hazard').f1_weighted.mean()
        rnd = d[d['mode'] == 'random'].groupby('hazard').f1_weighted.mean()
        cr = d[d['mode'] == 'image'].groupby('hazard').cross_hazard_mean_f1.mean()
        x = np.arange(nH); w = 0.2
        fig, ax = plt.subplots(figsize=(8.0, 3.6))
        for k, (ser, lab, c) in enumerate([(rnd, 'random patch split', '#a0aec0'), (img, 'image held out', C_IN),
                                           (ev, 'event held out', '#38a169'), (cr, 'other hazards', C_CR)]):
            ax.bar(x + (k - 1.5) * w, [ser.get(h, np.nan) for h in H], w, label=lab, color=c)
        ax.set_xticks(x); ax.set_xticklabels(H, rotation=30, ha='right'); ax.set_ylabel('weighted F1')
        ax.set_title('Within-hazard splits versus changing the hazard (earthquake has one event)')
        ax.legend(fontsize=7, ncol=4, loc='upper center', bbox_to_anchor=(0.5, -0.28))
        save(fig, 'fig21_event_holdout.png')

    def fig_levels():
        lv = pd.read_csv(need(A / 'a_levels_resnet50_rows.csv'))
        g = lv.groupby(['seed', 'scenario'])[['building_level_f1', 'image_level_f1']].mean()
        m, s = g.groupby('scenario').mean(), g.groupby('scenario').std()
        fig, ax = plt.subplots(figsize=(5.2, 3.4))
        x = np.arange(2); w = 0.35
        for k, (sc, c, lab) in enumerate([('IN-DOMAIN', C_IN, 'in-domain'), ('CROSS-DOMAIN', C_CR, 'cross-hazard')]):
            ax.bar(x + (k - 0.5) * w, m.loc[sc].values, w, yerr=s.loc[sc].values if s.notna().values.all() else None,
                   capsize=3, color=c, label=lab)
        ax.set_xticks(x); ax.set_xticklabels(['building level', 'image level']); ax.set_ylabel('weighted F1')
        ax.legend(); ax.set_title('ResNet50, mean over pairs, sd over seeds')
        save(fig, 'fig_image_building_level.png')

    def fig_dann():
        d = rows('b4_remedies')
        fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.6), sharey=True)
        for ax, meths, ttl in [(axes[0], ['naive_single', 'dann_single', 'coral_single'], 'Best single source'),
                               (axes[1], ['pooling_six', 'dann_six', 'coral_six'], 'Six sources, matched budget')]:
            x = np.arange(nH + 1); w = 0.27
            for k, mth in enumerate(meths):
                sub = d[d.method == mth]
                per = sub.groupby('held_out').f1_weighted.mean()
                vals = [per.get(h, np.nan) for h in H] + [per.mean()]
                ax.bar(x + (k - 1) * w, vals, w, label=mth.replace('_', ' '), color=C3[k])
            ax.set_xticks(x); ax.set_xticklabels(H + ['MEAN'], rotation=35, ha='right'); ax.set_title(ttl)
            ax.legend(fontsize=7)
        axes[0].set_ylabel('cross-hazard weighted F1')
        save(fig, 'fig_dann_vs_coral.png')

    # ---------------- supplementary figures
    def s_gap():
        if not len(b0):
            raise NoData('no B0 rows yet')
        c = b0[b0.arch.isin(MAIN_ARCHS)].groupby(['arch', 'train_hazard', 'test_hazard', 'scenario']).f1_weighted.mean().reset_index()
        fig, ax = plt.subplots(figsize=(4.6, 3.6))
        data = [c[c.scenario == 'IN-DOMAIN'].f1_weighted, c[c.scenario != 'IN-DOMAIN'].f1_weighted]
        bp = ax.boxplot(data, patch_artist=True, widths=0.5)
        ax.set_xticks([1, 2]); ax.set_xticklabels(['in-domain', 'cross-hazard'])
        for patch, col in zip(bp['boxes'], [C_IN, C_CR]):
            patch.set_facecolor(col); patch.set_alpha(0.6)
        for k, dd in enumerate(data):
            ax.scatter(np.random.RandomState(k).normal(k + 1, 0.05, len(dd)), dd, s=6, color='k', alpha=0.5)
        ax.set_ylabel('weighted F1')
        ax.set_title(f'in-domain {data[0].mean():.2f} vs cross-hazard {data[1].mean():.2f}')
        save(fig, 'fig2_domain_gap.png')

    def s_robust():
        if not len(b0):
            raise NoData('no B0 rows yet')
        g = b0.groupby(['arch', 'seed', 'scenario']).f1_weighted.mean().unstack()
        m, s = g.groupby('arch').mean(), g.groupby('arch').std()
        archs = [a for a in B0_ARCHS if a in m.index]
        x = np.arange(len(archs)); w = 0.38
        fig, ax = plt.subplots(figsize=(7.2, 3.4))
        for k, (sc, col, lab) in enumerate([('IN-DOMAIN', C_IN, 'in-domain'), ('CROSS-DOMAIN', C_CR, 'cross-hazard')]):
            if sc in m:
                ax.bar(x + (k - 0.5) * w, m.loc[archs, sc], w, yerr=s.loc[archs, sc].fillna(0), capsize=3, color=col, label=lab)
        ax.set_xticks(x); ax.set_xticklabels(archs, rotation=25, ha='right'); ax.set_ylabel('weighted F1'); ax.legend()
        ax.set_title('Every backbone loses about the same share (sd over 3 seeds)')
        save(fig, 'fig4_model_robustness.png')

    def s_pairs():
        M = pd.read_csv(need(A / 'a_matrix_Fbar.csv'), index_col=0).loc[H, H]
        pr = [(f'{i} -> {j}', M.loc[i, j]) for i in H for j in H if i != j]
        pr.sort(key=lambda t: t[1])
        sel = pr[:5] + pr[-5:]
        fig, ax = plt.subplots(figsize=(6.0, 3.8))
        ax.barh([s[0] for s in sel], [s[1] for s in sel], color=[C_CR] * 5 + [C_IN] * 5)
        ax.axvline(float(np.mean(np.diag(M.values))), color='k', ls='--', lw=0.8, label='mean in-domain')
        ax.set_xlabel('weighted F1'); ax.legend(fontsize=7); ax.set_title('Five worst and five best transfer pairs')
        save(fig, 'fig3_transfer_pairs.png')

    def s_tsne():
        shutil.copy(need(RESULTS_DIR / 'figures' / 'fig_tsne.png'), P / 'fig7_tsne.png')

    def s_cbam():
        d = b0[b0.arch.isin(['ResNet50', 'CBAM_ResNet50'])]
        if d.arch.nunique() < 2:
            raise NoData('CBAM rows not there yet')
        g = d.groupby(['arch', 'train_hazard', 'scenario']).f1_weighted.mean().unstack()
        fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.4), sharey=True)
        x = np.arange(nH); w = 0.38
        for ax, sc, ttl in [(axes[0], 'IN-DOMAIN', 'in-domain'), (axes[1], 'CROSS-DOMAIN', 'cross-hazard (mean over targets)')]:
            for k, (a, col) in enumerate([('ResNet50', C_IN), ('CBAM_ResNet50', '#805ad5')]):
                ax.bar(x + (k - 0.5) * w, [g.loc[(a, h), sc] if (a, h) in g.index else np.nan for h in H], w, color=col, label=a)
            ax.set_xticks(x); ax.set_xticklabels(H, rotation=30, ha='right'); ax.set_title(ttl)
        axes[0].set_ylabel('weighted F1'); axes[0].legend(fontsize=7)
        save(fig, 'fig14_cbam_comparison.png')

    def s_fewshot():
        d = rows('b2_fewshot')
        fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.6), sharey=True)
        for ax, md in zip(axes, ['full', 'head']):
            x = d[d['mode'].isin(['none', md])]
            for k, h in enumerate(H):
                t = x[x.held_out == h].groupby('shots').f1_weighted.mean()
                ax.plot(t.index, t.values, marker='o', ms=3, lw=1, color=plt.get_cmap('tab10')(k), label=h)
            t = x.groupby(['seed', 'shots']).f1_weighted.mean().groupby('shots')
            ax.errorbar(t.mean().index, t.mean().values, yerr=t.std().fillna(0).values, color='k', lw=2.2, capsize=3, label='mean')
            ax.set_xticks([0] + SHOTS); ax.set_xlabel('labelled target patches per class')
            ax.set_title('fine-tune all layers' if md == 'full' else 'fine-tune the head only')
        axes[0].set_ylabel('weighted F1'); axes[1].legend(fontsize=7, ncol=2)
        save(fig, 'fig13_fewshot_adaptation.png')

    def s_stats():
        st = pd.read_csv(need(A / 'a_stats_dependence.csv'))
        fig, ax = plt.subplots(figsize=(7.5, 0.55 * len(st) + 1))
        y = np.arange(len(st))[::-1]
        ax.scatter(st.effect, y, color=C_IN, zorder=3)
        has = st.ci_low.notna()
        ax.hlines(y[has.values], st.ci_low[has], st.ci_high[has], color=C_IN)
        ax.axvline(0, color='k', lw=0.6)
        ax.set_yticks(y)
        ax.set_yticklabels([f'{a[:60]}  (n={int(n)}, p={p:.1e})' for a, n, p in zip(st.analysis, st.n_units, st.p_value)], fontsize=7)
        ax.set_xlabel('in-domain minus cross-hazard weighted F1'); ax.set_title('The drop under every way of handling dependence')
        save(fig, 'fig16_extended_statistics.png')

    # ---------------- tables (LaTeX, booktabs, ready to paste)
    def tables():
        T = []
        T.append('% Generated by crosshazard_all_in_one.py ' + CODE_VERSION + ' on ' + time.strftime('%Y-%m-%d %H:%M'))
        T.append('% ---- Table 1: training settings')
        T.append('\\begin{tabular}{ll}\\toprule Setting & Value \\\\ \\midrule')
        for k_, v_ in [('Backbone weights', 'ImageNet (DINOv2: self-supervised)'), ('Input size', f'{IMG_SIZE}$\\times${IMG_SIZE}'),
                       ('Optimizer', f'Adam, lr {LR:g}, weight decay 1e-4'), ('Schedule', f'cosine, {EPOCHS} epochs, final epoch kept'),
                       ('Batch size', str(BATCH)), ('Loss', 'inverse-frequency weighted cross-entropy'),
                       ('Augmentation', 'horizontal flip, rotation 15$^\\circ$, brightness/contrast 0.2'),
                       ('Train / test per class (benchmark)', f'{B0_TRAIN_PER_CLASS} / {B0_TEST_PER_CLASS}, image-disjoint'),
                       ('Multi-source budget', f'{BUDGET_PER_CLASS} per class ({BUDGET_PER_CLASS // max(len(H) - 1, 1)} per class per source)'),
                       ('Seeds', ', '.join(map(str, SEEDS))), ('Precision', 'mixed (bf16)' if USE_AMP else 'fp32')]:
            T.append(f'{k_} & {v_} \\\\')
        T.append('\\bottomrule\\end{tabular}\n')
        if len(b0):
            T.append('% ---- Table 2: ResNet50 per-class precision / recall / F1, mean over pairs, +- sd over seeds')
            T.append('\\begin{tabular}{lcccccc}\\toprule & \\multicolumn{3}{c}{In-domain} & \\multicolumn{3}{c}{Cross-hazard} \\\\')
            T.append('Class & P & R & F1 & P & R & F1 \\\\ \\midrule')
            r50 = b0[b0.arch == 'ResNet50']
            for c in range(4):
                cells = []
                for sc in ['IN-DOMAIN', 'CROSS-DOMAIN']:
                    per_seed = defaultdict(list)
                    for _, r in r50[r50.scenario == sc].iterrows():
                        Cm = np.array([[r[f'cm_{i}{j}'] for j in range(4)] for i in range(4)], float)
                        tp, sup, pcol = Cm[c, c], Cm[c].sum(), Cm[:, c].sum()
                        p_ = tp / pcol if pcol else 0.0; r_ = tp / sup if sup else 0.0
                        per_seed[r['seed']].append((p_, r_, 2 * p_ * r_ / (p_ + r_) if p_ + r_ else 0.0))
                    arr = np.array([np.mean(v, 0) for v in per_seed.values()])
                    cells += [_pm(arr[:, k].mean(), arr[:, k].std(ddof=1) if len(arr) > 1 else None) for k in range(3)]
                T.append(f'{DAMAGE_CLASSES[c]} & ' + ' & '.join(cells) + ' \\\\')
            T.append('\\bottomrule\\end{tabular}\n')
        try:
            d4 = rows('b4_remedies')
            d5 = pd.DataFrame(load_rows('b5_dinov2')); d6 = pd.DataFrame(load_rows('b6_hidr'))
            T.append('% ---- Table 3: cross-hazard weighted F1 by remedy, mean over 7 targets, +- sd over seeds')
            T.append('\\begin{tabular}{lc}\\toprule Method & Cross-hazard F1 \\\\ \\midrule')
            lab = {'naive_single': 'Naive single-source transfer', 'dann_single': 'Domain-adversarial training (best source)',
                   'coral_single': 'Deep CORAL (best source)', 'pooling_six': 'Multi-source pooling (six sources)',
                   'coral_six': 'Deep CORAL (six sources, matched)', 'dann_six': 'Domain-adversarial (six sources, matched)'}
            for k_, mth in enumerate(['naive_single', 'dann_single', 'coral_single', 'pooling_six', 'coral_six', 'dann_six']):
                sub = d4[d4.method == mth]
                if len(sub):
                    T.append(f'{lab[mth]} & {_pm(*_seed_ms(sub))} \\\\' + (' \\midrule' if k_ == 2 else ''))
            T.append('\\midrule')
            if len(d5):
                for md, nm in [('lora', 'Multi-source, DINOv2 (LoRA) backbone'), ('frozen', '% Multi-source, DINOv2 (frozen) backbone')]:
                    sub = d5[d5['mode'] == md]
                    if len(sub):
                        T.append(f'{nm} & {_pm(*_seed_ms(sub))} \\\\')
            if len(d6):
                for md in ['full', 'base']:
                    sub = d6[d6['mode'] == md]
                    if len(sub):
                        T.append(f'% HIDR ({md}) & {_pm(*_seed_ms(sub))} \\\\')
            T.append('\\bottomrule\\end{tabular}\n')
        except NoData:
            pass
        d5b = pd.DataFrame(load_rows('b5b_dinov2_single'))
        if len(d5b):
            src = b5b_jobs()[-1][1]
            T.append(f'% ---- Table 4: DINOv2 trained on {src}; in-domain = {src} test set, cross = mean of the other six; +- sd over seeds; macro F1 in brackets')
            T.append('\\begin{tabular}{lcc}\\toprule DINOv2 variant & In-domain & Cross-hazard \\\\ \\midrule')
            for md, nm in [('frozen', 'Frozen encoder'), ('lora', 'LoRA'), ('full', 'Full fine-tuning')]:
                sub = d5b[(d5b['mode'] == md) & (d5b.train_hazard == src)]
                if len(sub):
                    i_, c_ = sub[sub.scenario == 'IN-DOMAIN'], sub[sub.scenario != 'IN-DOMAIN']
                    T.append(f'{nm} & {_pm(*_seed_ms(i_))} ({i_.f1_macro.mean():.3f}) & {_pm(*_seed_ms(c_))} ({c_.f1_macro.mean():.3f}) \\\\')
            T.append('\\bottomrule\\end{tabular}\n')
        lvp = A / 'a_levels_resnet50_rows.csv'
        if lvp.exists():
            lv = pd.read_csv(lvp)
            T.append('% ---- Table 5: ResNet50 building level vs image level, +- sd over seeds')
            T.append('\\begin{tabular}{lcc}\\toprule Level & In-domain & Cross-hazard \\\\ \\midrule')
            for col, nm in [('building_level_f1', 'Building'), ('image_level_f1', 'Image')]:
                cells = [_pm(*_seed_ms(lv[lv.scenario == sc], col)) for sc in ['IN-DOMAIN', 'CROSS-DOMAIN']]
                T.append(f'{nm} & ' + ' & '.join(cells) + ' \\\\')
            T.append('\\bottomrule\\end{tabular}\n')
        # new tables for the revision
        for tag, idx, col, val, title in [('b1_matched_volume', 'held_out', 'arm', 'f1_weighted', 'NEW: matched-count volume control (spread vs single)'),
                                          ('b6_hidr', 'held_out', 'mode', 'f1_weighted', 'NEW: HIDR vs the same network without the invariance terms')]:
            d = pd.DataFrame(load_rows(tag))
            if len(d):
                t = d.pivot_table(index=idx, columns=col, values=val, aggfunc='mean')
                T.append(f'% ---- {title}, mean over seeds')
                T.append('\\begin{tabular}{l' + 'c' * t.shape[1] + '}\\toprule Target & ' + ' & '.join(t.columns) + ' \\\\ \\midrule')
                for h in t.index:
                    T.append(f'{h} & ' + ' & '.join(_pm(v) for v in t.loc[h]) + ' \\\\')
                T.append('\\midrule Mean & ' + ' & '.join(_pm(v) for v in t.mean()) + ' \\\\ \\bottomrule\\end{tabular}\n')
        d = pd.DataFrame(load_rows('b2_fewshot'))
        if len(d):
            t = d[d['mode'].isin(['none', 'full'])].pivot_table(index='held_out', columns='shots', values='f1_weighted', aggfunc='mean')
            T.append('% ---- NEW: few-shot, all targets (fine-tune all layers), mean over seeds')
            T.append('\\begin{tabular}{l' + 'c' * t.shape[1] + '}\\toprule Target & ' + ' & '.join(f'{c} shots' for c in t.columns) + ' \\\\ \\midrule')
            for h in t.index:
                T.append(f'{h} & ' + ' & '.join(_pm(v) for v in t.loc[h]) + ' \\\\')
            T.append('\\midrule Mean & ' + ' & '.join(_pm(v) for v in t.mean()) + ' \\\\ \\bottomrule\\end{tabular}\n')
        d = pd.DataFrame(load_rows('b7_end_to_end'))
        if len(d):
            T.append('% ---- NEW: end-to-end on full scenes, mean over pairs, +- sd over seeds')
            T.append('\\begin{tabular}{lcc}\\toprule & In-domain & Cross-hazard \\\\ \\midrule')
            for col, nm in [('loc_f1', 'Localization F1 (IoU$>$0.5)'), ('oracle_f1_weighted', 'Damage F1, ground-truth polygons'),
                            ('matched_f1_weighted', 'Damage F1, detected buildings'), ('e2e_f1_weighted', 'End-to-end damage F1'),
                            ('combined_score', '0.3 loc + 0.7 damage')]:
                cells = [_pm(*_seed_ms(d[d.scenario == sc], col)) for sc in ['IN-DOMAIN', 'CROSS-DOMAIN']]
                T.append(f'{nm} & ' + ' & '.join(cells) + ' \\\\')
            T.append('\\bottomrule\\end{tabular}\n')
        open(P / 'paper_tables.tex', 'w').write('\n'.join(T))

    # ---------------- which result answers which comment
    def reviewer_map():
        g = lambda *ks: (lambda d: d)(_dig(K, ks))
        j = lambda v: '`' + json.dumps(v, default=str) + '`' if v is not None else '_(not run yet)_'
        L = [f'# Which result answers which comment (auto-generated, {CODE_VERSION}, {time.strftime("%Y-%m-%d %H:%M")})', '',
             'Every number below comes from this single run (see analysis/key_numbers.json).', '',
             '## Associate Editor', '',
             '**1. Event-level data separation.** Benchmark test sets are image-disjoint from training (no building of a test image is ever trained on). '
             'Leave-one-event-out within each hazard (B3): mean F1 by split type ' + j(g('b3_mean')) + '. Earthquake has one event, so no event split exists for it.', '',
             '**2. Independence assumptions of the tests.** ' + j(g('stats')), '',
             '**3. HSM / CHTI definitions and interpretation.** CHTI ' + j(g('chti')) + '; 95% CIs in analysis/a_chti.csv; '
             'out-of-sample checks ' + j(g('chti_validation')) + '; HSM split-half reliability ' + j(g('hsm_split_half_spearman')) +
             '; pairs with a reliable transfer direction (BH 0.05): ' + j(g('asymmetric_pairs_bh05')) + ' of ' + j(g('n_pairs')) + '.', '',
             '**4. Inconsistent results.** All text numbers now come from one run. Benchmark ' + j(g('b0_main5')) +
             '; hardest target by backbone/seed ' + j(g('hardest_target_counts')) + '; remedies (Table 3) ' + j(g('b4_mean')) +
             '; hardest target per remedy ' + j(g('b4_hardest_target_by_method')) + '.', '',
             f'**5. Sample budgets.** Benchmark {B0_TRAIN_PER_CLASS}/{B0_TEST_PER_CLASS} per class (train/test); six-source budget {BUDGET_PER_CLASS} per class; '
             'volume control with identical counts ' + j(g('b1')) + '; DINOv2 on the same budget as pooling ' + j(g('b5_mean')) + '.', '',
             '**6. Few-shot for all targets.** ' + j(g('b2_mean')), '',
             '## Reviewer 1', '', '**End-to-end pipeline.** ' + j(g('b7')), '',
             '## Reviewer 2', '', '**Abstract DANN/CORAL order vs Table 3; tornado numbers; budgets; few-shot.** Table 3 ' + j(g('b4_mean')) +
             '; tests ' + j(g('b4_tests')) + '; DINOv2 per target in analysis/a_b5_dinov2.csv.', '',
             '## Reviewer 3', '', '**Independence / event split / HSM-CHTI / directional transfer:** see AE 1-3.',
             '**Grad-CAM and t-SNE only exploratory:** Grad-CAM mass on the building footprint ' + j(g('cam_footprint')) +
             '; feature geometry ' + j(g('feature_geometry')) + '.', '',
             '## Reviewer 4', '', '**Readable abstract:** text change, no experiment.', '',
             '## Other numbers used in the text', '', 'HIDR ' + j(g('b6_mean')) + ', full minus base ' + j(g('b6_full_minus_base')) +
             '; DINOv2 depth (Table 4) ' + j(g('b5b_depth')) + '; DINOv2 frozen source ranking ' + j(g('b5b_frozen_matrix')) +
             '; Kendall W ' + j(g('kendall_w')) + '; building vs image level ' + j(g('levels_resnet50')) +
             '; prior-matched chance F1 ' + j(g('chance_weighted_f1_prior_matched')) + '.']
        open(P / 'REVIEWER_MAP.md', 'w').write('\n'.join(L))

    for name, fn in [('Fig 1 matrix', fig1), ('Fig confusion', fig_conf), ('Fig HSM', fig_hsm), ('Fig CHTI', fig_chti),
                     ('Fig CHTI validation', fig_loo), ('Fig Grad-CAM', fig_gradcam), ('Fig event', fig_event),
                     ('Fig levels', fig_levels), ('Fig DANN/CORAL', fig_dann), ('S-Fig gap', s_gap), ('S-Fig robustness', s_robust),
                     ('S-Fig pairs', s_pairs), ('S-Fig t-SNE', s_tsne), ('S-Fig CBAM', s_cbam), ('S-Fig few-shot', s_fewshot),
                     ('S-Fig statistics', s_stats), ('tables', tables), ('reviewer map', reviewer_map)]:
        _sec(name, fn, report)
    made = sorted(p.name for p in P.iterdir())
    print(f'paper outputs in {P}: {made}')
    print('\n'.join(report) if report else '[paper] every figure and table was made')


def _dig(d, ks):
    for k in ks:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


# ═══════════════════════════════════════════════════════════════
# STATUS, BUNDLE, PREFLIGHT, MAIN
# ═══════════════════════════════════════════════════════════════
DEFAULT_MIN = {'B0': 3.0, 'B4': 2.0, 'B1': 1.2, 'B2': 0.15, 'B6': 2.5, 'B5': 2.0, 'B5b': 3.0, 'B3': 1.3, 'B7': 0.15}


def status():
    nS, nH = len(SEEDS), len(HAZARDS)
    n_ev = sum(len(events_of(h)) for h in HAZARDS if len(events_of(h)) >= 2)
    n_b3 = (n_ev if 'event' in B3_MODES else 0) + nH * len([m for m in B3_MODES if m != 'event'])
    plan = {'B0': len(B0_ARCHS) * nS * nH, 'B4': len(B4_METHODS) * nH * nS, 'B1': 2 * nH * nS,
            'B2': (1 + 2 * len(SHOTS)) * nH * nS, 'B6': len(hidr_modes()) * nH * nS, 'B5': 2 * nH * nS,
            'B5b': (nH + 2) * nS, 'B3': n_b3 * nS, 'B7': nH * nH * nS}
    tags = {'B0': 'b0_benchmark', 'B4': 'b4_remedies', 'B1': 'b1_matched_volume', 'B2': 'b2_fewshot',
            'B6': 'b6_hidr', 'B5': 'b5_dinov2', 'B5b': 'b5b_dinov2_single', 'B3': 'b3_splits',
            'B7': 'b7_end_to_end'}
    lines, left_h = [], 0.0
    for b, tag in tags.items():
        if not RUN.get(b[:2], True):
            continue
        rows = load_rows(tag)
        if b in ('B0', 'B5b'):
            kf = (lambda r: (r['arch'], r['seed'], r['train_hazard'])) if b == 'B0' else (lambda r: (r['mode'], r['seed'], r['train_hazard']))
            n = len({kf(r) for r in rows})
            mins = [r['minutes'] for r in {kf(r): r for r in rows}.values() if 'minutes' in r]
        else:
            n = len(rows)
            mins = [r['minutes'] for r in rows if 'minutes' in r]
        per = float(np.mean(mins)) if mins else DEFAULT_MIN[b]
        left = max(plan[b] - n, 0) * per / 60
        if b == 'B7' and not (E2E_ZIP.exists() or (E2E_DIR / 'e2e' / 'manifest.csv').exists()):
            left = 0.0
        left_h += left
        lines.append(f'  {b:4s} {n:4d}/{plan[b]:<4d} runs done   ~{left:5.1f} h left')
    print('\nSTATUS\n' + '\n'.join(lines) + f'\n  total left: ~{left_h:.1f} h (rough, from measured run times)\n', flush=True)


def bundle():
    """Zips results_revision (tables, predictions, figures, analysis) to global_damage/revision_bundle.zip."""
    tmp = LOCAL / 'revision_bundle.zip'
    with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED) as z:
        for p in sorted(RESULTS_DIR.rglob('*')):
            if p.is_file():
                z.write(p, p.relative_to(RESULTS_DIR.parent))
    shutil.copy(tmp, DRIVE_DIR / 'revision_bundle.zip')
    print(f'Bundle: {DRIVE_DIR / "revision_bundle.zip"} ({tmp.stat().st_size / 1e6:.1f} MB)')


def phases():
    return [('INV', inventory, 'INV'),
            ('B0-ResNet50', lambda: b0_benchmark([a for a in B0_ARCHS if a == 'ResNet50']), 'B0'),
            ('B4', b4_remedies, 'B4'),
            ('B1', b1_matched_volume, 'B1'),
            ('B2', b2_fewshot, 'B2'),
            ('ANALYSIS-early', analysis, 'ANALYSIS'),
            ('PAPER-early', paper_outputs, 'ANALYSIS'),
            ('BUNDLE-early', bundle, 'ANALYSIS'),
            ('B0-other-archs', lambda: b0_benchmark([a for a in B0_ARCHS if a != 'ResNet50']), 'B0'),
            ('B6', b6_hidr, 'B6'),
            ('B5', b5_dinov2, 'B5'),
            ('B5b', b5b_dinov2_single, 'B5'),
            ('B3', b3_splits, 'B3'),
            ('B7', b7_end_to_end, 'B7'),
            ('FIG', figures, 'FIG'),
            ('ANALYSIS', analysis, 'ANALYSIS'),
            ('PAPER', paper_outputs, 'ANALYSIS'),
            ('BUNDLE', bundle, 'ANALYSIS')]


def run_phases(strict=False, only=None):
    global STRICT
    STRICT = strict
    for name, fn, key in phases():
        if only is not None and name not in only:
            continue
        if not RUN.get(key, True):
            continue
        t0 = time.time()
        try:
            fn()
        except Exception as e:
            if strict:
                raise
            traceback.print_exc()
            ERRORS.append({'phase': name, 'error': f'{type(e).__name__}: {e}', 'time': time.strftime('%Y-%m-%d %H:%M')})
            json.dump(ERRORS, open(RESULTS_DIR / 'run_errors.json', 'w'), indent=1)
            print(f'!!! {name} stopped with an error; the other blocks go on. Run the cell again later to retry it.')
        print(f'--- {name} finished in {(time.time() - t0) / 60:.1f} min', flush=True)
        if not strict and name.startswith(('B', 'INV')) and not name.startswith('BUNDLE'):
            status()
    STRICT = False


PF_OVERRIDES = dict(EPOCHS=1, FT_EPOCHS=1, SEEDS=[42], B0_TRAIN_PER_CLASS=8, B0_TEST_PER_CLASS=4,
                    BUDGET_PER_CLASS=48, TEST_PER_CLASS=4, B3_MIN_TRAIN=4, B3_MIN_TEST=4,
                    HIDR_EPOCHS=2, HIDR_WARMUP=1, LOC_ITERS=3, LOC_BATCH=2, LOC_CROP=256,
                    E2E_MAX_TEST_PER_HAZARD=1, E2E_MAX_TRAIN_PER_HAZARD=2, CAM_MAX_PER_HAZARD=4,
                    TSNE_PER_CLASS=3, BOOT_REPS=10, SPLIT_REPS=2)


def preflight():
    """Every block once with tiny settings, in a scratch folder, before the long run."""
    e2e_ready = E2E_ZIP.exists() or (E2E_DIR / 'e2e' / 'manifest.csv').exists()
    marker = CKPT_DIR / 'preflight_ok.json'
    only = None
    if marker.exists():
        mk = json.load(open(marker))
        if mk.get('version') == CODE_VERSION:
            if mk.get('e2e_tested') or not e2e_ready:
                print('Preflight already passed for this code version.')
                return True
            only = ['INV', 'B0-ResNet50', 'B7']          # only the new end-to-end data needs a check
    banner('PREFLIGHT: every block once with tiny settings (about 10 minutes)')
    root = LOCAL / 'preflight'
    shutil.rmtree(root, ignore_errors=True)
    keys = list(PF_OVERRIDES) + ['CKPT_DIR', 'RESULTS_DIR']
    saved = {k: globals()[k] for k in keys}
    globals().update(PF_OVERRIDES)
    globals().update(CKPT_DIR=root / 'ckpt', RESULTS_DIR=root / 'results')
    _B0.clear(); _BEST.clear(); ensure_dirs()
    ok = True
    try:
        run_phases(strict=True, only=only)
    except Exception:
        traceback.print_exc()
        ok = False
    finally:
        globals().update(saved)
        _B0.clear(); _BEST.clear(); ensure_dirs()
    if ok:
        json.dump({'version': CODE_VERSION, 'e2e_tested': e2e_ready, 'time': time.strftime('%Y-%m-%d %H:%M')},
                  open(marker, 'w'))
        print('\nPREFLIGHT PASSED, starting the real run.\n')
    return ok


class _Tee:
    _is_tee = True
    def __init__(self, stream, path):
        self.stream = stream
        self.f = open(path, 'a', buffering=1)
    def write(self, s):
        self.stream.write(s)
        try:
            self.f.write(s)
        except Exception:
            pass
        return len(s)
    def flush(self):
        self.stream.flush()
        try:
            self.f.flush()
        except Exception:
            pass
    def __getattr__(self, k):
        return getattr(self.stream, k)


def main():
    global HAZARDS
    ensure_dirs()
    if getattr(sys.stdout, '_is_tee', False):
        sys.stdout = sys.stdout.stream
    sys.stdout = _Tee(sys.stdout, RESULTS_DIR / 'run_log.txt')
    try:
        print(f'\n##### CrossHazard revision run, code {CODE_VERSION}, started {time.strftime("%Y-%m-%d %H:%M")}')
        if not DATA_ROOT.exists():
            raise SystemExit(f'Data folder not found: {DATA_ROOT}')
        HAZARDS = get_hazards()
        print('Hazards:', HAZARDS)
        if len(HAZARDS) != 7:
            print('WARNING: expected 7 hazard folders')
        print(f'Seeds {SEEDS}, workers {NUM_WORKERS}, AMP {USE_AMP and CUDA}, '
              f'end-to-end data: {"yes" if E2E_ZIP.exists() else "not uploaded yet"}')
        if RUN.get('B7', True):
            try:
                prepare_e2e_data()
            except Exception as e:
                traceback.print_exc()
                print(f'!!! end-to-end data could not be prepared ({e}). Everything else runs; B7 is skipped '
                      f'until this is fixed and the notebook is run again.')
        status()
        if PREFLIGHT and not preflight():
            print('\nPREFLIGHT FAILED. Nothing was written to the real results. Send the error above.')
            return
        T0 = time.time()
        run_phases()
        print(f'\nALL BLOCKS FINISHED in {(time.time() - T0) / 3600:.1f} h. Results: {RESULTS_DIR}')
        if ERRORS:
            print('Blocks with errors (run the cell again to retry them):', ERRORS)
        status()
    finally:
        if getattr(sys.stdout, '_is_tee', False):
            sys.stdout = sys.stdout.stream


if __name__ == '__main__':
    main()
