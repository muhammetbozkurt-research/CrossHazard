"""
crosshazard_addon.py
Add-on experiments for the third submission of the CrossHazard paper (IEEE OJ-CS).

The main script crosshazard_all_in_one.py (rev2.4) is loaded unchanged as a module; no line of it
is edited. The add-on reuses its image-level split, its saved B0 ResNet50 weights and its training
functions, and writes only to ckpt_revision/addon/ and results_revision/addon/. Existing result
files are never written to.

Phases, in this order
  [CHECK] C1  split and test sets equal b0_test_manifest.csv and b0_split_images.csv
          C2  no byte-identical (md5) or identical-looking (dHash) patch is shared by a test set
              and a training pool
          C4  per-event and per-class patch counts equal inventory.csv (Table 1)
          C5  the saved B0 ResNet50 weights reproduce the saved B0 test predictions
          If C1, C4 or C5 fails, the run stops: nothing after it would be valid.
  [RAW]   one pass over the raw xBD archives in global_damage/xbd_raw/:
          C3  is every xBD image id unique across the train / test / hold / tier3 archives?
          and the pre-disaster image and labels of every B0 training scene are copied for D4
  [D3]    label-guided source choice with the labels drawn from the target's TRAINING images
          and the chosen model scored on the full test set (inference only, saved B0 weights)
  [D1]    few-shot from ImageNet weights alone (no pooled base model), with the B2 shots
  [D2]    matched-volume control against every single source, not only the best one
  [D4]    a stronger localizer (all B0 training scenes, 40k iterations), then B7 again on the
          same test scenes with the same B0 damage classifiers
  [D5]    satellite-pretrained backbone (SatlasPretrain Aerial Swin-B) and the same Swin-B with
          ImageNet weights, both on the six-source pool, frozen and fully fine-tuned
  [D6]    off by default: six-source pool without the source with the lowest CHTI
  [D7]    (addon1.1) the pooled base of B2 trained on the B2 shots with the recipe of D1's
          imagenet_std (train_plain recipe, at least D1_STD_MIN_STEPS steps), so that the start
          (pooled vs ImageNet) and the recipe (short fine-tuning vs standard) are crossed
  [SUMMARY] results_revision/addon/ADDON_SUMMARY.md, then global_damage/addon_bundle.zip

No xView2 challenge model is used anywhere: those models were trained on all of xBD and have seen
our test images. SatlasPretrain was trained on NAIP aerial images and Sentinel imagery, not on
xBD / Maxar images.

Like the main script: a tiny preflight of every phase runs first (once), every finished run is
written to Drive at once, and running the cell again continues where it stopped.
"""

import os, sys, io, json, time, math, copy, shutil, zipfile, hashlib, importlib.util, traceback, re
import urllib.request
from pathlib import Path
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

ADDON_VERSION = 'addon1.1-2026-12-07'
MAIN_VERSION = 'rev2.4-2026-12-01'
MAIN_MD5 = '4be21aed71b9844beb2147e95a85c62a'      # crosshazard_all_in_one.py rev2.4, as run on Colab

# ═══════════════════════════════════════════════════════════════
# SWITCHES
# ═══════════════════════════════════════════════════════════════
# addon1.1: D1 to D5 are finished (addon1.0 run of 2026-12-07); only the new block D7 runs.
RUN_ADDON = {'CHECK': False, 'RAW': False, 'D3': False, 'D1': False, 'D2': False, 'D4': False,
             'D5': False, 'D6': False, 'D7': True}
ADDON_PREFLIGHT = True

# ═══════════════════════════════════════════════════════════════
# SETTINGS
# ═══════════════════════════════════════════════════════════════
D3_SHOTS = [5, 10, 20]          # labelled target patches per class used to choose a source
D3_DRAWS = 200                  # draw 0 = the B2 shot sets, draws 1..199 random
D3_CAND_PER_CLASS = 400         # candidate labelled patches per class (all B2 shots included)
D1_SHOTS = [5, 10, 20]
D1_MODES = ['imagenet_full', 'imagenet_head', 'imagenet_std']
D1_STD_MIN_STEPS = 300          # imagenet_std: at least this many optimizer steps
D2_RERUN_BEST = False           # the best-source pair is B1 itself; set True to train it again
LOC2_ITERS, LOC2_BATCH, LOC2_CROP = 40000, 8, 512
LOC2_SAVE_EVERY = 5000          # resumable localizer checkpoint (iterations)
D5_KINDS = ['satlas', 'imagenet_swin']
D5_MODES = ['frozen', 'full']
SATLAS_URL = 'https://huggingface.co/allenai/satlas-pretrain/resolve/main/aerial_swinb_si.pth?download=true'
C2_LOWVAR_STD = 3.0             # nearly uniform patches are left out of the dHash comparison
C5_MIN_AGREE = 0.98             # share of identical predictions needed per model and test set
PF_TARGETS = 2                  # preflight: number of target hazards
D2_PF_SOURCES = 1
FAKE_SATLAS = bool(os.environ.get('CH_FAKE_SATLAS'))     # offline tests only

if os.environ.get('ADDON_OVERRIDES'):                    # offline tests only
    globals().update(json.loads(os.environ['ADDON_OVERRIDES']))


# ═══════════════════════════════════════════════════════════════
# THE MAIN SCRIPT, LOADED UNCHANGED
# ═══════════════════════════════════════════════════════════════
def _md5_text(p):
    t = open(p, encoding='utf-8').read()
    return hashlib.md5((t.rstrip() + '\n').encode('utf-8')).hexdigest()


def _load_main():
    here = Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd()
    cands = [os.environ.get('CH_MAIN'), here / 'crosshazard_all_in_one.py',
             '/content/crosshazard_all_in_one.py']
    path = next((Path(c) for c in cands if c and Path(c).exists()), None)
    if path is None:
        raise SystemExit('crosshazard_all_in_one.py (rev2.4) not found. Run the first code cell of the '
                         'notebook, it writes the file to /content.')
    md5 = _md5_text(path)
    if md5 != MAIN_MD5 and not os.environ.get('CH_ALLOW_MAIN_MISMATCH'):
        raise SystemExit(f'{path} is not the rev2.4 main script that produced the results (md5 {md5}, '
                         f'expected {MAIN_MD5}). Use the copy written by the notebook.')
    spec = importlib.util.spec_from_file_location('crosshazard_main', path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules['crosshazard_main'] = mod
    spec.loader.exec_module(mod)
    if mod.CODE_VERSION != MAIN_VERSION:
        raise SystemExit(f'main script version {mod.CODE_VERSION}, expected {MAIN_VERSION}')
    return mod, path, md5


ch, MAIN_PATH, MAIN_MD5_SEEN = _load_main()

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import models
from sklearn.metrics import f1_score, confusion_matrix
from PIL import Image
import multiprocessing as _mp
try:                                     # data-loader workers are forked (classes defined here)
    _mp.set_start_method('fork', force=True)
except Exception:
    pass

OUT_CK = ch.CKPT_DIR / 'addon'           # rows (json) and weights of the add-on
OUT_RES = ch.RESULTS_DIR / 'addon'       # tables, predictions, reports of the add-on
SHARED_W = ch.CKPT_DIR / 'addon' / 'weights'
RAW_DIR = ch.LOCAL / 'addon_raw'         # local copy of the training scenes for D4
ERRORS = []
PF = False                               # True inside the preflight
SCENES = None                            # D4 training scenes (DataFrame)
DC = ch.DAMAGE_CLASSES


def ensure_dirs():
    for d in [OUT_CK, OUT_CK / 'weights', OUT_RES, OUT_RES / 'preds', SHARED_W]:
        Path(d).mkdir(parents=True, exist_ok=True)


def banner(t):
    ch.banner(t)


def load_rows(tag):
    p = OUT_CK / f'{tag}.json'
    return json.load(open(p)) if p.exists() else []


def save_rows(tag, rows):
    tmp = OUT_CK / f'{tag}.json.tmp'
    with open(tmp, 'w') as f:
        json.dump(rows, f, indent=1)
    os.replace(tmp, OUT_CK / f'{tag}.json')
    pd.DataFrame(rows).to_csv(OUT_RES / f'{tag}.csv', index=False)


class Preds:
    """Test-set predictions of every run in one npz per block (int8, order of test_set())."""
    def __init__(self, name):
        self.path = OUT_RES / 'preds' / f'{name}.npz'
        self.d = dict(np.load(self.path)) if self.path.exists() else {}

    def put(self, key, arr):
        self.d[key] = np.asarray(arr, dtype=np.int8)
        tmp = self.path.with_name(self.path.stem + '.tmp.npz')
        np.savez_compressed(tmp, **self.d)
        os.replace(tmp, self.path)


def metrics_x(y, p):
    """The main script's metrics plus macro F1 over the classes present in the test labels
    (scikit-learn's default macro F1 also counts a class that is only predicted) and the
    confusion matrix."""
    y, p = np.asarray(y), np.asarray(p)
    out = ch.metrics(y, p)
    present = sorted(set(y.tolist()))
    out['f1_macro_present'] = round(float(f1_score(y, p, labels=present, average='macro',
                                                   zero_division=0)), 4)
    cm = confusion_matrix(y, p, labels=[0, 1, 2, 3])
    out.update({f'cm_{i}{j}': int(cm[i, j]) for i in range(4) for j in range(4)})
    return out


def evaluate_x(m, files):
    y, p = ch.predict(m, files)
    return metrics_x(y, p), p.astype(np.int8)


@torch.no_grad()
def predict_many(ms, files, bs=128):
    """Predictions of several models on the same files, reading every image once.
    Same batch size, order and precision as predict() of the main script."""
    for m in ms.values():
        m.eval()
    ld = ch.loader(ch.DS(files, ch.TEST_TF), bs, False)
    out, ys = {k: [] for k in ms}, []
    for x, y in ld:
        x = ch.dev(x)
        for k, m in ms.items():
            with ch.autocast():
                o = m(x)
            out[k].append(o.float().argmax(1).cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(ys), {k: np.concatenate(v) for k, v in out.items()}


def targets():
    return list(ch.HAZARDS[:PF_TARGETS]) if PF else list(ch.HAZARDS)


def labels_of(files):
    return np.array([l for _, l in files], dtype=np.int64)


def b2_shot_order(target, seed):
    """The nested shot sets of B2 (fewshot_from_base in the main script), rebuilt with the same
    random stream: up to max(SHOTS) patches per class from the target's training images."""
    test_paths = {p for p, _ in ch.test_set(target)}
    rng = np.random.RandomState(seed + 7)
    order = {}
    for c in DC:
        cand = [p for p in ch.train_pool(target, c) if p not in test_paths]
        order[c] = [cand[i] for i in rng.permutation(len(cand))[:max(ch.SHOTS)]]
    return order


def b0_weights_path(h, seed):
    return ch.CKPT_DIR / 'weights' / f'ResNet50_{h}_seed{seed}.pt'


def load_b0(h, seed):
    p = b0_weights_path(h, seed)
    if not p.exists():
        raise RuntimeError(f'B0 weights missing: {p} (the add-on does not retrain B0)')
    return ch.load_weights(ch.new_model('ResNet50'), p).eval()


# ═══════════════════════════════════════════════════════════════
# [CHECK] SPLIT, DUPLICATES, COUNTS, SAVED WEIGHTS
# ═══════════════════════════════════════════════════════════════
def _inventory_now():
    rows = []
    for h in ch.HAZARDS:
        per_event, images = defaultdict(Counter), defaultdict(set)
        for c in DC:
            for p in ch.pool(h, c):
                e = ch.event_of(p)
                per_event[e][c] += 1
                images[e].add(ch.image_of(p))
        test_imgs = ch.b0_split(h)[2]
        for e in sorted(per_event):
            r = {'hazard': h, 'event': e, 'n_images': len(images[e]),
                 'n_test_images': len(images[e] & test_imgs), **{c: per_event[e][c] for c in DC}}
            r['total'] = sum(per_event[e][c] for c in DC)
            rows.append(r)
    return pd.DataFrame(rows)


def _hash_file(p):
    try:
        b = open(p, 'rb').read()
    except Exception:
        return '', '', -1.0
    md5 = hashlib.md5(b).hexdigest()
    try:
        im = Image.open(io.BytesIO(b)).convert('L')
        sd = float(np.asarray(im, dtype=np.float32).std())
        a = np.asarray(im.resize((9, 8), Image.BILINEAR), dtype=np.int16)
        dh = np.packbits((a[:, 1:] > a[:, :-1]).ravel()).tobytes().hex()
    except Exception:
        dh, sd = '', -1.0
    return md5, dh, sd


def _dup_check():
    """C2: a test patch must not have a byte-identical (md5) or identical-looking (dHash) twin in
    any hazard's training pool. Nearly uniform patches are left out of the dHash comparison."""
    roles = []
    for h in ch.HAZARDS:
        _, test, test_imgs, _ = ch.b0_split(h)
        test_paths = {p for p, _ in test}
        for c in DC:
            pl = ch.pool(h, c)
            if PF:
                pl = pl[:60]
            for p in pl:
                r = 'test' if p in test_paths else ('train' if ch.image_of(p) not in test_imgs
                                                    else 'test_image_unused')
                roles.append((p, h, r))
        if PF:
            roles += [(p, h, 'test') for p, _ in test[:60]]
    roles = list({r[0]: r for r in roles}.values())
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=16) as ex:
        hashes = list(ex.map(_hash_file, [r[0] for r in roles], chunksize=256))
    df = pd.DataFrame([{'path': Path(p).name, 'hazard': h, 'role': r, 'md5': a, 'dhash': b, 'std': s}
                       for (p, h, r), (a, b, s) in zip(roles, hashes)])
    print(f'  C2: hashed {len(df)} patches in {(time.time() - t0) / 60:.1f} min', flush=True)
    rep, groups = {'n_patches': int(len(df)), 'n_unreadable': int((df.md5 == '').sum())}, []
    for key, sub in [('md5', df[df.md5 != '']), ('dhash', df[(df.dhash != '') & (df['std'] >= C2_LOWVAR_STD)])]:
        n_test_twin, pairs = 0, Counter()
        sub = sub[sub.duplicated(key, keep=False)]
        for val, g in sub.groupby(key):
            if len(g) < 2:
                continue
            te, tr = g[g.role == 'test'], g[g.role == 'train']
            if len(te) and len(tr):
                n_test_twin += len(te)
                for th in te.hazard:
                    for sh in tr.hazard.unique():
                        pairs[f'{th}<-{sh}'] += 1
                groups.append({'kind': key, 'value': val, 'test': ';'.join(te.path), 'train': ';'.join(tr.path),
                               'test_hazards': ';'.join(sorted(te.hazard.unique())),
                               'train_hazards': ';'.join(sorted(tr.hazard.unique()))})
        rep[f'test_patches_with_{key}_twin_in_a_training_pool'] = int(n_test_twin)
        rep[f'{key}_twins_by_test<-train_hazard'] = dict(pairs)
    rep['n_lowvar_left_out_of_dhash'] = int((df['std'] < C2_LOWVAR_STD).sum())
    pd.DataFrame(groups).to_csv(OUT_RES / 'c2_train_test_twins.csv', index=False)
    rep['clean'] = rep['test_patches_with_md5_twin_in_a_training_pool'] == 0
    return rep


def _weights_check():
    """C5: the saved B0 ResNet50 weights must reproduce the saved B0 test predictions
    (D3 and D4 rest on these weights)."""
    seeds = ch.SEEDS[:1] if PF else ch.SEEDS
    hz = ch.HAZARDS[:2] if PF else ch.HAZARDS
    missing = [str(b0_weights_path(h, s)) for s in ch.SEEDS for h in ch.HAZARDS
               if not b0_weights_path(h, s).exists()]
    rep = {'missing_weights': missing,
           'best_source_json': (ch.CKPT_DIR / 'best_source.json').exists()}
    if missing or not rep['best_source_json']:
        rep['ok'] = False
        return rep
    agree = []
    for s in seeds:
        ms = {h: load_b0(h, s) for h in hz}
        for t in ch.HAZARDS:
            _, P = predict_many(ms, ch.test_set(t))
            for h in hz:
                z = np.load(ch.RESULTS_DIR / 'b0_predictions' / f'ResNet50_{h}_seed{s}.npz')
                agree.append({'seed': s, 'source': h, 'target': t, 'n': int(len(z[t])),
                              'same': int((P[h] == z[t]).sum())})
        ch.free(*ms.values())
    a = pd.DataFrame(agree)
    a['agreement'] = (a.same / a.n).round(5)
    a.to_csv(OUT_RES / 'c5_weights_reproduce_predictions.csv', index=False)
    per_model = a.groupby(['seed', 'source'])[['same', 'n']].sum()       # weights are stored in fp16,
    per_model = per_model.same / per_model.n                              # so a few near-ties can flip
    rep['min_agreement_per_model'] = round(float(per_model.min()), 5)
    rep['min_agreement_per_model_and_test_set'] = float(a.agreement.min())
    rep['overall_agreement'] = round(float(a.same.sum() / a.n.sum()), 5)
    rep['n_models'] = int(len(per_model))
    rep['ok'] = rep['min_agreement_per_model'] >= C5_MIN_AGREE
    return rep


def check_block():
    banner('[CHECK] C1 split and test sets, C2 duplicates, C4 counts (Table 1), C5 saved weights')
    rep = {'addon_version': ADDON_VERSION, 'main_md5': MAIN_MD5_SEEN, 'time': time.strftime('%Y-%m-%d %H:%M')}
    # C1: the split and the test sets
    man = pd.read_csv(ch.RESULTS_DIR / 'b0_test_manifest.csv')
    now = pd.DataFrame([{'test_hazard': h, 'path': Path(p).name, 'label': l, 'image_id': ch.image_of(p),
                         'event': ch.event_of(p)} for h in ch.HAZARDS for p, l in ch.test_set(h)])
    cols = ['test_hazard', 'path', 'label', 'image_id', 'event']
    same_test = len(man) == len(now) and bool((man[cols].astype(str).values == now[cols].astype(str).values).all())
    sp = pd.read_csv(ch.RESULTS_DIR / 'b0_split_images.csv')
    sp_now = [(h, im, 'test' if im in ch.b0_split(h)[2] else 'train')
              for h in ch.HAZARDS for im in sorted(ch.b0_split(h)[3])]
    same_split = sorted(map(tuple, sp[['hazard', 'image_id', 'split']].astype(str).values.tolist())) == \
        sorted(sp_now)
    disjoint = True
    for h in ch.HAZARDS:
        tp, test, test_imgs, _ = ch.b0_split(h)
        tr_imgs = {ch.image_of(p) for c in DC for p in tp[c]}
        disjoint &= not (tr_imgs & test_imgs) and {ch.image_of(p) for p, _ in test} <= test_imgs
    rep['C1'] = {'test_sets_equal_manifest': same_test, 'n_test_patches': int(len(now)),
                 'split_equal_b0_split_images': same_split, 'train_test_images_disjoint': bool(disjoint),
                 'ok': bool(same_test and same_split and disjoint)}
    print('  C1', rep['C1'], flush=True)
    # C4: Table 1 counts
    inv, inv_now = pd.read_csv(ch.RESULTS_DIR / 'inventory.csv'), _inventory_now()
    c = list(inv.columns)
    same_inv = len(inv) == len(inv_now) and list(inv_now.columns) == c and bool(
        (inv.sort_values(['hazard', 'event'])[c].astype(str).values ==
         inv_now.sort_values(['hazard', 'event'])[c].astype(str).values).all())
    rep['C4'] = {'inventory_equal': same_inv, 'n_patches': int(inv_now.total.sum()),
                 'n_images': int(inv_now.n_images.sum()), 'ok': same_inv}
    print('  C4', rep['C4'], flush=True)
    rep['C5'] = _weights_check()
    print('  C5', {k: v for k, v in rep['C5'].items() if k != 'missing_weights'},
          f"missing weights: {len(rep['C5']['missing_weights'])}", flush=True)
    rep['C2'] = _dup_check()
    print('  C2', rep['C2'], flush=True)
    json.dump(rep, open(OUT_RES / 'check_report.json', 'w'), indent=1)
    bad = [k for k in ('C1', 'C4', 'C5') if not rep[k]['ok']]
    if bad:
        raise SystemExit(f'CHECK FAILED ({", ".join(bad)}): the data or the weights on this runtime are not '
                         f'the ones that produced the results. Nothing else is run. See {OUT_RES / "check_report.json"}')
    if not rep['C2']['clean']:
        print('  !!! C2: some test patches have a byte-identical twin in a training pool. The run goes on; '
              'the twins are listed in c2_train_test_twins.csv and in the summary.')


# ═══════════════════════════════════════════════════════════════
# [RAW] C3 AND THE B0 TRAINING SCENES FOR D4
# ═══════════════════════════════════════════════════════════════
def _make_target(json_path, img_path, out_path):
    W, H = Image.open(img_path).size
    polys = ch.read_polys(json_path)
    t = ch.loc_targets(ch.gt_instances(polys, W, H))
    Image.fromarray((t[0] + 2 * t[1]).astype(np.uint8)).save(out_path)     # bit 0 mask, bit 1 core
    return len(polys)


def raw_pass():
    """One streamed pass over global_damage/xbd_raw/ (nothing is unpacked): records every
    (image id, file kind) with the archive it comes from (C3), and copies the pre-disaster image
    and the post-disaster labels of every B0 training scene to the local disk."""
    global SCENES
    banner('[RAW] raw xBD archives: C3 image-id check, training scenes for D4')
    marker = RAW_DIR / 'done.json'
    if marker.exists() and json.load(open(marker)).get('version') == ADDON_VERSION:
        SCENES = pd.read_csv(RAW_DIR / 'scenes.csv')
        print(f'  already done on this runtime: {len(SCENES)} training scenes')
        return
    drive_raw = ch.DRIVE_DIR / 'xbd_raw'
    if not (drive_raw.exists() and any(drive_raw.iterdir())):
        raise RuntimeError(f'{drive_raw} not found or empty: the raw xBD archives are needed for C3 and D4')
    srcs = ch._xbd_sources_in_dir(drive_raw)
    if not srcs:
        raise RuntimeError(f'no xBD archive found in {drive_raw}')
    work = ch.LOCAL / 'addon_raw_work'
    sdir = RAW_DIR / 'scenes'
    shutil.rmtree(RAW_DIR, ignore_errors=True)
    for d in (work, sdir):
        d.mkdir(parents=True, exist_ok=True)
    train_ids, test_ids = {}, {}
    for h in ch.HAZARDS:
        _, _, te, al = ch.b0_split(h)
        train_ids.update({i: h for i in al - te})
        test_ids.update({i: h for i in te})
    occ, written = defaultdict(list), {}
    for si, src in enumerate(srcs):
        t0 = time.time()
        print(f'  reading {src[3]} ...', flush=True)

        def on(n, read, si=si):
            m = ch.XBD_PAT.search(n)
            key, kind = m.group(1), f'{m.group(2)}_{m.group(3)}'
            hsh = None
            if kind.endswith('json') or key in train_ids or key in test_ids:
                b = read()
                hsh = hashlib.md5(b).hexdigest()
                if key in train_ids and kind in ('pre_png', 'post_json') and (key, kind) not in written:
                    (sdir / f'{key}_{kind}.{m.group(3)}').write_bytes(b)
                    written[(key, kind)] = hsh
            occ[(key, kind)].append((si, n, hsh))
        ch._xbd_walk(src, on, work)
        print(f'    {src[3]}: done in {(time.time() - t0) / 60:.1f} min', flush=True)
    # C3
    dup_rows, conflict = [], set()
    for (key, kind), lst in sorted(occ.items()):
        if len(lst) < 2:
            continue
        hs = [x[2] for x in lst]
        content = ('not compared' if None in hs else 'identical' if len(set(hs)) == 1 else 'different')
        if content == 'different':
            conflict.add(key)
        dup_rows.append({'image_id': key, 'kind': kind, 'copies': len(lst),
                         'archives': ';'.join(srcs[x[0]][3] for x in lst), 'content': content,
                         'b0_role': 'train' if key in train_ids else ('test' if key in test_ids else '')})
    dups = pd.DataFrame(dup_rows, columns=['image_id', 'kind', 'copies', 'archives', 'content', 'b0_role'])
    dups.to_csv(OUT_RES / 'c3_duplicate_ids.csv', index=False)
    keys = {k for k, _ in occ}
    e2e_test = set()
    man = ch.e2e_manifest()
    if man is not None:
        e2e_test = set(man[man.role == 'test'].image_id)
    miss_tr = [k for k in train_ids if not {(k, 'pre_png'), (k, 'post_json')} <= set(written)]
    miss_te = [k for k in test_ids if not all((k, kd) in occ for kd in ('pre_png', 'post_png', 'post_json'))]
    c3 = {'n_image_ids_in_archives': len(keys), 'n_files': int(sum(len(v) for v in occ.values())),
          'n_id_kind_with_more_than_one_copy': int(len(dups)),
          'n_copies_identical': int((dups.content == 'identical').sum()),
          'n_copies_different': int((dups.content == 'different').sum()),
          'n_copies_not_compared': int((dups.content == 'not compared').sum()),
          'b0_images_with_conflicting_copies': sorted(conflict & (set(train_ids) | set(test_ids))),
          'e2e_test_scenes_with_conflicting_copies': sorted(conflict & e2e_test),
          'b0_training_scenes_missing_in_archives': len(miss_tr),
          'b0_test_images_missing_in_archives': len(miss_te),
          'archives': [s[3] for s in srcs]}
    c3['ok'] = not c3['b0_images_with_conflicting_copies']
    json.dump(c3, open(OUT_RES / 'c3_summary.json', 'w'), indent=1)
    print('  C3', {k: v for k, v in c3.items() if k != 'archives'}, flush=True)
    # D4 training scenes: every B0 training scene with one consistent copy
    keep = sorted(k for k in train_ids if k not in conflict and (k, 'pre_png') in written and (k, 'post_json') in written)
    if not keep:
        raise RuntimeError('no B0 training scene found in the raw archives')
    t0 = time.time()

    def mk(k):
        pre, js, tg = sdir / f'{k}_pre_png.png', sdir / f'{k}_post_json.json', sdir / f'{k}_tgt.png'
        return {'hazard': train_ids[k], 'image_id': k, 'pre': str(pre), 'tgt': str(tg),
                'n_buildings': _make_target(js, pre, tg)}
    with ThreadPoolExecutor(max_workers=8) as ex:
        SCENES = pd.DataFrame(list(ex.map(mk, keep)))
    SCENES.to_csv(RAW_DIR / 'scenes.csv', index=False)
    SCENES.groupby('hazard').agg(scenes=('image_id', 'size'), buildings=('n_buildings', 'sum')) \
        .reset_index().to_csv(OUT_RES / 'd4_training_scenes.csv', index=False)
    print(f'  {len(SCENES)} training scenes ready ({(time.time() - t0) / 60:.1f} min for the targets): '
          f'{dict(Counter(SCENES.hazard))}', flush=True)
    shutil.rmtree(work, ignore_errors=True)
    json.dump({'version': ADDON_VERSION, 'n': len(SCENES)}, open(marker, 'w'))


# ═══════════════════════════════════════════════════════════════
# [D3] LABEL-GUIDED SOURCE CHOICE, LABELS FROM TRAINING IMAGES
# ═══════════════════════════════════════════════════════════════
def d3_label_guided():
    banner('[D3] label-guided source choice: labels from the target TRAINING images, '
           'chosen model scored on the full test set')
    done_p = OUT_CK / 'd3_done.json'
    done = set(map(tuple, json.load(open(done_p)))) if done_p.exists() else set()
    draws_p = OUT_RES / 'd3_draws.csv'
    old = pd.read_csv(draws_p) if (draws_p.exists() and done) else pd.DataFrame()
    if len(old):                 # rows of a (target, seed) that was cut off are dropped
        old = old[[(t, s) in done for t, s in zip(old.target, old.seed)]]
    store = Preds('d3_candidates')
    for seed in ch.SEEDS:
        todo = [t for t in targets() if (t, seed) not in done]
        if not todo:
            continue
        ms = {h: load_b0(h, seed) for h in ch.HAZARDS}
        for t in todo:
            t0 = time.time()
            srcs = [h for h in ch.HAZARDS if h != t]
            # candidate labelled patches: the B2 shots plus random others, all from training images
            order = b2_shot_order(t, seed)
            rng_c = np.random.RandomState(ch.TEST_SEED + 1 + ch.HAZARDS.index(t))
            cand, cls_idx, b2_idx = [], {}, {}
            for c, ci in ch.CLASS_TO_IDX.items():
                used = set(order[c])
                rest = [p for p in ch.train_pool(t, c) if p not in used]
                extra = ch.take(rest, max(0, D3_CAND_PER_CLASS - len(order[c])), rng_c)
                start = len(cand)
                cand += [(p, ci) for p in order[c] + extra]
                cls_idx[ci] = np.arange(start, len(cand))
                b2_idx[ci] = np.arange(start, start + len(order[c]))
            test_paths = {p for p, _ in ch.test_set(t)}
            assert not ({p for p, _ in cand} & test_paths)
            test_imgs = ch.b0_split(t)[2]
            assert not ({ch.image_of(p) for p, _ in cand} & test_imgs)
            yc, P = predict_many({s: ms[s] for s in srcs}, cand)
            for s in srcs:
                store.put(f'{t}_seed{seed}_{s}', P[s])
            pd.DataFrame({'path': [Path(p).name for p, _ in cand], 'label': yc}).to_csv(
                OUT_RES / 'preds' / f'd3_candidates_{t}_seed{seed}.csv', index=False)
            # scores of every source model on the full test set (saved B0 predictions)
            yt = labels_of(ch.test_set(t))
            full = {}
            for s in srcs:
                pt = np.load(ch.RESULTS_DIR / 'b0_predictions' / f'ResNet50_{s}_seed{seed}.npz')[t]
                full[s] = metrics_x(yt, pt)
            oracle = max(srcs, key=lambda s: full[s]['f1_weighted'])
            rng = np.random.RandomState(seed * 1000 + ch.HAZARDS.index(t))
            rows = []
            for k in D3_SHOTS:
                for d in range(D3_DRAWS):
                    if d == 0:
                        idx = np.concatenate([b2_idx[ci][:k] for ci in range(4)])
                    else:
                        idx = np.concatenate([rng.permutation(cls_idx[ci])[:k] for ci in range(4)])
                    sw = {s: f1_score(yc[idx], P[s][idx], average='weighted', zero_division=0) for s in srcs}
                    sm = {s: f1_score(yc[idx], P[s][idx], average='macro', zero_division=0) for s in srcs}
                    pw, pm = max(srcs, key=sw.get), max(srcs, key=sm.get)
                    rows.append({'target': t, 'seed': seed, 'k': k, 'draw': d, 'n_labelled': int(len(idx)),
                                 'pick_by_weighted': pw, 'pick_by_macro': pm, 'oracle_source': oracle,
                                 'f1_weighted': full[pw]['f1_weighted'], 'f1_macro': full[pw]['f1_macro'],
                                 'f1_macro_present': full[pw]['f1_macro_present'],
                                 'f1_macro_of_macro_pick': full[pm]['f1_macro'],
                                 'f1_macro_present_of_macro_pick': full[pm]['f1_macro_present'],
                                 'hit': int(pw == oracle)})
            old = pd.concat([old, pd.DataFrame(rows)], ignore_index=True)
            old.to_csv(draws_p, index=False)
            done.add((t, seed))
            json.dump(sorted(done), open(done_p, 'w'))
            r = pd.DataFrame(rows).groupby('k').f1_weighted.mean().round(3).to_dict()
            print(f'  {t:11s} seed={seed} label-guided F1w by k {r} ({(time.time() - t0) / 60:.1f} min)', flush=True)
        ch.free(*ms.values())
    if len(old):
        g = old.groupby(['k', 'seed'])[['f1_weighted', 'f1_macro', 'f1_macro_present', 'hit']].mean() \
            .groupby('k').mean().round(4)
        print('\n[D3] mean over targets, draws and seeds\n', g.to_string())


# ═══════════════════════════════════════════════════════════════
# [D1] FEW-SHOT FROM IMAGENET WEIGHTS ALONE
# ═══════════════════════════════════════════════════════════════
def d1_target_only():
    banner('[D1] few-shot from ImageNet weights alone (no pooled base), B2 shots')
    tag = 'd1_target_only'
    rows = load_rows(tag)
    done = {(r['held_out'], r['seed'], r['shots'], r['mode']) for r in rows}
    store = Preds(tag)
    b2 = pd.read_csv(ch.RESULTS_DIR / 'b2_fewshot.csv')
    for seed in ch.SEEDS:
        for t in targets():
            test = ch.test_set(t)
            order = b2_shot_order(t, seed)
            for k in D1_SHOTS:
                shots = [(p, ch.CLASS_TO_IDX[c]) for c in DC for p in order[c][:k]]
                assert not ({p for p, _ in shots} & {p for p, _ in test})
                cnt = ch.per_class_counts(shots)
                ref = b2[(b2.held_out == t) & (b2.seed == seed) & (b2.shots == k) & (b2['mode'] == 'full')]
                if len(ref) and not PF:
                    want = {c: int(ref.iloc[0][f'shots_{c}']) for c in DC}
                    if want != cnt:
                        raise RuntimeError(f'D1 shots for {t} seed {seed} k={k} differ from B2: {cnt} vs {want}')
                for mode in D1_MODES:
                    if (t, seed, k, mode) in done:
                        continue
                    t0 = time.time()
                    if mode == 'imagenet_std':
                        steps = max(1, len(shots) // ch.BATCH) if len(shots) > ch.BATCH else 1
                        ep = max(ch.EPOCHS, math.ceil(D1_STD_MIN_STEPS / steps))
                        m = ch.train_plain(shots, seed, epochs=ep)
                    else:
                        ep = ch.FT_EPOCHS
                        ch.set_seed(seed)
                        base = ch.new_model('ResNet50')
                        m = ch.finetune(base, shots, seed, 'full' if mode == 'imagenet_full' else 'head')
                        ch.free(base)
                    res, pr = evaluate_x(m, test)
                    store.put(f'{t}_seed{seed}_k{k}_{mode}', pr)
                    rows.append({'held_out': t, 'seed': seed, 'shots': k, 'mode': mode, 'epochs': ep,
                                 'n_shots_total': len(shots), **{f'shots_{c}': n for c, n in cnt.items()},
                                 **res, 'minutes': round((time.time() - t0) / 60, 2)})
                    save_rows(tag, rows)
                    print(f'  {t:11s} seed={seed} {k:2d}/class {mode:13s} F1w={res["f1_weighted"]:.4f} '
                          f'F1m={res["f1_macro"]:.4f}', flush=True)
                    ch.free(m)


# ═══════════════════════════════════════════════════════════════
# [D2] MATCHED VOLUME AGAINST EVERY SINGLE SOURCE
# ═══════════════════════════════════════════════════════════════
def matched_sets(seed, target, single):
    """B1's sampling (b1_matched_volume in the main script) with any single source in place of
    the best one; with single = best_source(target) it gives exactly the B1 training sets."""
    sources = [h for h in ch.HAZARDS if h != target]
    q = ch.q_per_source()
    rng = np.random.RandomState(seed)
    spread, one, counts = [], [], []
    for c, ci in ch.CLASS_TO_IDX.items():
        sp = []
        for s in sources:
            sp += [(p, s) for p in ch.take(ch.train_pool(s, c), q, np.random.RandomState(seed * 10 + ch.HAZARDS.index(s)))]
        si = ch.take(ch.train_pool(single, c), ch.BUDGET_PER_CLASS, rng)
        n_c = min(len(sp), len(si))
        sp_idx = sorted(rng.choice(len(sp), n_c, replace=False)) if len(sp) > n_c else range(len(sp))
        sp = [sp[i] for i in sp_idx]
        si = ch.take(si, n_c, rng)
        spread += [(p, ci) for p, _ in sp]
        one += [(p, ci) for p in si]
        mix = Counter(s for _, s in sp)
        counts.append({'held_out': target, 'seed': seed, 'class': c, 'per_class_n': n_c, 'single_source': single,
                       **{f'spread_from_{s}': mix.get(s, 0) for s in sources}})
    return spread, one, pd.DataFrame(counts)


def d2_matched_all():
    banner('[D2] matched-volume control against every single source')
    tag = 'd2_matched_all_sources'
    rows = load_rows(tag)
    done = {(r['arm'], r['held_out'], r['seed'], r['single_source']) for r in rows}
    store = Preds(tag)
    (OUT_RES / 'd2_counts').mkdir(exist_ok=True)
    for seed in ch.SEEDS:
        for t in targets():
            best = ch.best_source(t)
            if not PF:              # the sampling must reproduce B1 for the best source
                _, _, cb = matched_sets(seed, t, best)
                ref = pd.read_csv(ch.RESULTS_DIR / f'b1_counts_{t}_{seed}.csv')
                if cb.per_class_n.tolist() != ref.per_class_n.tolist() or \
                        cb.filter(like='spread_from').values.tolist() != ref.filter(like='spread_from').values.tolist():
                    raise RuntimeError(f'D2 sampling does not reproduce B1 for {t} seed {seed}')
            order = [s for s in ch.HAZARDS if s not in (t, best)] + ([best] if D2_RERUN_BEST else [])
            if PF:
                order = order[:D2_PF_SOURCES]
            test = ch.test_set(t)
            for s in order:
                if all((a, t, seed, s) in done for a in ('spread', 'single')):
                    continue
                spread, one, counts = matched_sets(seed, t, s)
                counts.to_csv(OUT_RES / 'd2_counts' / f'{t}_seed{seed}_{s}.csv', index=False)
                for arm, files in [('spread', spread), ('single', one)]:
                    if (arm, t, seed, s) in done:
                        continue
                    t0 = time.time()
                    m = ch.train_plain(files, seed)
                    res, pr = evaluate_x(m, test)
                    store.put(f'{arm}_{t}_seed{seed}_{s}', pr)
                    rows.append({'arm': arm, 'held_out': t, 'seed': seed, 'single_source': s,
                                 'is_best_source': s == best, 'n_train': len(files),
                                 **ch.per_class_counts(files), **res, 'minutes': round((time.time() - t0) / 60, 2)})
                    save_rows(tag, rows)
                    print(f'  {arm:6s} {t:11s} seed={seed} vs {s:11s} n={len(files):5d} '
                          f'F1w={res["f1_weighted"]:.4f} ({rows[-1]["minutes"]} min)', flush=True)
                    ch.free(m)


# ═══════════════════════════════════════════════════════════════
# [D4] STRONGER LOCALIZER, THEN B7 AGAIN
# ═══════════════════════════════════════════════════════════════
class LocCrops(Dataset):
    """Random 512-pixel crops of the training scenes, read from disk. Crop position, rotation,
    flip and brightness of sample i depend only on (seed, i), so a resumed run sees the same data."""
    def __init__(self, pre, tgt, seed, n, crop, offset=0):
        self.pre, self.tgt, self.seed, self.n, self.crop, self.offset = list(pre), list(tgt), seed, n, crop, offset

    def __len__(self):
        return self.n - self.offset

    def __getitem__(self, i):
        i += self.offset
        rng = np.random.default_rng([self.seed, i])
        k = int(rng.integers(len(self.pre)))
        x = np.asarray(Image.open(self.pre[k]).convert('RGB'))
        t = np.asarray(Image.open(self.tgt[k]))
        H, W = t.shape
        c = self.crop
        if H < c or W < c:
            x = np.pad(x, ((0, max(0, c - H)), (0, max(0, c - W)), (0, 0)))
            t = np.pad(t, ((0, max(0, c - H)), (0, max(0, c - W))))
            H, W = t.shape
        y0, x0 = int(rng.integers(0, H - c + 1)), int(rng.integers(0, W - c + 1))
        x, t = x[y0:y0 + c, x0:x0 + c], t[y0:y0 + c, x0:x0 + c]
        r = int(rng.integers(4))
        x, t = np.rot90(x, r, (0, 1)), np.rot90(t, r, (0, 1))
        if rng.random() < 0.5:
            x, t = x[:, ::-1], t[:, ::-1]
        x = torch.from_numpy(np.ascontiguousarray(x)).permute(2, 0, 1).contiguous()
        t = torch.from_numpy(np.stack([(t & 1) > 0, (t & 2) > 0]).astype(np.uint8))
        return x, t, torch.tensor(float(rng.uniform(0.8, 1.2)))


def train_localizer_all(pre, tgt, seed):
    """Same U-Net, loss, optimizer, learning rate, crop and augmentation as train_localizer() in
    the main script; more scenes and more iterations. The final iteration is kept."""
    ch.set_seed(seed)
    m = ch.to_device(ch.UNet34(pretrained=not ch.NO_PRETRAIN))
    opt = optim.AdamW(m.parameters(), lr=ch.LOC_LR, weight_decay=1e-4)
    step = ch.Stepper(opt)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=LOC2_ITERS)
    part = OUT_CK / 'weights' / f'localizer_all_seed{seed}.partial.pt'
    start = 0
    if part.exists():
        ck = torch.load(part, map_location=ch.DEVICE, weights_only=False)
        m.load_state_dict(ck['model']); opt.load_state_dict(ck['opt']); sched.load_state_dict(ck['sched'])
        if step.scaler is not None and ck.get('scaler'):
            step.scaler.load_state_dict(ck['scaler'])
        start = ck['it']
        print(f'    localizer seed={seed}: resuming at iteration {start}', flush=True)
    ds = LocCrops(pre, tgt, seed, LOC2_ITERS * LOC2_BATCH, LOC2_CROP, offset=start * LOC2_BATCH)
    kw = dict(batch_size=LOC2_BATCH, shuffle=False, drop_last=True, num_workers=ch.NUM_WORKERS, pin_memory=ch.CUDA)
    if ch.NUM_WORKERS > 0:
        kw.update(prefetch_factor=4)
    mean, std = ch._MEAN.to(ch.DEVICE), ch._STD.to(ch.DEVICE)
    m.train()
    it, t0 = start, time.time()
    for xb, tb, bb in DataLoader(ds, **kw):
        X = xb.to(ch.DEVICE, non_blocking=True).float() / 255
        X = X * bb.to(ch.DEVICE).float().view(-1, 1, 1, 1)
        X = (X.clamp(0, 1) - mean) / std
        T = tb.to(ch.DEVICE, non_blocking=True).float()
        with ch.autocast():
            out = m(ch.dev(X))
        step(ch.seg_loss(out.float(), T))
        sched.step()
        it += 1
        if it % LOC2_SAVE_EVERY == 0 and it < LOC2_ITERS:
            tmp = Path(str(part) + '.tmp')
            torch.save({'model': m.state_dict(), 'opt': opt.state_dict(), 'sched': sched.state_dict(), 'it': it,
                        'scaler': step.scaler.state_dict() if step.scaler is not None else None}, tmp)
            os.replace(tmp, part)
            rate = (it - start) / max(time.time() - t0, 1e-6)
            print(f'    localizer seed={seed} iter {it}/{LOC2_ITERS} ({rate:.1f} it/s)', flush=True)
    m.eval()
    if part.exists():
        part.unlink()
    return m


def _d4_get_localizer(train_rows, seed):
    """Replaces get_localizer() of the main script while D4 runs (train_rows is not used:
    the localizer is trained on every B0 training scene in SCENES)."""
    p = OUT_CK / 'weights' / f'localizer_all_seed{seed}.pt'
    if p.exists():
        return ch.load_weights(ch.to_device(ch.UNet34(pretrained=False)), p).eval()
    t0 = time.time()
    m = train_localizer_all(SCENES.pre.tolist(), SCENES.tgt.tolist(), seed)
    ch.save_weights(m, p)
    rows = load_rows('d4_localizer')
    rows.append({'seed': seed, 'n_train_scenes': int(len(SCENES)), 'iters': LOC2_ITERS, 'batch': LOC2_BATCH,
                 'crop': LOC2_CROP, 'lr': ch.LOC_LR,
                 **{f'scenes_{h}': int(n) for h, n in Counter(SCENES.hazard).items()},
                 'minutes': round((time.time() - t0) / 60, 2)})
    save_rows('d4_localizer', rows)
    return m


def d4_end_to_end():
    global SCENES
    banner('[D4] stronger localizer (all B0 training scenes), then the end-to-end block B7 again')
    if ch.ndimage is None:
        raise RuntimeError('scipy missing')
    man = ch.e2e_manifest()
    if man is None:
        raise RuntimeError(f'{ch.E2E_ZIP} not found: B7 test scenes are needed')
    if PF:                       # preflight: the localizer scenes of xbd_e2e.zip, a few iterations
        sdir = OUT_CK.parent / 'pf_scenes'
        sdir.mkdir(parents=True, exist_ok=True)
        rs = []
        for r in man[man.role == 'train'].itertuples():
            tg = sdir / f'{r.image_id}_tgt.png'
            n = _make_target(ch.e2e_path(r, 'json'), ch.e2e_path(r, 'pre'), tg)
            rs.append({'hazard': r.hazard, 'image_id': r.image_id, 'pre': str(ch.e2e_path(r, 'pre')),
                       'tgt': str(tg), 'n_buildings': n})
        SCENES = pd.DataFrame(rs)
    elif SCENES is None or not (RAW_DIR / 'done.json').exists():
        raw_pass()
    e2e_train = set(man[man.role == 'train'].image_id)
    e2e_test = set(man[man.role == 'test'].image_id)
    assert not (set(SCENES.image_id) & e2e_test), 'a test scene is among the localizer scenes'
    for h in ch.HAZARDS:
        assert not (set(SCENES[SCENES.hazard == h].image_id) & ch.b0_split(h)[2]), f'{h}: test image in localizer scenes'
    print(f'  localizer scenes: {len(SCENES)} ({len(set(SCENES.image_id) & e2e_train)} of them were the '
          f'B7 localizer scenes)', flush=True)
    redirect = {'b7_end_to_end': 'd4_b7_end_to_end', 'b7_localizer': 'd4_localizer'}
    orig = (ch.get_localizer, ch.load_rows, ch.save_rows)

    def lr(tag):
        return load_rows(redirect[tag]) if tag in redirect else orig[1](tag)

    def sr(tag, rows):
        if tag in redirect:
            return save_rows(redirect[tag], rows)
        if tag == 'b7_cam_footprint':            # never needed (Grad-CAM does not use the localizer)
            return save_rows('d4_b7_cam_footprint', rows)
        raise RuntimeError(f'the add-on tried to write the main result {tag}')
    ch.get_localizer, ch.load_rows, ch.save_rows = _d4_get_localizer, lr, sr
    try:
        ch.b7_end_to_end()
    finally:
        ch.get_localizer, ch.load_rows, ch.save_rows = orig


# ═══════════════════════════════════════════════════════════════
# [D5] SATELLITE-PRETRAINED BACKBONE (SatlasPretrain) AND ITS IMAGENET CONTROL
# ═══════════════════════════════════════════════════════════════
_SATLAS_SD = None


def satlas_state():
    global _SATLAS_SD
    if _SATLAS_SD is None:
        p = SHARED_W / 'satlas_aerial_swinb_si.pth'
        if not p.exists():
            print('  downloading the SatlasPretrain Aerial_SwinB_SI weights (Hugging Face, allenai) ...', flush=True)
            tmp = Path(str(p) + '.part')
            urllib.request.urlretrieve(SATLAS_URL, tmp)
            os.replace(tmp, p)
        h = hashlib.md5()
        with open(p, 'rb') as f:
            for b in iter(lambda: f.read(1 << 22), b''):
                h.update(b)
        print(f'  Satlas weights {p.stat().st_size / 1e6:.0f} MB, md5 {h.hexdigest()}', flush=True)
        json.dump({'file': p.name, 'md5': h.hexdigest(), 'url': SATLAS_URL}, open(OUT_RES / 'd5_satlas_weights.json', 'w'))
        try:
            _SATLAS_SD = torch.load(p, map_location='cpu', weights_only=True)
        except Exception:
            _SATLAS_SD = torch.load(p, map_location='cpu', weights_only=False)
    return _SATLAS_SD


def swin_features(kind):
    if FAKE_SATLAS:
        return models.swin_v2_t().features, 768
    if kind == 'satlas':
        ch._pip('satlaspretrain-models', 'satlaspretrain_models')
        from satlaspretrain_models.model import Model
        from satlaspretrain_models.utils import Backbone
        mdl = Model(num_channels=3, multi_image=False, backbone=Backbone.SWINB, fpn=False, head=None,
                    num_categories=None, weights=satlas_state())          # strict load: fails on any mismatch
        return mdl.backbone.backbone.features, 1024
    return models.swin_v2_b(weights=models.Swin_V2_B_Weights.IMAGENET1K_V1).features, 1024


class SwinClf(nn.Module):
    """Swin-v2-B trunk + global average pooling + the head of DINOv2Clf (LayerNorm, dropout, linear).
    Satlas expects RGB in [0, 1]; the ImageNet normalization of the shared transforms is undone
    for it. The ImageNet control keeps the ImageNet normalization."""
    def __init__(self, kind, mode):
        super().__init__()
        self.kind, self.mode = kind, mode
        self.features, dim = swin_features(kind)
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Dropout(0.1), nn.Linear(dim, 4))
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        if mode == 'frozen':
            for p in self.features.parameters():
                p.requires_grad = False

    def train(self, mode=True):
        super().train(mode)
        if self.mode == 'frozen':
            self.features.eval()
        return self

    def forward(self, x):
        if self.kind == 'satlas':
            x = x * self.std + self.mean
        f = self.features(x)                       # N, H, W, C
        return self.head(f.mean((1, 2)))


def train_swin(files, seed, kind, mode):
    """The recipe of train_dino() in the main script: AdamW, lr 1e-3 (frozen) or 1e-4 (full),
    weight decay 1e-4, cosine schedule, weighted cross-entropy, batch 32, EPOCHS, last epoch kept."""
    ch.set_seed(seed)
    m = ch.to_device(SwinClf(kind, mode))
    ld = ch.loader(ch.DS(files, ch.TRAIN_TF), ch.BATCH, True, drop_last=len(files) > ch.BATCH, keep=True)
    opt = optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-3 if mode == 'frozen' else 1e-4,
                      weight_decay=1e-4)
    step = ch.Stepper(opt)
    crit = nn.CrossEntropyLoss(weight=ch.class_weights([l for _, l in files]))
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ch.EPOCHS)
    for _ in range(ch.EPOCHS):
        m.train()
        for x, y in ld:
            x, y = ch.dev(x), y.to(ch.DEVICE, non_blocking=True)
            with ch.autocast():
                out = m(x)
            step(crit(out.float(), y))
        sched.step()
    return m


def d5_satellite():
    banner('[D5] SatlasPretrain Aerial Swin-B and ImageNet Swin-B on the six-source pool')
    tag = 'd5_satellite_backbone'
    rows = load_rows(tag)
    done = {(r['kind'], r['mode'], r['held_out'], r['seed']) for r in rows}
    store = Preds(tag)
    tg = targets()[:1] if PF else targets()
    for kind in D5_KINDS:
        for seed in ch.SEEDS:
            for t in tg:
                six = ch.six_source_files(t, seed)
                for mode in D5_MODES:
                    if (kind, mode, t, seed) in done:
                        continue
                    t0 = time.time()
                    m = train_swin(six, seed, kind, mode)
                    res, pr = evaluate_x(m, ch.test_set(t))
                    store.put(f'{kind}_{mode}_{t}_seed{seed}', pr)
                    rows.append({'kind': kind, 'mode': mode, 'held_out': t, 'seed': seed, 'n_train': len(six),
                                 'n_trainable': int(sum(p.numel() for p in m.parameters() if p.requires_grad)),
                                 **res, 'minutes': round((time.time() - t0) / 60, 2)})
                    save_rows(tag, rows)
                    print(f'  {kind:13s} {mode:6s} {t:11s} seed={seed} F1w={res["f1_weighted"]:.4f} '
                          f'F1m={res["f1_macro"]:.4f} ({rows[-1]["minutes"]} min)', flush=True)
                    ch.free(m)


# ═══════════════════════════════════════════════════════════════
# [D6] (OPTIONAL) POOL WITHOUT THE LOWEST-CHTI SOURCE
# ═══════════════════════════════════════════════════════════════
def d6_drop_lowest_chti():
    banner('[D6] six-source pool without the source with the lowest CHTI (CHTI without the target)')
    tag = 'd6_drop_lowest_chti'
    rows = load_rows(tag)
    done = {(r['held_out'], r['seed']) for r in rows}
    store = Preds(tag)
    d = pd.DataFrame(ch.load_rows('b0_benchmark'))
    d = d[(d.arch == 'ResNet50') & d.seed.isin(ch.SEEDS)]
    M = d.groupby(['train_hazard', 'test_hazard']).f1_weighted.mean()
    for seed in ch.SEEDS:
        for t in targets():
            if (t, seed) in done:
                continue
            srcs = [h for h in ch.HAZARDS if h != t]
            chti = {s: float(np.mean([M[(s, j)] / M[(s, s)] for j in srcs if j != s])) for s in srcs}
            drop = min(srcs, key=chti.get)
            keep = [s for s in srcs if s != drop]
            q = ch.BUDGET_PER_CLASS // len(keep)
            files = [f for s in keep for f in ch.load_files(s, q, seed)]
            t0 = time.time()
            m = ch.train_plain(files, seed)
            res, pr = evaluate_x(m, ch.test_set(t))
            store.put(f'{t}_seed{seed}', pr)
            rows.append({'held_out': t, 'seed': seed, 'dropped': drop, 'chti_dropped': round(chti[drop], 4),
                         'n_train': len(files), **res, 'minutes': round((time.time() - t0) / 60, 2)})
            save_rows(tag, rows)
            print(f'  {t:11s} seed={seed} without {drop:11s} F1w={res["f1_weighted"]:.4f}', flush=True)
            ch.free(m)


# ═══════════════════════════════════════════════════════════════
# [SUMMARY] ADDON_SUMMARY.md
# ═══════════════════════════════════════════════════════════════
def _wil(a, b):
    try:
        from scipy.stats import wilcoxon
        a, b = np.asarray(a, float), np.asarray(b, float)
        return float(wilcoxon(a, b).pvalue) if len(a) >= 5 and np.any(a != b) else float('nan')
    except Exception:
        return float('nan')


def _csv(name):
    p = ch.RESULTS_DIR / name
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


def summary():
    banner('[SUMMARY] ADDON_SUMMARY.md')
    L = [f'# CrossHazard add-on results', '',
         f'add-on {ADDON_VERSION}, main script {MAIN_VERSION} (md5 {MAIN_MD5_SEEN}), '
         f'{time.strftime("%Y-%m-%d %H:%M")}, seeds {ch.SEEDS}' + (' (PREFLIGHT, tiny settings)' if PF else ''), '']
    key = {}

    def table(df):
        L.extend(['```', df.to_string(), '```', ''])

    # checks
    L += ['## Checks', '']
    for name in ['check_report.json', 'c3_summary.json']:
        p = OUT_RES / name
        if p.exists():
            r = json.load(open(p))
            if name == 'check_report.json':
                for c in ('C1', 'C4', 'C5', 'C2'):
                    if c in r:
                        v = {k: x for k, x in r[c].items() if k not in ('missing_weights',)}
                        L.append(f'- **{c}**: {json.dumps(v)}')
                        key[c] = v
            else:
                L.append(f'- **C3**: {json.dumps({k: v for k, v in r.items() if k != "archives"})}')
                key['C3'] = r
    L.append('')
    # D3
    p = OUT_RES / 'd3_draws.csv'
    if p.exists():
        d = pd.read_csv(p)
        L += ['## D3 label-guided source choice (labels from target training images, full test set)', '',
              'Mean over targets and draws per seed, then over seeds. Paper (labels drawn from test images): '
              'F1w 0.529 / 0.553 / 0.573 for k = 5 / 10 / 20, macro 0.361 / 0.372 / 0.379, hit 56% at k = 20.', '']
        cols = ['f1_weighted', 'f1_macro', 'f1_macro_present', 'f1_macro_of_macro_pick', 'hit']
        g = d.groupby(['k', 'seed'])[cols].mean().groupby('k').mean().round(4)
        table(g)
        g0 = d[d.draw == 0].groupby(['k', 'seed'])[cols].mean().groupby('k').mean().round(4)
        L.append('Draw 0 only (the B2 shot sets, the labels the fine-tuned models saw):')
        table(g0)
        key['D3'] = g.to_dict()
        b2 = _csv('b2_fewshot.csv')
        if len(b2):
            ft = b2[b2['mode'] == 'full'].groupby(['shots', 'seed'])[['f1_weighted', 'f1_macro']].mean() \
                .groupby('shots').mean().round(4)
            L.append('B2 fine-tuning of the pooled model on the same budgets, for comparison:')
            table(ft)
    # D1
    p = OUT_RES / 'd1_target_only.csv'
    if p.exists():
        d = pd.read_csv(p)
        L += ['## D1 few-shot from ImageNet weights alone (same shots as B2)', '']
        g = d.groupby(['mode', 'shots'])[['f1_weighted', 'f1_macro', 'f1_macro_present']].mean().round(4)
        table(g)
        b2 = _csv('b2_fewshot.csv')
        if len(b2):
            comp = []
            for (mode, k), sub in d.groupby(['mode', 'shots']):
                for ref_mode in ('full', 'head'):
                    r = b2[(b2['mode'] == ref_mode) & (b2.shots == k)][['held_out', 'seed', 'f1_weighted', 'f1_macro']]
                    mm = sub.merge(r, on=['held_out', 'seed'], suffixes=('', '_b2'))
                    if not len(mm):
                        continue
                    comp.append({'d1_mode': mode, 'shots': k, 'pooled_base_mode': ref_mode, 'pairs': len(mm),
                                 'd1_f1w': round(mm.f1_weighted.mean(), 4), 'b2_f1w': round(mm.f1_weighted_b2.mean(), 4),
                                 'b2_minus_d1_w': round((mm.f1_weighted_b2 - mm.f1_weighted).mean(), 4),
                                 'b2_better_pairs': int((mm.f1_weighted_b2 > mm.f1_weighted).sum()),
                                 'p_wilcoxon_w': round(_wil(mm.f1_weighted_b2, mm.f1_weighted), 4),
                                 'b2_minus_d1_macro': round((mm.f1_macro_b2 - mm.f1_macro).mean(), 4),
                                 'p_wilcoxon_macro': round(_wil(mm.f1_macro_b2, mm.f1_macro), 4)})
            if comp:
                L.append('Pooled base (B2) against ImageNet-only start, paired over target-seed pairs:')
                table(pd.DataFrame(comp).set_index(['d1_mode', 'shots', 'pooled_base_mode']))
                key['D1'] = comp
    # D2
    p = OUT_RES / 'd2_matched_all_sources.csv'
    if p.exists():
        d = pd.read_csv(p)
        L += ['## D2 matched volume: six-source spread against every single source', '']
        b1 = _csv('b1_matched_volume.csv')
        allp = []
        for (t, seed, s), g in d.groupby(['held_out', 'seed', 'single_source']):
            a = g.set_index('arm')
            if {'spread', 'single'} <= set(a.index):
                allp.append({'held_out': t, 'seed': seed, 'source': s, 'is_best': bool(a.loc['single', 'is_best_source']),
                             'from': 'D2', 'spread_w': a.loc['spread', 'f1_weighted'], 'single_w': a.loc['single', 'f1_weighted'],
                             'spread_m': a.loc['spread', 'f1_macro'], 'single_m': a.loc['single', 'f1_macro']})
        have_best = {(r['held_out'], r['seed']) for r in allp if r['is_best']}
        if len(b1):
            for (t, seed), g in b1.groupby(['held_out', 'seed']):
                if (t, seed) in have_best or t not in set(d.held_out):
                    continue
                a = g.set_index('arm')
                allp.append({'held_out': t, 'seed': seed, 'source': a.loc['single', 'source'], 'is_best': True,
                             'from': 'B1', 'spread_w': a.loc['spread', 'f1_weighted'], 'single_w': a.loc['single', 'f1_weighted'],
                             'spread_m': a.loc['spread', 'f1_macro'], 'single_m': a.loc['single', 'f1_macro']})
        P = pd.DataFrame(allp)
        if len(P):
            P.to_csv(OUT_RES / 'd2_pairs_with_b1.csv', index=False)
            res = []
            for name, sub in [('all six sources', P), ('the five non-best sources', P[~P.is_best]),
                              ('best source (B1)', P[P.is_best])]:
                if not len(sub):
                    continue
                res.append({'single source': name, 'pairs': len(sub), 'spread_w': round(sub.spread_w.mean(), 4),
                            'single_w': round(sub.single_w.mean(), 4), 'spread_minus_single_w': round((sub.spread_w - sub.single_w).mean(), 4),
                            'spread_wins': int((sub.spread_w > sub.single_w).sum()),
                            'p_wilcoxon_w': round(_wil(sub.spread_w, sub.single_w), 4),
                            'spread_m': round(sub.spread_m.mean(), 4), 'single_m': round(sub.single_m.mean(), 4),
                            'p_wilcoxon_m': round(_wil(sub.spread_m, sub.single_m), 4)})
            table(pd.DataFrame(res).set_index('single source'))
            # per target: mean over seeds and the six sources
            pt = P.assign(diff_w=P.spread_w - P.single_w).groupby('held_out')[['spread_w', 'single_w', 'diff_w']].mean().round(4)
            L.append('Per target (mean over seeds and the six single sources):')
            table(pt)
            # per (target, seed): spread against the mean single source (one value per pair, Wilcoxon over 21)
            ts = P.groupby(['held_out', 'seed'])[['spread_w', 'single_w', 'spread_m', 'single_m']].mean()
            L.append(f'Averaged per target and seed first ({len(ts)} pairs): spread {ts.spread_w.mean():.4f} '
                     f'vs single {ts.single_w.mean():.4f}, p = {_wil(ts.spread_w, ts.single_w):.4f}; '
                     f'macro {ts.spread_m.mean():.4f} vs {ts.single_m.mean():.4f}, p = {_wil(ts.spread_m, ts.single_m):.4f}')
            L.append('')
            key['D2'] = res
    # D4
    p = OUT_RES / 'd4_b7_end_to_end.csv'
    if p.exists():
        new, old = pd.read_csv(p), _csv('b7_end_to_end.csv')
        L += ['## D4 stronger localizer and the end-to-end block again', '']
        if (OUT_RES / 'd4_localizer.csv').exists():
            table(pd.read_csv(OUT_RES / 'd4_localizer.csv'))
        out = []
        for name, df in [('B7 (paper)', old), ('D4 (new localizer)', new)]:
            if not len(df):
                continue
            df = df[df.seed.isin(new.seed.unique()) & df.target.isin(new.target.unique())]
            u = df.drop_duplicates(['seed', 'target'])
            r = {'run': name, 'loc_f1': round(u.loc_f1.mean(), 4), 'loc_precision': round(u.loc_precision.mean(), 4),
                 'loc_recall': round(u.loc_recall.mean(), 4), 'loc_pixel_f1': round(u.loc_pixel_f1.mean(), 4)}
            for sc, lab in [('IN-DOMAIN', 'in'), ('CROSS-DOMAIN', 'cross')]:
                s_ = df[df.scenario == sc]
                for c in ['e2e_f1_weighted', 'e2e_f1_macro', 'matched_f1_weighted', 'oracle_f1_weighted', 'combined_score']:
                    r[f'{c}_{lab}'] = round(s_[c].mean(), 4)
            r['e2e_gap_w'] = round(r['e2e_f1_weighted_in'] - r['e2e_f1_weighted_cross'], 4)
            r['e2e_gap_m'] = round(r['e2e_f1_macro_in'] - r['e2e_f1_macro_cross'], 4)
            r['oracle_gap_w'] = round(r['oracle_f1_weighted_in'] - r['oracle_f1_weighted_cross'], 4)
            out.append(r)
        if out:
            table(pd.DataFrame(out).set_index('run').T)
            key['D4'] = out
        if len(old):
            m = new.merge(old, on=['seed', 'source', 'target'], suffixes=('', '_old'))
            if len(m):
                L.append(f'Oracle (annotated footprints) F1 differs from B7 by at most '
                         f'{(m.oracle_f1_weighted - m.oracle_f1_weighted_old).abs().max():.4f} (must be about 0: '
                         f'same classifiers, same crops).')
                pl = m.drop_duplicates(['seed', 'target']).groupby('target')[['loc_f1_old', 'loc_f1']].mean().round(3)
                L.append('Localizer F1 per target, old and new:')
                table(pl)
                u = m.drop_duplicates(['seed', 'target'])
                gap = m.assign(sc=m.scenario).groupby(['seed', 'target', 'sc']).e2e_f1_weighted.mean().unstack()
                if {'IN-DOMAIN', 'CROSS-DOMAIN'} <= set(gap.columns):
                    gg = (gap['IN-DOMAIN'] - gap['CROSS-DOMAIN']).groupby('target').mean()
                    lf = u.groupby('target').loc_f1.mean()
                    if len(gg) > 2:
                        L.append(f'Pearson r between localizer F1 and the end-to-end gap over targets (new): '
                                 f'{np.corrcoef(lf[gg.index], gg)[0, 1]:.3f}')
                        L.append('')
    # D5
    p = OUT_RES / 'd5_satellite_backbone.csv'
    if p.exists():
        d = pd.read_csv(p)
        L += ['## D5 SatlasPretrain Aerial Swin-B and ImageNet Swin-B, six-source pool', '']
        g = d.groupby(['kind', 'mode'])[['f1_weighted', 'f1_macro', 'f1_macro_present']].mean().round(4)
        table(g)
        b4, b5 = _csv('b4_remedies.csv'), _csv('b5_dinov2.csv')
        comp = []
        if len(b4):
            pool = b4[b4.method == 'pooling_six'][['held_out', 'seed', 'f1_weighted', 'f1_macro']]
            for (kind, mode), sub in d.groupby(['kind', 'mode']):
                mm = sub.merge(pool, on=['held_out', 'seed'], suffixes=('', '_pool'))
                if len(mm):
                    comp.append({'kind': kind, 'mode': mode, 'pairs': len(mm), 'f1w': round(mm.f1_weighted.mean(), 4),
                                 'pooling_resnet50_f1w': round(mm.f1_weighted_pool.mean(), 4),
                                 'minus_pooling_w': round((mm.f1_weighted - mm.f1_weighted_pool).mean(), 4),
                                 'p_w': round(_wil(mm.f1_weighted, mm.f1_weighted_pool), 4),
                                 'minus_pooling_m': round((mm.f1_macro - mm.f1_macro_pool).mean(), 4),
                                 'p_m': round(_wil(mm.f1_macro, mm.f1_macro_pool), 4)})
        if comp:
            L.append('Paired with ResNet50 pooling (B4, same pool, same targets and seeds):')
            table(pd.DataFrame(comp).set_index(['kind', 'mode']))
            key['D5'] = comp
        if len(b5):
            L.append('DINOv2 (B5) for reference: ' + ', '.join(
                f'{m} {g_.f1_weighted.mean():.4f} / {g_.f1_macro.mean():.4f}' for m, g_ in b5.groupby('mode')))
            L.append('')
    # D6
    p = OUT_RES / 'd6_drop_lowest_chti.csv'
    if p.exists():
        d = pd.read_csv(p)
        b4 = _csv('b4_remedies.csv')
        L += ['## D6 pool without the lowest-CHTI source', '']
        if len(b4):
            mm = d.merge(b4[b4.method == 'pooling_six'][['held_out', 'seed', 'f1_weighted', 'f1_macro']],
                         on=['held_out', 'seed'], suffixes=('', '_pool'))
            L.append(f'{len(mm)} pairs: without lowest-CHTI source {mm.f1_weighted.mean():.4f}, all six '
                     f'{mm.f1_weighted_pool.mean():.4f}, p = {_wil(mm.f1_weighted, mm.f1_weighted_pool):.4f}; '
                     f'dropped: {dict(Counter(d.dropped))}')
            L.append('')
    # D7
    p = OUT_RES / 'd7_pooled_std.csv'
    if p.exists():
        d7 = pd.read_csv(p)
        L += ['## D7 start x recipe on the same shots (pooled or ImageNet start; short fine-tuning or standard recipe)', '']
        d1 = pd.read_csv(OUT_RES / 'd1_target_only.csv') if (OUT_RES / 'd1_target_only.csv').exists() else pd.DataFrame()
        b2 = _csv('b2_fewshot.csv')
        cols = ['held_out', 'seed', 'shots', 'f1_weighted', 'f1_macro']
        arms = {'pooled_short (B2 full)': b2[b2['mode'] == 'full'][cols] if len(b2) else None,
                'imagenet_short (D1 imagenet_full)': d1[d1['mode'] == 'imagenet_full'][cols] if len(d1) else None,
                'imagenet_std (D1 imagenet_std)': d1[d1['mode'] == 'imagenet_std'][cols] if len(d1) else None,
                'pooled_std (D7)': d7[cols]}
        tab = []
        for name, a in arms.items():
            if a is None or not len(a):
                continue
            a = a[a.shots.isin(d7.shots.unique())]
            for k, g_ in a.groupby('shots'):
                tab.append({'arm': name, 'shots': k, 'n': len(g_), 'f1_weighted': round(g_.f1_weighted.mean(), 4),
                            'f1_macro': round(g_.f1_macro.mean(), 4)})
        if tab:
            table(pd.DataFrame(tab).set_index(['arm', 'shots']))
        comp = []
        for name in ('imagenet_std (D1 imagenet_std)', 'pooled_short (B2 full)'):
            a = arms.get(name)
            if a is None or not len(a):
                continue
            mm = d7[cols].merge(a, on=['held_out', 'seed', 'shots'], suffixes=('', '_ref'))
            for k, g_ in mm.groupby('shots'):
                comp.append({'d7_vs': name, 'shots': k, 'pairs': len(g_),
                             'd7_minus_ref_w': round((g_.f1_weighted - g_.f1_weighted_ref).mean(), 4),
                             'd7_better_pairs': int((g_.f1_weighted > g_.f1_weighted_ref).sum()),
                             'p_w': round(_wil(g_.f1_weighted, g_.f1_weighted_ref), 4),
                             'd7_minus_ref_m': round((g_.f1_macro - g_.f1_macro_ref).mean(), 4),
                             'p_m': round(_wil(g_.f1_macro, g_.f1_macro_ref), 4)})
        if comp:
            L.append('D7 paired with the other arms over target-seed pairs:')
            table(pd.DataFrame(comp).set_index(['d7_vs', 'shots']))
            key['D7'] = comp
        bb = d7.drop_duplicates(['held_out', 'seed'])
        L.append(f'Pooled base reproduced: mean F1w {bb.base_f1_weighted.mean():.4f} against B2 base '
                 f'{bb.b2_base_f1_weighted.mean():.4f}, largest difference '
                 f'{(bb.base_f1_weighted - bb.b2_base_f1_weighted).abs().max():.4f}')
        L.append('')
        L.append('Per target, weighted F1 at each budget (mean over seeds):')
        table(d7.pivot_table(index='held_out', columns='shots', values='f1_weighted').round(4))
    # errors and status
    errs = ERRORS + (json.load(open(OUT_RES / 'addon_errors.json')) if (OUT_RES / 'addon_errors.json').exists() else [])
    L += ['## Status', '', '```', status(quiet=True), '```', '']
    if errs:
        L += ['## Errors', ''] + [f'- {e}' for e in errs] + ['']
    (OUT_RES / 'ADDON_SUMMARY.md').write_text('\n'.join(L))
    json.dump(key, open(OUT_RES / 'addon_key_numbers.json', 'w'), indent=1, default=str)
    print('\n'.join(L))


# ═══════════════════════════════════════════════════════════════
# [D7] POOLED BASE + THE STANDARD RECIPE ON THE SAME SHOTS (addon1.1)
# ═══════════════════════════════════════════════════════════════
def std_epochs(n_files):
    """Epochs of D1's imagenet_std: EPOCHS, or more so that there are at least D1_STD_MIN_STEPS steps."""
    steps = max(1, n_files // ch.BATCH) if n_files > ch.BATCH else 1
    return max(ch.EPOCHS, math.ceil(D1_STD_MIN_STEPS / steps))


def train_from(m, files, seed, epochs):
    """train_plain() of the main script, line for line, except that it starts from the given model
    (here the pooled base) instead of new ImageNet weights: Adam lr LR, weight decay 1e-4, cosine
    schedule, weighted cross-entropy, batch BATCH, BatchNorm trained, final epoch kept."""
    ch.set_seed(seed)
    ld = ch.loader(ch.DS(files, ch.TRAIN_TF), ch.BATCH, True, drop_last=len(files) > ch.BATCH, keep=True)
    opt = optim.Adam(m.parameters(), lr=ch.LR, weight_decay=1e-4)
    step = ch.Stepper(opt)
    crit = nn.CrossEntropyLoss(weight=ch.class_weights([l for _, l in files]))
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    for _ in range(epochs):
        m.train()
        for x, y in ld:
            x, y = ch.dev(x), y.to(ch.DEVICE, non_blocking=True)
            with ch.autocast():
                out = m(x)
            step(crit(out.float(), y))
        sched.step()
    return m


def d7_pooled_std():
    banner('[D7] pooled base (as B2) trained on the B2 shots with the standard recipe (as D1 imagenet_std)')
    tag = 'd7_pooled_std'
    rows = load_rows(tag)
    done = {(r['held_out'], r['seed'], r['shots']) for r in rows}
    store = Preds(tag)
    b2 = _csv('b2_fewshot.csv')
    for seed in ch.SEEDS:
        for t in targets():
            if all((t, seed, k) in done for k in D1_SHOTS):
                continue
            test = ch.test_set(t)
            t0 = time.time()
            base = ch.train_plain(ch.six_source_files(t, seed), seed)          # exactly the B2 base
            r0, _ = evaluate_x(base, test)
            ref0 = b2[(b2.held_out == t) & (b2.seed == seed) & (b2.shots == 0)] if len(b2) else b2
            b2_0 = float(ref0.iloc[0].f1_weighted) if len(ref0) else float('nan')
            base_min = round((time.time() - t0) / 60, 2)
            print(f'  {t:11s} seed={seed} pooled base F1w={r0["f1_weighted"]:.4f} (B2 base {b2_0:.4f})', flush=True)
            order = b2_shot_order(t, seed)
            for k in D1_SHOTS:
                if (t, seed, k) in done:
                    continue
                shots = [(p, ch.CLASS_TO_IDX[c]) for c in DC for p in order[c][:k]]
                assert not ({p for p, _ in shots} & {p for p, _ in test})
                cnt = ch.per_class_counts(shots)
                ref = b2[(b2.held_out == t) & (b2.seed == seed) & (b2.shots == k) & (b2['mode'] == 'full')] if len(b2) else b2
                if len(ref) and not PF:
                    want = {c: int(ref.iloc[0][f'shots_{c}']) for c in DC}
                    if want != cnt:
                        raise RuntimeError(f'D7 shots for {t} seed {seed} k={k} differ from B2: {cnt} vs {want}')
                t1 = time.time()
                ep = std_epochs(len(shots))
                m = train_from(copy.deepcopy(base), shots, seed, ep)
                res, pr = evaluate_x(m, test)
                store.put(f'{t}_seed{seed}_k{k}_pooled_std', pr)
                rows.append({'held_out': t, 'seed': seed, 'shots': k, 'mode': 'pooled_std', 'epochs': ep,
                             'n_shots_total': len(shots), **{f'shots_{c}': n for c, n in cnt.items()},
                             'base_f1_weighted': r0['f1_weighted'], 'base_f1_macro': r0['f1_macro'],
                             'b2_base_f1_weighted': b2_0, 'base_minutes': base_min,
                             **res, 'minutes': round((time.time() - t1) / 60, 2)})
                save_rows(tag, rows)
                print(f'  {t:11s} seed={seed} {k:2d}/class pooled_std    F1w={res["f1_weighted"]:.4f} '
                      f'F1m={res["f1_macro"]:.4f}', flush=True)
                ch.free(m)
            ch.free(base)


# ═══════════════════════════════════════════════════════════════
# STATUS, BUNDLE, PHASES, PREFLIGHT, MAIN
# ═══════════════════════════════════════════════════════════════
def status(quiet=False):
    n_t, n_s = len(targets()), len(ch.SEEDS)
    d3 = json.load(open(OUT_CK / 'd3_done.json')) if (OUT_CK / 'd3_done.json').exists() else []
    d2_src = (D2_PF_SOURCES if PF else 5 + int(D2_RERUN_BEST))
    lines = [('D3', len(d3), n_t * n_s),
             ('D1', len(load_rows('d1_target_only')), n_t * n_s * len(D1_SHOTS) * len(D1_MODES)),
             ('D2', len(load_rows('d2_matched_all_sources')), n_t * n_s * d2_src * 2),
             ('D4 loc', len(load_rows('d4_localizer')), n_s),
             ('D4 B7', len(load_rows('d4_b7_end_to_end')), len(ch.HAZARDS) ** 2 * n_s),
             ('D5', len(load_rows('d5_satellite_backbone')), (1 if PF else n_t) * n_s * len(D5_KINDS) * len(D5_MODES))]
    lines.append(('D7', len(load_rows('d7_pooled_std')), n_t * n_s * len(D1_SHOTS)))
    if RUN_ADDON.get('D6'):
        lines.append(('D6', len(load_rows('d6_drop_lowest_chti')), n_t * n_s))
    s = '\n'.join(f'  {a:7s} {b:4d}/{c:<4d} done' for a, b, c in lines)
    if not quiet:
        print('STATUS (add-on)\n' + s, flush=True)
    return s


def bundle():
    """Zips results_revision/addon/ (and this script) to global_damage/addon_bundle.zip."""
    code_dir = OUT_RES / 'code'
    code_dir.mkdir(exist_ok=True)
    if '__file__' in globals() and Path(__file__).exists():
        shutil.copy(__file__, code_dir / 'crosshazard_addon.py')
    tmp = ch.LOCAL / 'addon_bundle.zip'
    with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED) as z:
        for p in sorted(OUT_RES.rglob('*')):
            if p.is_file():
                z.write(p, p.relative_to(OUT_RES.parent))
    dst = ch.DRIVE_DIR / ('addon_bundle_preflight.zip' if PF else 'addon_bundle.zip')
    shutil.copy(tmp, dst)
    print(f'Bundle: {dst} ({tmp.stat().st_size / 1e6:.1f} MB)')


PHASES = [('CHECK', lambda: check_block()), ('RAW', lambda: raw_pass()), ('D3', lambda: d3_label_guided()),
          ('D1', lambda: d1_target_only()), ('D2', lambda: d2_matched_all()), ('D4', lambda: d4_end_to_end()),
          ('D5', lambda: d5_satellite()), ('D6', lambda: d6_drop_lowest_chti()),
          ('D7', lambda: d7_pooled_std()), ('SUMMARY', lambda: summary()),
          ('BUNDLE', lambda: bundle())]


def run_phases(strict=False, only=None):
    for name, fn in PHASES:
        if only is not None and name not in only:
            continue
        if not RUN_ADDON.get(name, True) or (name == 'RAW' and not RUN_ADDON.get('D4', True)):
            continue
        t0 = time.time()
        try:
            fn()
        except SystemExit:
            raise
        except Exception as e:
            if strict:
                raise
            traceback.print_exc()
            ERRORS.append({'phase': name, 'error': f'{type(e).__name__}: {e}', 'time': time.strftime('%Y-%m-%d %H:%M')})
            json.dump(ERRORS, open(OUT_RES / 'addon_errors.json', 'w'), indent=1)
            print(f'!!! {name} stopped with an error; the other phases go on. Run the cell again later to retry it.')
        print(f'--- {name} finished in {(time.time() - t0) / 60:.1f} min', flush=True)
        if not strict and name.startswith('D'):
            status()


PF_CH = dict(EPOCHS=1, FT_EPOCHS=1, SEEDS=[42], BUDGET_PER_CLASS=48, E2E_MAX_TEST_PER_HAZARD=1,
             E2E_MAX_TRAIN_PER_HAZARD=2, CAM_MAX_PER_HAZARD=4)
PF_ADDON = dict(D3_DRAWS=3, D3_CAND_PER_CLASS=24, D3_SHOTS=[5], D1_SHOTS=[5], D1_STD_MIN_STEPS=2,
                LOC2_ITERS=4, LOC2_BATCH=2, LOC2_CROP=256, LOC2_SAVE_EVERY=2)


def preflight():
    """Every phase once with tiny settings, in a scratch folder (RAW is tested through the
    localizer scenes of xbd_e2e.zip, so the archives are not read twice)."""
    global PF, OUT_CK, OUT_RES, SCENES
    marker = OUT_CK / 'preflight_ok.json'
    if marker.exists() and json.load(open(marker)).get('version') == ADDON_VERSION:
        print('Add-on preflight already passed for this version.')
        return True
    banner('ADD-ON PREFLIGHT: every phase once with tiny settings (about 10 minutes)')
    root = ch.LOCAL / 'addon_preflight'
    shutil.rmtree(root, ignore_errors=True)
    saved_ch = {k: getattr(ch, k) for k in PF_CH}
    saved_ad = {k: globals()[k] for k in PF_ADDON}
    saved = (OUT_CK, OUT_RES, SCENES, list(ERRORS))
    for k, v in PF_CH.items():
        setattr(ch, k, v)
    globals().update(PF_ADDON)
    OUT_CK, OUT_RES, SCENES, PF = root / 'ckpt', root / 'results', None, True
    ensure_dirs()
    ok = True
    try:
        run_phases(strict=True, only=['CHECK', 'D3', 'D1', 'D2', 'D4', 'D5', 'D6', 'D7', 'SUMMARY'])
    except BaseException:
        traceback.print_exc()
        ok = False
    finally:
        for k, v in saved_ch.items():
            setattr(ch, k, v)
        globals().update(saved_ad)
        OUT_CK, OUT_RES, SCENES, PF = saved[0], saved[1], saved[2], False
        ERRORS[:] = saved[3]
        ensure_dirs()
    if ok:
        json.dump({'version': ADDON_VERSION, 'time': time.strftime('%Y-%m-%d %H:%M')}, open(marker, 'w'))
        print('\nADD-ON PREFLIGHT PASSED, starting the real run.\n')
    return ok


def main():
    ensure_dirs()
    if getattr(sys.stdout, '_is_tee', False):
        sys.stdout = sys.stdout.stream
    sys.stdout = ch._Tee(sys.stdout, OUT_RES / 'addon_log.txt')
    try:
        print(f'\n##### CrossHazard add-on {ADDON_VERSION}, main {MAIN_VERSION} ({MAIN_PATH}, md5 {MAIN_MD5_SEEN}), '
              f'started {time.strftime("%Y-%m-%d %H:%M")}')
        if not ch.DATA_ROOT.exists():
            raise SystemExit(f'Data folder not found: {ch.DATA_ROOT}')
        ch.ensure_dirs()
        ch.HAZARDS = ch.get_hazards()
        print('Hazards:', ch.HAZARDS, '| seeds', ch.SEEDS, '| device', ch.DEVICE)
        if len(ch.HAZARDS) != 7:
            print('WARNING: expected 7 hazard folders')
        status()
        if ADDON_PREFLIGHT and not preflight():
            print('\nADD-ON PREFLIGHT FAILED. Nothing was written to the real add-on results. Send the error above.')
            return
        T0 = time.time()
        try:
            run_phases()
        except SystemExit as e:
            print(f'\n!!! {e}')
            return
        print(f'\nADD-ON FINISHED in {(time.time() - T0) / 3600:.1f} h. Results: {OUT_RES}')
        if ERRORS:
            print('Phases with errors (run the cell again to retry them):', ERRORS)
    finally:
        if getattr(sys.stdout, '_is_tee', False):
            sys.stdout = sys.stdout.stream


if __name__ == '__main__':
    main()
