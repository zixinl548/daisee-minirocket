import os
import numpy as np
from sktime.transformations.panel.rocket import MiniRocketMultivariate
from sklearn.linear_model import RidgeClassifierCV
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             f1_score, cohen_kappa_score, confusion_matrix)

R = os.path.join(os.environ.get("PROJECT_ROOT", "."), "au_out/arrays")
ALPHAS = np.logspace(-3, 3, 10)
CH = open(f"{R}/channels.txt").read().split()

Xs, ys, clips = [], [], []
for s in ['train', 'val', 'test']:
    Xs.append(np.load(f"{R}/X_{s}.npy"))
    ys.append(np.load(f"{R}/y_{s}.npy"))
    clips += open(f"{R}/clips_{s}.txt").read().split()
X = np.nan_to_num(np.concatenate(Xs)).astype(np.float32)
y = np.concatenate(ys)
g = np.array([c[:6] for c in clips])
print(f"X {X.shape}  y {np.bincount(y)}  subjects {len(set(g))}", flush=True)

for c in ['gaze_yaw', 'gaze_pitch']:
    i = CH.index(c)
    n = int((np.abs(X[:, i, :]) > 90).sum())
    X[:, i, :] = np.clip(X[:, i, :], -90, 90)
    print(f"clip {c}: {n} frames -> +/-90", flush=True)

INT  = [c for c in CH if c.endswith('_intensity')]
BIN  = [c for c in CH if c.startswith('au_') and not c.endswith('_intensity')]
POSE = ['pitch', 'yaw', 'roll']
GAZE = ['gaze_yaw', 'gaze_pitch']

SETS = [('ALL29',    CH,                            ['balanced', None]),
        ('AU24',     INT + BIN,                     ['balanced']),
        ('INT12',    INT,                           ['balanced']),
        ('BIN12',    BIN,                           ['balanced']),
        ('POSE3',    POSE,                          ['balanced']),
        ('GAZE2',    GAZE,                          ['balanced']),
        ('AU4ONLY',  ['au_4_intensity', 'au_4'],    ['balanced'])]

TASKS = [('4class', np.ones(len(y), bool), y,                       0.25),
         ('3class', y < 3,                 y,                       1/3),
         ('binary', np.ones(len(y), bool), (y > 0).astype(np.int64), 0.5)]

sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
folds = list(sgkf.split(X, y, groups=g))
res, cms = {}, {}

for sname, cols, weights in SETS:
    idx = [CH.index(c) for c in cols]
    print(f"\n{'='*64}\n{sname}  ({len(idx)} channels)\n{'='*64}", flush=True)

    for k, (tr, te) in enumerate(folds):
        Xtr, Xte = X[tr][:, idx, :], X[te][:, idx, :]
        mu = Xtr.mean(axis=(0, 2), keepdims=True)
        sd = Xtr.std(axis=(0, 2), keepdims=True)
        sd[sd == 0] = 1.0
        Xtr = (Xtr - mu) / sd
        Xte = (Xte - mu) / sd

        mv = MiniRocketMultivariate(num_kernels=10000, random_state=0)
        Ftr = np.asarray(mv.fit_transform(Xtr), dtype=np.float32)
        Fte = np.asarray(mv.transform(Xte),     dtype=np.float32)

        for tname, mask, yy, _ in TASKS:
            mtr, mte = mask[tr], mask[te]
            t, labs = yy[te][mte], np.unique(yy[mask])
            for w in weights:
                wn = 'bal' if w == 'balanced' else 'raw'
                clf = RidgeClassifierCV(alphas=ALPHAS, class_weight=w)
                clf.fit(Ftr[mtr], yy[tr][mtr])
                p = clf.predict(Fte[mte])
                d = dict(acc=accuracy_score(t, p),
                         bal=balanced_accuracy_score(t, p),
                         f1 =f1_score(t, p, average='macro', zero_division=0),
                         qwk=cohen_kappa_score(t, p, weights='quadratic',
                                               labels=labs))
                res.setdefault((sname, tname, wn), []).append(d)
                cms.setdefault((sname, tname, wn), []).append(
                    confusion_matrix(t, p, labels=labs))
                print(f"  fold{k} {tname:7s} {wn:3s}  acc {d['acc']:.4f}  "
                      f"bal {d['bal']:.4f}  F1 {d['f1']:.4f}  "
                      f"QWK {d['qwk']:.4f}", flush=True)

    print(f"\n--- {sname} 汇总 (mean +/- SD over 5 folds) ---", flush=True)
    print(f"{'task':8s} {'w':4s} {'accuracy':>17s} {'balanced':>17s} "
          f"{'macroF1':>17s} {'QWK':>17s}", flush=True)
    for tname, _, _, _ in TASKS:
        for w in weights:
            wn = 'bal' if w == 'balanced' else 'raw'
            v = res[(sname, tname, wn)]
            def ms(key):
                a = np.array([x[key] for x in v])
                return f"{a.mean():.4f}+/-{a.std(ddof=1):.4f}"
            print(f"{tname:8s} {wn:4s} {ms('acc'):>17s} {ms('bal'):>17s} "
                  f"{ms('f1'):>17s} {ms('qwk'):>17s}", flush=True)

print("\n\n############ 全部通道集 x 任务，balanced accuracy ############")
print(f"{'set':10s} {'nch':>4s} {'4class':>17s} {'3class':>17s} {'binary':>17s}")
for sname, cols, _ in SETS:
    row = []
    for tname, _, _, _ in TASKS:
        a = np.array([x['bal'] for x in res[(sname, tname, 'bal')]])
        row.append(f"{a.mean():.4f}+/-{a.std(ddof=1):.4f}")
    print(f"{sname:10s} {len(cols):4d} " + " ".join(f"{v:>17s}" for v in row))

print("\n############ 五折合并混淆矩阵 ############")
for key in cms:
    print(f"\n{key[0]}  {key[1]}  class_weight={key[2]}")
    print(sum(cms[key]))
