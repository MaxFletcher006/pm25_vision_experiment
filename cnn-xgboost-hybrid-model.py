#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import os, random, time, warnings
import numpy as np, pandas as pd
import torch, torch.nn.functional as F
import timm, xgboost as xgb
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from tqdm.auto import tqdm
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
warnings.filterwarnings("ignore")

# ---------------- CONFIG ----------------
SEED       = 42
MODEL_TYPE = 'rgb'                      # rgb | dcp | cap | merged | dcp-only | cap-only
ARCH       = 'efficientnet_b3.ra2_in1k'
IMG        = 320                        
POOL       = 'avg'                      # 'avg' (1536-d) | 'catavgmax' (3072-d)
FLIP_TTA   = True                       # extract flipped features too (2x train rows, avg preds at test)
USE_META   = False                      # True = add station/time/geo columns to XGBoost (see note below)
BATCH      = 128
NW         = min(4, os.cpu_count() or 2)

input_path  = '/kaggle/input/datasets/bayarjavkhlanb/pm25v-modified/PM2.5V_dataset'
output_path = '/kaggle/working/model_output'
os.makedirs(output_path, exist_ok=True)

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
use_cuda = torch.cuda.is_available()
device   = torch.device('cuda' if use_cuda else 'cpu')
torch.backends.cudnn.benchmark = True

# ---------------- CHANNEL SETUP ----------------
MODES = {  # metadata file, use_rgb, extra maps
    'rgb':      ('metadata.csv',        True,  []),
    'dcp':      ('metadata_dcp.csv',    True,  ['dcp']),
    'cap':      ('metadata_cap.csv',    True,  ['cap']),
    'merged':   ('metadata_merged.csv', True,  ['dcp', 'cap']),
    'dcp-only': ('metadata_dcp.csv',    False, ['dcp']),
    'cap-only': ('metadata_cap.csv',    False, ['cap']),
}
MAPS = {'dcp': ('dcp_path', 0.318915, 0.266157), 'cap': ('cap_path', 0.356216, 0.148393)}
meta_file, use_rgb, maps = MODES[MODEL_TYPE]
MEAN = ([0.485, 0.456, 0.406] if use_rgb else []) + [MAPS[m][1] for m in maps]
STD  = ([0.229, 0.224, 0.225] if use_rgb else []) + [MAPS[m][2] for m in maps]
IN_CH = len(MEAN)

# ---------------- DATA ----------------
train_df = pd.read_csv(f"{input_path}/train/{meta_file}")
full_test_df = pd.read_csv(f"{input_path}/test/{meta_file}")
val_df, test_df = train_test_split(full_test_df, test_size=0.5, random_state=42)
print(f"{MODEL_TYPE} | in_ch={IN_CH} | train/val/test = {len(train_df)}/{len(val_df)}/{len(test_df)}")

class PM25Images(Dataset):
    """Returns float16 [0,1] tensor (C,IMG,IMG). Normalisation happens on GPU."""

    def __init__(self, df, split):
        self.img_paths = [f"{input_path}/{split}/images/{f}" for f in df['filename']]
        self.map_paths = {m: [f"{input_path}/{p}" for p in df[MAPS[m][0]]] for m in maps}

    def __len__(self): 
        return len(self.img_paths)

    def __getitem__(self, i):
        chans = []

        if use_rgb:
            im = Image.open(self.img_paths[i]).convert('RGB').resize((IMG, IMG), Image.BILINEAR)
            chans.append(torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).float() / 255.0)

        for m in maps:
            a = torch.from_numpy(np.load(self.map_paths[m][i]).astype(np.float32))[None, None]
            a = F.interpolate(a, size=(IMG, IMG), mode='bilinear', antialias=True, align_corners=False)[0]
            chans.append(a)

        return torch.cat(chans, 0).half()


# In[ ]:


# backbone = timm.create_model(ARCH, pretrained=True, in_chans=IN_CH,
#                              num_classes=0, global_pool=POOL).to(device).eval()

# backbone = backbone.to(memory_format=torch.channels_last)
# for p in backbone.parameters(): p.requires_grad = False

# mean_t = torch.tensor(MEAN, device=device).view(1, -1, 1, 1)
# std_t  = torch.tensor(STD,  device=device).view(1, -1, 1, 1)

# @torch.inference_mode()

# def extract(df, split):
#     key = f"{output_path}/feat_{MODEL_TYPE}_{ARCH}_{IMG}_{POOL}_{split}_{len(df)}"
#     if os.path.exists(key + ".npz"):
#         z = np.load(key + ".npz"); print(f"{split}: loaded cache"); return z['x'], (z['xf'] if FLIP_TTA else None)

#     dl = DataLoader(PM25Images(df, split), batch_size=BATCH, shuffle=False, num_workers=NW,
#                     pin_memory=use_cuda, prefetch_factor=4)

#     xs, xfs = [], []

#     for xb in tqdm(dl, desc=split):
#         x = ((xb.to(device, non_blocking=True).float() - mean_t) / std_t).contiguous(memory_format=torch.channels_last)

#         with torch.autocast('cuda', dtype=torch.float16, enabled=use_cuda):
#             xs.append(backbone(x).float().cpu())
#             if FLIP_TTA: xfs.append(backbone(x.flip(3)).float().cpu())

#     X  = torch.cat(xs).numpy()
#     Xf = torch.cat(xfs).numpy() if FLIP_TTA else np.zeros((0,), np.float32)
#     np.savez(key + ".npz", x=X, xf=Xf)
#     return X, (Xf if FLIP_TTA else None)

# t0 = time.time()

# Xtr, Xtr_f = extract(train_df, 'train')
# Xva, Xva_f = extract(val_df,   'test')
# Xte, Xte_f = extract(test_df,  'test')
# print(f"features: {Xtr.shape} | {time.time()-t0:.0f}s")

# del backbone; torch.cuda.empty_cache()   # free GPU for XGBoost


# In[ ]:


FEAT_TAG = '_ms'   # add this to RUN_ID: replace {POOL} with {POOL}{FEAT_TAG}

ms = timm.create_model(ARCH, pretrained=True, in_chans=IN_CH, features_only=True,
                       out_indices=(1, 2, 3, 4)).to(device).eval().to(memory_format=torch.channels_last)
print("stage channels:", ms.feature_info.channels())   # B3: [32, 48, 136, 384]

@torch.inference_mode()
def extract_ms(df, split):
    key = f"{output_path}/featms_{MODEL_TYPE}_{ARCH}_{IMG}_{split}_{len(df)}"
    if os.path.exists(key + ".npz"):
        z = np.load(key + ".npz"); print(f"{split}: loaded cache"); return z['x'], (z['xf'] if FLIP_TTA else None)
    dl = DataLoader(PM25Images(df, split), batch_size=BATCH, shuffle=False, num_workers=NW,
                    pin_memory=use_cuda, prefetch_factor=4)
    def feats(x):
        outs = [f.float() for f in ms(x)]
        return torch.cat([torch.cat([f.mean((2, 3)), f.std((2, 3))], 1) for f in outs], 1)
    xs, xfs = [], []
    for xb in tqdm(dl, desc=f"ms-{split}"):
        x = ((xb.to(device, non_blocking=True).float() - mean_t) / std_t).contiguous(memory_format=torch.channels_last)
        with torch.autocast('cuda', dtype=torch.float16, enabled=use_cuda):
            xs.append(feats(x).cpu())
            if FLIP_TTA: xfs.append(feats(x.flip(3)).cpu())
    X  = torch.cat(xs).numpy()
    Xf = torch.cat(xfs).numpy() if FLIP_TTA else np.zeros((0,), np.float32)
    np.savez(key + ".npz", x=X, xf=Xf)
    return X, (Xf if FLIP_TTA else None)

Mtr, Mtr_f = extract_ms(train_df, 'train')
Mva, Mva_f = extract_ms(val_df,   'test')
Mte, Mte_f = extract_ms(test_df,  'test')

# append to the final-layer features
Xtr, Xva, Xte = [np.hstack([a, b]) for a, b in [(Xtr, Mtr), (Xva, Mva), (Xte, Mte)]]
if FLIP_TTA:
    Xtr_f, Xva_f, Xte_f = [np.hstack([a, b]) for a, b in [(Xtr_f, Mtr_f), (Xva_f, Mva_f), (Xte_f, Mte_f)]]
print("new feature shape:", Xtr.shape)   # (8298, 2736)

del ms; torch.cuda.empty_cache()


# In[ ]:


ytr = train_df['pm25'].values.astype(np.float32)
yva = val_df['pm25'].values.astype(np.float32)
yte = test_df['pm25'].values.astype(np.float32)

# ---- optional metadata columns (station / time / geo)
if USE_META:
    cats = pd.Categorical(train_df['station_id']).categories
    def meta(df):
        t = pd.to_datetime(df['captured_at'].values, errors='coerce', utc=True)
        m = pd.DataFrame({c: pd.to_numeric(df[c].values, errors='coerce')
                          for c in ['longitude', 'latitude', 'camera_angle', 'quality_score']})
        m['hour'], m['month'], m['dow'], m['doy'] = t.hour, t.month, t.dayofweek, t.dayofyear
        m['station_id'] = pd.Categorical(df['station_id'].values, categories=cats)
        return m
    def build(X, df):
        f = pd.DataFrame(X, columns=[f"f{i}" for i in range(X.shape[1])])
        return pd.concat([f, meta(df).reset_index(drop=True)], axis=1)
else:
    def build(X, df): return X

def stack(X, Xf, df):  # original + flipped rows
    return (build(np.concatenate([X, Xf]), pd.concat([df, df])) if FLIP_TTA else build(X, df))

Dtr_X = stack(Xtr, Xtr_f, train_df); Dtr_y = np.log1p(np.tile(ytr, 2 if FLIP_TTA else 1))
Dva_X = stack(Xva, Xva_f, val_df);   Dva_y = np.log1p(np.tile(yva, 2 if FLIP_TTA else 1))

dtr = xgb.QuantileDMatrix(Dtr_X, Dtr_y, enable_categorical=USE_META)
dva = xgb.QuantileDMatrix(Dva_X, Dva_y, ref=dtr, enable_categorical=USE_META)

params = dict(
    objective='reg:squarederror', eval_metric='rmse',
    tree_method='hist', device='cuda' if use_cuda else 'cpu', max_bin=256,
    learning_rate=0.03, max_depth=6, min_child_weight=3,
    subsample=0.8, colsample_bytree=0.5, reg_lambda=1.0, seed=SEED,
)

params['eval_metric'] = ['mae', 'rmse']     
hist = {}
booster = xgb.train(params, dtr, num_boost_round=3000,
                    evals=[(dtr, 'train'), (dva, 'val')], evals_result=hist,
                    early_stopping_rounds=100, verbose_eval=100)

print("best iter:", booster.best_iteration)

def predict(X, Xf, df):
    def p(A, d): return booster.predict(xgb.QuantileDMatrix(build(A, d), ref=dtr, enable_categorical=USE_META),
                                        iteration_range=(0, booster.best_iteration + 1))
    lp = (p(X, df) + p(Xf, df)) / 2 if FLIP_TTA else p(X, df)
    return np.clip(np.expm1(lp), 0, None)

def report(name, y, p):
    print(f"{name}: R2={r2_score(y, p):.4f}  RMSE={mean_squared_error(y, p)**.5:.2f}  MAE={mean_absolute_error(y, p):.2f}")

pva, pte = predict(Xva, Xva_f, val_df), predict(Xte, Xte_f, test_df)
report("val ", yva, pva); report("test", yte, pte)


# In[ ]:


import matplotlib.pyplot as plt

best = booster.best_iteration
n_it = len(hist['val']['rmse'])
n    = len(yva)

# val metrics on the ORIGINAL scale at ~40 checkpoints (flip rows averaged if FLIP_TTA)
ks = np.unique(np.linspace(10, n_it, 40, dtype=int))
r2s, rmses, maes = [], [], []
for k in ks:
    lp = booster.predict(dva, iteration_range=(0, int(k)))
    if FLIP_TTA: lp = (lp[:n] + lp[n:]) / 2
    p = np.clip(np.expm1(lp), 0, None)
    r2s.append(r2_score(yva, p)); rmses.append(mean_squared_error(yva, p) ** .5); maes.append(mean_absolute_error(yva, p))

fig, ax = plt.subplots(2, 2, figsize=(14, 9))

# (1) loss: RMSE on log1p target
ax[0, 0].plot(hist['train']['rmse'], label='train'); ax[0, 0].plot(hist['val']['rmse'], label='val')
ax[0, 0].axvline(best, ls='--', c='gray', label=f'best={best}')
ax[0, 0].set(title='Loss: RMSE (log1p target)', xlabel='boosting round'); ax[0, 0].legend()

# (2) MAE on log1p target
ax[0, 1].plot(hist['train']['mae'], label='train'); ax[0, 1].plot(hist['val']['mae'], label='val')
ax[0, 1].axvline(best, ls='--', c='gray')
ax[0, 1].set(title='MAE (log1p target)', xlabel='boosting round'); ax[0, 1].legend()

# (3) val R2 / RMSE / MAE on original scale
ax[1, 0].plot(ks, r2s, c='tab:green', label='val R²'); ax[1, 0].set_ylabel('R²')
ax[1, 0].axvline(best, ls='--', c='gray')
a2 = ax[1, 0].twinx()
a2.plot(ks, rmses, c='tab:red', label='val RMSE'); a2.plot(ks, maes, c='tab:orange', label='val MAE'); a2.set_ylabel('µg/m³')
ax[1, 0].set(title='Val metrics (original PM2.5 scale)', xlabel='boosting round')
h1, l1 = ax[1, 0].get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels()
ax[1, 0].legend(h1 + h2, l1 + l2, loc='center right')

# (4) predicted vs actual (val, best iteration)
ax[1, 1].scatter(yva, pva, s=6, alpha=.35)
lim = [0, max(yva.max(), pva.max())]
ax[1, 1].plot(lim, lim, 'r--', lw=1)
ax[1, 1].set(title=f'Val: pred vs actual (R²={r2_score(yva, pva):.3f})', xlabel='actual PM2.5', ylabel='predicted PM2.5')

plt.tight_layout()
plt.savefig(f"{output_path}/xgb_diagnostics.png", dpi=150)
plt.show()
print(f"best round {best} | val R²={r2_score(yva, pva):.4f} RMSE={mean_squared_error(yva, pva)**.5:.2f} MAE={mean_absolute_error(yva, pva):.2f}")


# In[ ]:


import json, shutil
from datetime import datetime

RUN_ID = (f"{datetime.now():%Y%m%d_%H%M%S}_{MODEL_TYPE}_{ARCH.split('.')[0]}_{IMG}"
          f"_{POOL}_{'flip' if FLIP_TTA else 'noflip'}_{'meta' if USE_META else 'img'}"
          f"_d{params['max_depth']}_lr{params['learning_rate']}")
run_dir = f"{output_path}/runs"; os.makedirs(run_dir, exist_ok=True)
base = f"{run_dir}/{RUN_ID}"

def metrics(y, p):
    return dict(R2=r2_score(y, p), RMSE=mean_squared_error(y, p) ** .5, MAE=mean_absolute_error(y, p))

res = {'val': metrics(yva, pva), 'test': metrics(yte, pte)}

# same metrics without flip-TTA (original images only) for comparison
if FLIP_TTA:
    def p_single(X, df):
        d = xgb.QuantileDMatrix(build(X, df), ref=dtr, enable_categorical=USE_META)
        return np.clip(np.expm1(booster.predict(d, iteration_range=(0, booster.best_iteration + 1))), 0, None)
    res['val_noTTA']  = metrics(yva, p_single(Xva, val_df))
    res['test_noTTA'] = metrics(yte, p_single(Xte, test_df))

# ---- 1) summary
cfg = dict(MODEL_TYPE=MODEL_TYPE, ARCH=ARCH, IMG=IMG, POOL=POOL, FLIP_TTA=FLIP_TTA, USE_META=USE_META,
           BATCH=BATCH, SEED=SEED, n_features=int(Dtr_X.shape[1]),
           n_train_rows=int(len(Dtr_y)), n_val=len(yva), n_test=len(yte))
with open(f"{base}_summary.txt", "w") as f:
    f.write(f"RUN_ID: {RUN_ID}\n\n[CONFIG]\n")
    for k, v in cfg.items(): f.write(f"{k}: {v}\n")
    f.write("\n[XGB PARAMS]\n")
    for k, v in params.items(): f.write(f"{k}: {v}\n")
    f.write(f"\nbest_iteration: {booster.best_iteration}\nrounds_run: {len(hist['val']['rmse'])}\n")
    f.write("\n[METRICS, original PM2.5 scale]\n")
    for split, m in res.items():
        f.write(f"{split:<11} R2={m['R2']:.4f}  RMSE={m['RMSE']:.2f}  MAE={m['MAE']:.2f}\n")
    f.write(f"\n[LAST-ROUND LOG1P LOSS]\ntrain_rmse: {hist['train']['rmse'][-1]:.5f}\nval_rmse: {hist['val']['rmse'][-1]:.5f}\n")
    f.write(f"val_rmse_at_best: {hist['val']['rmse'][booster.best_iteration]:.5f}\n")

# ---- 2) per-round curves (log1p scale) + checkpoint metrics (original scale)
curves = pd.DataFrame({
    'round': np.arange(len(hist['val']['rmse'])),
    'train_rmse_log': hist['train']['rmse'], 'val_rmse_log': hist['val']['rmse'],
    'train_mae_log':  hist['train']['mae'],  'val_mae_log':  hist['val']['mae']})
curves.to_csv(f"{base}_curves.txt", sep="\t", index=False)
pd.DataFrame({'round': ks, 'val_R2': r2s, 'val_RMSE': rmses, 'val_MAE': maes}) \
  .to_csv(f"{base}_val_checkpoints.txt", sep="\t", index=False)

# ---- 3) predictions (for later error analysis / ensembling)
pd.DataFrame({'filename': test_df['filename'].values, 'y_true': yte, 'y_pred': pte}) \
  .to_csv(f"{base}_test_predictions.txt", sep="\t", index=False)

# ---- 4) json (easy to load later when comparing runs) + plot copy
with open(f"{base}_metrics.json", "w") as f:
    json.dump(dict(run_id=RUN_ID, config=cfg, params={k: str(v) for k, v in params.items()},
                   best_iteration=int(booster.best_iteration), metrics=res), f, indent=2)
if os.path.exists(f"{output_path}/xgb_diagnostics.png"):
    shutil.copy(f"{output_path}/xgb_diagnostics.png", f"{base}_diagnostics.png")

print("saved:", *sorted(os.listdir(run_dir))[-6:], sep="\n  ")

