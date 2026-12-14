'''
CREATED BY:     BAYARJAVKHLAN BYAMBADORJ
DESCRIPTION:     THIS IS A BACKBONE NOTEBOOK FOR EVERY EXPERIMENT 
'''
# === CONFIGURATION === #

# libraries
import random, os
import numpy as np
import pandas as pd 

import time
from datetime import date

import torch 
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import torchvision.transforms.v2 as transforms

from PIL import Image
import timm
from timm.utils import ModelEmaV2

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, accuracy_score, f1_score, cohen_kappa_score, confusion_matrix

import matplotlib.pyplot as plt

seed = 1
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
np.random.seed(seed)
random.seed(seed)

EPOCHS = 10
IMG_SIZE = (600,600)
BATCH_SIZE = 32

# MODELs
MODEL = 'convnext_tiny'
MODEL_TYPE = 'dcp' # rgb - 3 channel, dcp - 4 channel, cap - 4 channel, seg - 8 channel, merged - 10 channel
TASK = 'regression' # regression, classification
HOLDOUT = 'random' # random, station, time
SEG_LUT = torch.tensor([3,3,2,2,2,4,4,4,1,1,0,4,4,4,4,4,4,4,4]) # cityscapes 19 classes -> sky, vegetation, building, road, other
NG = 5

# HYPERPARAMETERS
BACKBONE_LR = 1e-4
HEAD_LR = 1e-3
WEIGHT_DECAY = 1e-3
HEAD_DROPOUT = 0.3
DROP_PATH_RATE = 0.1
PATIENCE = 4

input_path = '/kaggle/input/datasets/steppelabs/pm25v-final-dataset/PM2.5V_final_dataset' 
output_path = f'/kaggle/working/{MODEL}_{MODEL_TYPE}_output'
os.makedirs(output_path, exist_ok=True)

match MODEL_TYPE:
    case 'rgb':
        print("RGB configuration set")
        train_metadata_path = f"{input_path}/train/metadata.csv"
        test_metadata_path  = f"{input_path}/test/metadata.csv"
        org_train_metadata  = f"{input_path}/train/metadata.csv"
        org_test_metadata   = f"{input_path}/train/metadata.csv"
        IN_CH = 3
        MEAN = [0.485, 0.456, 0.406]
        STD  = [0.229, 0.224, 0.225]
        MODEL_PREFIX = "MODEL_BASE_RGB"

    case 'dcp':
        print("DCP configuration set")
        train_metadata_path = f"{input_path}/train/metadata_dcp.csv"
        test_metadata_path  = f"{input_path}/test/metadata_dcp.csv"
        org_train_metadata  = f"{input_path}/train/metadata.csv"
        org_test_metadata   = f"{input_path}/train/metadata.csv"
        IN_CH = 4
        MEAN = [0.485, 0.456, 0.406, 0.318915]
        STD  = [0.229, 0.224, 0.225, 0.266157]
        MODEL_PREFIX = "MODEL_A_DCP"

    case 'cap':
        print("CAP configuration set")
        train_metadata_path = f"{input_path}/train/metadata_cap.csv"
        test_metadata_path  = f"{input_path}/test/metadata_cap.csv"
        org_train_metadata  = f"{input_path}/train/metadata.csv"
        org_test_metadata   = f"{input_path}/train/metadata.csv"
        IN_CH = 4
        MEAN = [0.485, 0.456, 0.406, 0.356216]
        STD  = [0.229, 0.224, 0.225, 0.148393]
        MODEL_PREFIX = "MODEL_B_CAP"

    case 'seg':
        print("SEG configuration set")
        train_metadata_path = f"{input_path}/train/metadata.csv"
        test_metadata_path  = f"{input_path}/test/metadata.csv"
        org_train_metadata  = f"{input_path}/train/metadata.csv"
        org_test_metadata   = f"{input_path}/train/metadata.csv"
        train_seg_metadata_path   = f"{input_path}/train/train_seg_fractions.csv"
        test_seg_metadata_path   = f"{input_path}/test/test_seg_fractions.csv"
        IN_CH = 3 + NG
        MEAN = [0.485, 0.456, 0.406] + [0.0] * NG
        STD  = [0.229, 0.224, 0.225] + [1.0] * NG
        MODEL_PREFIX = "MODEL_C_SEG"

    case 'merged':
        print("Merged configuration set")
        train_metadata_path = f"{input_path}/train/metadata_merged.csv"
        test_metadata_path  = f"{input_path}/test/metadata_merged.csv"
        org_train_metadata  = f"{input_path}/train/metadata.csv"
        org_test_metadata   = f"{input_path}/train/metadata.csv"
        train_seg_metadata_path   = f"{input_path}/train/train_seg_fractions.csv"
        test_seg_metadata_path   = f"{input_path}/test/test_seg_fractions.csv"
        IN_CH = 5 + NG
        MEAN = [0.485, 0.456, 0.406, 0.318915, 0.356216] + [0.0] * NG
        STD  = [0.229, 0.224, 0.225, 0.266157, 0.148393] + [1.0] * NG
        MODEL_PREFIX = "MODEL_D_MERGED"

    case _:
        raise ValueError(f"Unknown MODEL_TYPE: {MODEL_TYPE}")

print(f"EPOCHS       : {EPOCHS}")
print(f"TASK         : {TASK}")
print(f"MODEL_TYPE   : {MODEL_TYPE}")
print(f"HOLDOUT      : {HOLDOUT}")
print(f"IN_CH        : {IN_CH}")
print(f"IMG_SIZE     : {IMG_SIZE}")
print(f"MEAN         : {MEAN}")
print(f"STD          : {STD}")

# === CLASS DEFINITIONS === #

class MachineLearningModel(nn.Module):
    def __init__(self, name, in_chans=3, head_dropout=0.3,
                 drop_path_rate=0.1, y_mean=0.0, pretrained=True, n_out=1):
        super().__init__()
        self.backbone = timm.create_model(
            name, pretrained=pretrained, in_chans=in_chans,
            num_classes=0, global_pool='avg', drop_path_rate=drop_path_rate)
        self.head = nn.Sequential(
            nn.Dropout(head_dropout),
            nn.Linear(self.backbone.num_features, n_out))
        nn.init.zeros_(self.head[1].weight)
        nn.init.constant_(self.head[1].bias, y_mean)   # start at the mean log-PM2.5

    def forward(self, x):
        o = self.head(self.backbone(x))
        return o.squeeze(1) if o.shape[1] == 1 else o

class PM25Dataset(Dataset):
    def __init__(self, df, input_path, img_size, mean, std,
                 model_type='rgb', train=False, log_target=True, task='regression', bins=None):

        if model_type not in ('rgb', 'dcp', 'cap', 'seg', 'merged'):
            raise ValueError(f"Unknown model_type: {model_type}")

        self.df = df.reset_index(drop=True)
        self.input_path = input_path
        self.use_dcp = model_type in ('dcp', 'merged')
        self.use_cap = model_type in ('cap', 'merged')
        self.use_seg = model_type in ('seg', 'merged')

        y = self.df['pm25'].values.astype('float32')
        self.targets = torch.tensor(np.digitize(y, bins[1:-1]), dtype=torch.long) if task == 'classification' else torch.tensor(np.log1p(y) if log_target else y)

        # Applied on the stacked tensor, so all channels get the same crop/flip
        if train:
            self.tf = transforms.Compose([
                transforms.RandomResizedCrop(img_size, scale=(0.5, 1.0),
                                             ratio=(0.9, 1.1), antialias=True),
                transforms.RandomHorizontalFlip(),
            ])
        else:
            self.tf = transforms.Resize(img_size, antialias=True)

        self.norm = transforms.Normalize(mean, std)

    def __len__(self):
        return len(self.df)

    def _load_map(self, rel_path):
        arr = np.load(os.path.join(self.input_path, rel_path)).astype(np.float32)
        t = torch.from_numpy(arr)
        return t.unsqueeze(0) if t.ndim == 2 else t   # (1, H, W)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        img_path = os.path.join(self.input_path, row['split'], 'images', row['filename'])
        img = Image.open(img_path).convert('RGB')
        chans = [transforms.functional.pil_to_tensor(img).float() / 255.0]
        h, w = chans[0].shape[-2:]

        for use, col in ((self.use_dcp, 'dcp_path'), (self.use_cap, 'cap_path')):
            if use:
                m = self._load_map(row[col])
                if m.shape[-2:] != (h, w):
                    m = transforms.functional.resize(m, [h, w], antialias=True)
                chans.append(m)

        if self.use_seg:
            m = torch.from_numpy(np.array(Image.open(os.path.join(self.input_path, row['split'], 'seg', os.path.splitext(row['filename'])[0] + '.png')))).long()
            g = SEG_LUT[m].to(torch.uint8).unsqueeze(0)
            if g.shape[-2:] != (h, w):
                g = transforms.functional.resize(g, [h, w], interpolation=transforms.InterpolationMode.NEAREST)
            chans.append((g == torch.arange(NG, dtype=torch.uint8).view(-1, 1, 1)).float())

        x = torch.cat(chans, dim=0)
        x = self.tf(x)
        x = self.norm(x)   # len(mean) must equal IN_CH

        return x, self.targets[idx]

# === LOGGER FUNCTION === #

model_name = f"{TASK}_{MODEL_TYPE}_{MODEL}_{HOLDOUT}_{IMG_SIZE}_{date.today()}"

log_path = f"{output_path}/log_{model_name}.txt"

def log(msg=""):
    print(msg)
    with open(log_path, "a") as f:
        f.write(str(msg) + "\n")

open(log_path, "w").close()  

log(f"RUN          : {model_name} | seed {seed}")
log(f"MODEL        : {MODEL} | MODEL_TYPE {MODEL_TYPE} | IN_CH {IN_CH} | TASK {TASK} | HOLDOUT {HOLDOUT}")
log(f"IMG_SIZE     : {IMG_SIZE} | BATCH_SIZE {BATCH_SIZE} | EPOCHS {EPOCHS} | PATIENCE {PATIENCE}")
log(f"BACKBONE_LR  : {BACKBONE_LR} | HEAD_LR {HEAD_LR} | WD {WEIGHT_DECAY}")
log(f"HEAD_DROPOUT : {HEAD_DROPOUT} | DROP_PATH {DROP_PATH_RATE}")
log(f"MEAN         : {MEAN}")
log(f"STD          : {STD}")

# === SOFT BALANCED SAMPLING === #

train_df = pd.read_csv(train_metadata_path).assign(split='train')
test_full = pd.read_csv(test_metadata_path).assign(split='test')
org_train_df = pd.read_csv(org_train_metadata).assign(split="train")
org_test_df  = pd.read_csv(org_test_metadata).assign(split="test")

if HOLDOUT == 'random':
    val_df, test_df = train_test_split(test_full, test_size=0.5, random_state=42)
else:
    full = pd.concat([org_train_df, org_test_df], ignore_index=True)
    if HOLDOUT == 'station':
        st = full['station_id'].value_counts().sample(frac=1, random_state=42)
        grp = pd.Series(np.digitize(st.cumsum() / len(full), [0.8, 0.9], right=True), index=st.index)
        k = full['station_id'].map(grp).values
    else:
        r = pd.to_datetime(full['captured_at'], errors='coerce').rank(method='first', na_option='bottom') / len(full)
        k = np.digitize(r, [0.8, 0.9], right=True)
    train_df, val_df, test_df = [full[k == i] for i in range(3)]

# ==========================================
# 1. PM2.5 BINNING
# ==========================================

targets = train_df["pm25"].to_numpy()
bins = [0, 25, 50, 75, 100, 150, 200, 300, np.inf]

bin_indices = np.digitize(
    targets,
    bins[1:-1]
)

# Number of samples in each bin
bin_counts = np.bincount(
    bin_indices,
    minlength=len(bins) - 1
)
N_CLASSES = len(bins) - 1Би 

# ==========================================
# 2. SOFT BALANCING WEIGHTS
# ==========================================

# Inverse square root frequency
bin_weights = 1.0 / np.sqrt(
    np.maximum(bin_counts, 1)
)

# Assign weight to each sample
sample_weights = bin_weights[bin_indices]

# ==========================================
# 3. WEIGHTED RANDOM SAMPLER
# ==========================================

sampler = WeightedRandomSampler(
    weights=torch.as_tensor(
        sample_weights,
        dtype=torch.double
    ),
    num_samples=len(train_df),
    replacement=True
)

# ==========================================
# 4. DATASETS
# ==========================================

train_ds = PM25Dataset(
    train_df,
    input_path,
    IMG_SIZE,
    MEAN,
    STD,
    model_type=MODEL_TYPE,
    train=True,
    task=TASK,
    bins=bins
)

val_ds = PM25Dataset(
    val_df,
    input_path,
    IMG_SIZE,
    MEAN,
    STD,
    model_type=MODEL_TYPE,
    task=TASK,
    bins=bins
)

test_ds = PM25Dataset(
    test_df,
    input_path,
    IMG_SIZE,
    MEAN,
    STD,
    model_type=MODEL_TYPE,
    task=TASK,
    bins=bins
)

# ==========================================
# 5. DATA LOADERS
# ==========================================

train_loader = DataLoader(
    train_ds,
    batch_size=BATCH_SIZE,
    sampler=sampler,
    num_workers=2,
    pin_memory=True,
    drop_last=True
)

val_loader = DataLoader(
    val_ds,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=2,
    pin_memory=True
)

test_loader = DataLoader(
    test_ds,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=2,
    pin_memory=True
)

# ==========================================
# 6. LOGGING
# ==========================================

log(f"Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")
log(f"PM2.5 mean tr/va/te {train_df.pm25.mean():.1f}/{val_df.pm25.mean():.1f}/{test_df.pm25.mean():.1f}")

for i in range(len(bin_counts)):
    log(
        f"Bin {bins[i]} - {bins[i+1]} | "
        f"Count: {bin_counts[i]} | "
        f"Weight: {bin_weights[i]:.6f}"
    )

log(f"Total samples: {len(sample_weights)}")
log(f"Sampling weights sum: {sample_weights.sum():.4f}")

device = 'cuda'

y_mean = float(np.log1p(train_df['pm25'].values).mean())
model = MachineLearningModel(MODEL, in_chans=IN_CH,
                          head_dropout=HEAD_DROPOUT,
                          drop_path_rate=DROP_PATH_RATE,
                          y_mean=y_mean if TASK == 'regression' else 0.0,
                          n_out=1 if TASK == 'regression' else N_CLASSES).to(device)

ema = ModelEmaV2(model, decay=0.998)
opt = torch.optim.AdamW([
    {'params': model.backbone.parameters(), 'lr': BACKBONE_LR},
    {'params': model.head.parameters(),     'lr': HEAD_LR},
], weight_decay=WEIGHT_DECAY)

sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
scaler = torch.amp.GradScaler('cuda')
crit = nn.SmoothL1Loss() if TASK == 'regression' else nn.CrossEntropyLoss()

NAMES = ('R2', 'RMSE', 'MAE') if TASK == 'regression' else ('F1', 'Acc', 'QWK')
DEC = (4, 2, 2) if TASK == 'regression' else (4, 4, 4)
def fmt(m): return " ".join(f"{n} {v:.{d}f}" for n, v, d in zip(NAMES, m, DEC))

def predict_log(loader, m, tta=False):
    m.eval(); preds, ys = [], []
    f = (lambda o: o.softmax(1)) if TASK == 'classification' else (lambda o: o)
    with torch.no_grad(), torch.autocast('cuda'):
        for x, y in loader:
            x = x.to(device)
            p = f(m(x).float())
            if tta:
                p = (p + f(m(torch.flip(x, dims=[3])).float())) / 2
            preds.append(p.cpu()); ys.append(y)
    return torch.cat(preds).numpy(), torch.cat(ys).numpy()

def score(out, y):
    if TASK == 'regression':
        p, t = np.expm1(out), np.expm1(y)
        return r2_score(t, p), np.sqrt(mean_squared_error(t, p)), mean_absolute_error(t, p)
    c = out.argmax(1)
    return f1_score(y, c, average='macro', zero_division=0), accuracy_score(y, c), cohen_kappa_score(y, c, weights='quadratic')

def evaluate(loader, m):
    return score(*predict_log(loader, m))

best, bad = -1e9, 0
t0 = time.time()

log("Training has started ...")
for ep in range(EPOCHS):
    ep_t = time.time()
    model.train(); tot = 0

    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        opt.zero_grad()

        with torch.autocast('cuda'):
            loss = crit(model(x), y)

        scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        ema.update(model)
        tot += loss.item()

    sched.step()

    v = evaluate(val_loader, ema.module)
    saved = ""
    if v[0] > best:
        best, bad = v[0], 0
        torch.save(ema.module.state_dict(), f"{output_path}/best_ema_{model_name}.pt")
        saved = " *saved*"
    else:
        bad += 1

    log(f"ep{ep} loss {tot/len(train_loader):.4f} | val: {fmt(v)} "
        f"| lr {opt.param_groups[0]['lr']:.2e}/{opt.param_groups[1]['lr']:.2e} "
        f"| {time.time()-ep_t:.0f}s{saved}")

    if bad >= PATIENCE:
        log(f"Early stopping at ep{ep} (no val {NAMES[0]} improvement for {PATIENCE} epochs)")
        break

log(f"Training done | best val {NAMES[0]} {best:.4f} | total {(time.time()-t0)/60:.1f} min")

ema.module.load_state_dict(torch.load(f"{output_path}/best_ema_{model_name}.pt"))
best_model = ema.module

log("\n===== FINAL EVAL (best EMA checkpoint) =====")
for tta in (False, True):
    pv, yv = predict_log(val_loader,  best_model, tta)
    pt, yt = predict_log(test_loader, best_model, tta)
    v, t_ = score(pv, yv), score(pt, yt)
    log(f"TTA={tta} | VAL  {fmt(v)}")
    log(f"TTA={tta} | TEST {fmt(t_)}")

if TASK == 'classification':
    log(f"TEST confusion matrix (rows true, columns predicted)\n{pd.DataFrame(confusion_matrix(yt, pt.argmax(1), labels=range(N_CLASSES))).to_string()}")

# save TTA predictions for the seed ensemble
pv, yv = predict_log(val_loader,  best_model, tta=True)
pt, yt = predict_log(test_loader, best_model, tta=True)
np.save(f"{output_path}/p_val_{model_name}_seed{seed}.npy",  pv)
np.save(f"{output_path}/p_test_{model_name}_seed{seed}.npy", pt)
np.save(f"{output_path}/y_val_{TASK}_{HOLDOUT}.npy", yv); np.save(f"{output_path}/y_test_{TASK}_{HOLDOUT}.npy", yt)
log(f"Saved predictions + log -> {output_path}")
