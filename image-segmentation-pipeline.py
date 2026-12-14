"""
PM25Vision SEMANTIC SEGMENTATION MAPS
CREATED BY: BAYARJAVKHLAN BYAMBADORJIIN
"""
import os, time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from transformers import SegformerForSemanticSegmentation

# ==== CONFIG ==== # 

ROOT       = '/kaggle/input/datasets/bayarjavkhlanb/pm25v-modified/PM2.5V_dataset'  
OUT        = '/kaggle/working/segmentation'
SPLITS     = ['train', 'test']
IMG_DIR    = 'images'                                      
MODEL_ID   = 'nvidia/segformer-b2-finetuned-cityscapes-1024-1024'
INFER_SIZE = (512, 512)   # (H, W) fed to the model
SAVE_SIZE  = (400, 400)   # (H, W) of the saved masks 
BATCH_SIZE = 32
NUM_WORKERS = min(4, os.cpu_count() or 2)
WRITE_THREADS = 4
FLUSH_EVERY = 50          

device = 'cuda'
torch.backends.cudnn.benchmark = True

MEAN = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1) * 255
STD  = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1) * 255


class ImgDS(Dataset):
    def __init__(self, paths, size):
        self.paths, self.size = paths, size

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert('RGB').resize(
            (self.size[1], self.size[0]), Image.BILINEAR)
        return torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1), i   # uint8 CHW


def list_images(split):
    d = f'{ROOT}/{split}/{IMG_DIR}'
    exts = ('.jpg', '.jpeg', '.png')
    return sorted(f for f in os.listdir(d)
                  if f.lower().endswith(exts) and not f.startswith('._'))


def save_mask(arr, path):
    Image.fromarray(arr).save(path, compress_level=1)

model = SegformerForSemanticSegmentation.from_pretrained(MODEL_ID).to(device).eval().half()

id2label = model.config.id2label

NC = len(id2label)

class_cols = [f'seg_{id2label[i]}'.replace(' ', '_') for i in range(NC)]
print(f'model {MODEL_ID} | {NC} classes')

t_all = time.time()

for split in SPLITS:

    mask_dir = f'{OUT}/{split}/seg'
    os.makedirs(mask_dir, exist_ok=True)
    csv_path = f'{OUT}/{split}_seg_fractions.csv'

    files = list_images(split)
    
    done = set()
    
    if os.path.exists(csv_path):
        done = set(pd.read_csv(csv_path, usecols=['filename'])['filename'])
        done = {f for f in done if os.path.exists(f"{mask_dir}/{os.path.splitext(f)[0]}.png")}
        
    todo = [f for f in files if f not in done]
    
    print(f'[{split}] total {len(files)} | done {len(done)} | todo {len(todo)}')
    
    if not todo:
        continue

    ds = ImgDS([f'{ROOT}/{split}/{IMG_DIR}/{f}' for f in todo], INFER_SIZE)
    dl = DataLoader(ds, BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
                    pin_memory=True, prefetch_factor=4, persistent_workers=False)

    pool, futs, rows = ThreadPoolExecutor(WRITE_THREADS), [], []
    
    header = not os.path.exists(csv_path)
    
    t0 = time.time()

    def flush():
        global rows, header, futs
        
        for fu in futs:
            fu.result()
            
        futs = []
        
        if rows:
            pd.DataFrame(rows).to_csv(csv_path, mode='a', header=header, index=False)
            header = False
            rows = []

    with torch.inference_mode():
    
        for b, (x, idx) in enumerate(dl):
        
            x = x.to(device, non_blocking=True).half()
            x = (x - MEAN.half()) / STD.half()

            logits = model(pixel_values=x).logits                      # (B, NC, H/4, W/4)
            logits = F.interpolate(logits, size=SAVE_SIZE, mode='bilinear', align_corners=False)
            pred = logits.argmax(1)                                    # (B, H, W) int64

            B = pred.shape[0]
            off = torch.arange(B, device=device).view(B, 1, 1) * NC
            cnt = torch.bincount((pred + off).flatten(), minlength=B * NC).view(B, NC).float()
            frac = (cnt / (SAVE_SIZE[0] * SAVE_SIZE[1])).cpu().numpy()

            masks = pred.to(torch.uint8).cpu().numpy()
            
            for j in range(B):
            
                fn = todo[idx[j].item()]
                futs.append(pool.submit(save_mask, masks[j],
                                        f"{mask_dir}/{os.path.splitext(fn)[0]}.png"))
                rows.append({'filename': fn, **dict(zip(class_cols, frac[j].round(5)))})

            if (b + 1) % FLUSH_EVERY == 0:
            
                flush()
                n = (b + 1) * BATCH_SIZE
                
                print(f'[{split}] {n}/{len(todo)} | {n / (time.time() - t0):.1f} img/s')

    flush()
    pool.shutdown()
    print(f'[{split}] done in {(time.time() - t0) / 60:.1f} min')

print(f'ALL DONE in {(time.time() - t_all) / 60:.1f} min -> {OUT}')




