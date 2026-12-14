"""
DESCRIPTION:
MODEL:           B
DATASET:         PM2.5V
IMAGE_ALGORITHM: CAP
CREATED_AT:      2026.09.30
CREATED_BY:      BYAMBADORJIIN BAYARJAVKHLAN
"""

# libraries 
import numpy as np
import cv2
from pathlib import Path

# Diretctories
input_path =  Path("./input")
output_path = Path("./output")

# Global variables

# PS: THETA PARAMETERS ARE TAKEN FROM PAPER
#     NO REGRESSION IMPLEMENTED. SOON TO BE

THETA_1 = 0.121779
THETA_2 = 0.959710
THETA_3 = 0.780245
depth_channels = {} # DARK CHANNELS DICTIONARY

# Functions
# === LOAD IMAGES === #
def load_images(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)

    if img is None:
        raise FileNotFoundError(f"Failed to load image at path: {path}")        

    img = cv2.resize(img, (800,600), interpolation=cv2.INTER_LINEAR)
    return img 

# === COLOR ATTENUATION PRIOR ALOGRITHM === #
# PS: ONLY DEPTH SCENES ARE FOUND. 
#     NO IMAGE RECOVERIES MADE DURING THIS PROCESS
def scene_depth(img: np.ndarray) -> np.ndarray:
    hsv_img = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    hsv_img = hsv_img[:, :, :2]
    S_norm = hsv_img[:, :, 0] / 255.0
    V_norm = hsv_img[:, :, 1] / 255.0

    depth = THETA_1 + THETA_2 * V_norm - THETA_3 * S_norm
    d_min = depth.min()
    d_max = depth.max()

    if d_max > d_min:
        d_norm = (depth - d_min) / (d_max - d_min)
    else:
        d_norm = np.zeros_like(depth, dtype=np.float64)

    return d_norm

# Iteration through files
for file_path in input_path.iterdir():
    if file_path.is_file():
        print(f"Reading: {file_path.name}")
        img = load_images(str(file_path))
        sd = scene_depth(img)
        depth_channels[file_path.name] = sd 

        # DEBUG 
        sd_display = sd * 255
        sd_display = sd_display.astype(np.uint8)
        cv2.imshow(f"{file_path.name}", sd)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

# Saving depth channels as .npy
np.save(f"{output_path}/model_b_cap.npy", depth_channels)
print("CAP Conversion done !")
