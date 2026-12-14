"""
DESCRIPTION:
MODEL:           A
DATASET:         PM2.5V
IMAGE_ALGORITHM: DCP
CREATED_AT:      2026.09.29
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
KERNEL_15x15 = np.ones((15, 15), dtype=np.uint8) # KERNEL SIZE
dark_channels = {} # DARK CHANNELS DICTIONARY

# Functions
# === LOAD IMAGES === #
def load_images(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)

    if img is None:
        raise FileNotFoundError(f"Failed to load image at path: {path}")        

    img = cv2.resize(img, (800,600), interpolation=cv2.INTER_LINEAR)
    return img 

# === DARK CHANNEL PRIOR ALGORITHM === #
# PS: ONLY DARK CHANNELS ARE FOUND. 
#     NO IMAGE RECOVERIES MADE DURING THIS PROCESS
def dark_channel(img: np.ndarray, kernel: np.ndarray = KERNEL_15x15) -> np.ndarray:
    local_min = np.min(img, axis=2)
    return cv2.erode(local_min, kernel, iterations=1)

# Iteration through files
for file_path in input_path.iterdir():
    if file_path.is_file():
        print(f"Reading: {file_path.name}")
        img = load_images(str(file_path))
        dc = dark_channel(img)
        dc = dc / 255
        dark_channels[file_path.name] = dc 

        # DEBUG 
        # cv2.imshow(f"{file_path.name}", dc)
        # cv2.waitKey(0)
        # cv2.destroyAllWindows()

# Saving dark channels as .npy
np.save(f"{output_path}/model_a_dcp.npy", dark_channels)
print("DCP Conversion done !")
