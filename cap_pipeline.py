"""
DESCRIPTION:
MODEL:           B
DATASET:         PM2.5V
IMAGE_ALGORITHM: CAP
CREATED_AT:      2026.09.30
CREATED_BY:      BYAMBADORJIIN BAYARJAVKHLAN
"""

# Libraries
import numpy as np
import cv2
from pathlib import Path

# Directories
input_path = Path("./input")
output_path = Path("./output")

# Create output directory if it does not exist
output_path.mkdir(parents=True, exist_ok=True)

# CAP Parameters (taken from paper)
THETA_1 = 0.121779
THETA_2 = 0.959710
THETA_3 = 0.780245

depth_channels = {}

# Supported image formats
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}


# === LOAD IMAGES === #
def load_images(path: Path) -> np.ndarray:

    img = cv2.imread(str(path), cv2.IMREAD_COLOR)

    if img is None:
        raise FileNotFoundError(
            f"Failed to load image at path: {path}"
        )

    img = cv2.resize(
        img,
        (800, 600),
        interpolation=cv2.INTER_LINEAR
    )

    return img


# === COLOR ATTENUATION PRIOR ALGORITHM === #
# Estimate scene depth only.
# No image recovery is performed.

def scene_depth(img: np.ndarray) -> np.ndarray:

    # Convert BGR to HSV
    hsv_img = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # Extract correct HSV channels
    S = hsv_img[:, :, 1].astype(np.float32) / 255.0
    V = hsv_img[:, :, 2].astype(np.float32) / 255.0

    # CAP depth estimation
    depth = THETA_1 + THETA_2 * V - THETA_3 * S

    # Normalize depth to [0, 1]
    d_min = depth.min()
    d_max = depth.max()

    if d_max > d_min:
        d_norm = (depth - d_min) / (d_max - d_min)
    else:
        d_norm = np.zeros_like(depth, dtype=np.float32)

    return d_norm.astype(np.float32)


# === ITERATE THROUGH IMAGES === #

if not input_path.exists():
    raise FileNotFoundError(
        f"Input directory does not exist: {input_path}"
    )

for file_path in sorted(input_path.iterdir()):

    if file_path.is_file() and file_path.suffix.lower() in IMAGE_EXTENSIONS:

        print(f"Reading: {file_path.name}")

        try:
            img = load_images(file_path)

            # Estimate scene depth
            sd = scene_depth(img)

            # Store depth channel
            depth_channels[file_path.name] = sd

            # Convert depth to uint8 for visualization
            sd_display = (sd * 255).astype(np.uint8)

            # Display depth map
            cv2.imshow(file_path.name, sd_display)
            cv2.waitKey(0)
            cv2.destroyAllWindows()

        except Exception as e:
            print(f"Error processing {file_path.name}: {e}")


# === SAVE DEPTH CHANNELS === #

output_file = output_path / "model_b_cap.npz"

np.savez_compressed(
    output_file,
    **depth_channels
)

print(f"\nCAP Conversion done!")
print(f"Processed images: {len(depth_channels)}")
print(f"Saved to: {output_file}")
