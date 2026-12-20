# Tumour Approach 2 (Rakan)

import csv
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "Data" / "Tumour_Approach2"
LITS_DIR = ROOT.parent / "LiTS"

LOW_PERCENT, HIGH_PERCENT = 20, 99


# data

def otsu_threshold(values):
    # Otsu threshold
    hist, edges = np.histogram(values, 256)
    centres = (edges[:-1] + edges[1:]) / 2
    p = hist / hist.sum()
    w = np.cumsum(p)
    mu = np.cumsum(p * centres)
    between = (mu[-1] * w - mu) ** 2 / (w * (1 - w) + 1e-12)
    return centres[np.argmax(between)]


def largest_piece(mask):
    # biggest connected region of a mask
    labels, n = ndi.label(mask)
    if n == 0:
        return mask.astype(bool)
    return labels == 1 + np.argmax(np.bincount(labels.ravel())[1:])


def body_mask(ct):
    # body mask
    body = ct > otsu_threshold(ct[ct > ct.min()])
    return ndi.binary_fill_holes(largest_piece(body))


def normalize_ct(ct):
    # stretch the body to 0-255
    body = body_mask(ct)
    low, high = np.percentile(ct[body], [LOW_PERCENT, HIGH_PERCENT])
    return (np.clip((ct - low) / (high - low), 0, 1) * 255).astype(np.uint8)


def image_body(image):
    # body of a normalized slice
    return ndi.binary_fill_holes(closing(largest_piece(image > 0), 10))


def read_manifest():
    with open(DATA_DIR / "manifest.csv") as f:
        return list(csv.DictReader(f))


def load_slice(row):
    ct = np.load(DATA_DIR / row["split"] / "CT" / f"{row['name']}.npy").astype(np.float32)
    labels = np.load(DATA_DIR / row["split"] / "Masks" / f"{row['name']}.npy")
    image = normalize_ct(ct)
    return {"name": row["name"], "split": row["split"], "image": image,
            "liver": labels >= 1, "tumour": labels == 2}


def load_split(split):
    # split = "Training" or "Testing"
    return [load_slice(r) for r in read_manifest() if r["split"] == split]


def extract_slices(lits_dir=LITS_DIR):
    # rebuild slices from LiTS
    import nibabel as nib
    lits_dir = Path(lits_dir)
    rows = read_manifest()
    for case in sorted({int(r["case"]) for r in rows}):
        volume = nib.load(lits_dir / "volumes" / f"volume-{case}.nii")
        labels = nib.load(lits_dir / "segmentations" / f"segmentation-{case}.nii")
        for r in rows:
            if int(r["case"]) != case:
                continue
            k = int(r["slice"])
            for folder, data in (("CT", volume), ("Masks", labels)):
                out = DATA_DIR / r["split"] / folder
                out.mkdir(parents=True, exist_ok=True)
                kind = np.int16 if folder == "CT" else np.uint8
                np.save(out / f"{r['name']}.npy", np.asarray(data.dataobj[:, :, k]).astype(kind))
    return len(rows)


# Phase 1 - enhancement

def calculate_psnr(ref, img):
    mse = np.mean((ref.astype(np.float64) - img.astype(np.float64)) ** 2)
    if mse == 0:
        return float("inf")
    return 20 * np.log10(255.0 / np.sqrt(mse))


def calculate_cnr(img, tumour, liver):
    # tumour vs the liver around it
    liver_only = liver & ~tumour
    t = img[tumour].astype(np.float64)
    l = img[liver_only].astype(np.float64)
    return abs(t.mean() - l.mean()) / (l.std() + 1e-6)


# spatial: edge-preserving
def anisotropic_diffusion(img, num_iter=15, delta_t=1/7, kappa=30):
    m = img.astype(np.float32)
    for _ in range(num_iter):
        p = np.pad(m, 1, mode="edge")
        nabla_n = p[:-2, 1:-1] - m
        nabla_s = p[2:, 1:-1] - m
        nabla_e = p[1:-1, 2:] - m
        nabla_w = p[1:-1, :-2] - m
        c_n = np.exp(-(nabla_n / kappa) ** 2)
        c_s = np.exp(-(nabla_s / kappa) ** 2)
        c_e = np.exp(-(nabla_e / kappa) ** 2)
        c_w = np.exp(-(nabla_w / kappa) ** 2)
        m = m + delta_t * (c_n * nabla_n + c_s * nabla_s + c_e * nabla_e + c_w * nabla_w)
    return np.clip(m, 0, 255).astype(np.uint8)


# spatial: smoothing
def median_blur(img, k=7):
    return cv2.medianBlur(img, k)


# histogram
def hist_eq(img):
    return cv2.equalizeHist(img)


def clahe_filter(img, clip=2.0):
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8)).apply(img)


# frequency
def distance(P, Q):
    # distance from the centre
    u = np.arange(P)
    v = np.arange(Q)
    U, V = np.meshgrid(v - Q // 2, u - P // 2)
    return np.sqrt(U ** 2 + V ** 2)


def freq_filter(f, H):
    # filter in the frequency domain
    rows, cols = f.shape
    dft_shift = np.fft.fftshift(np.fft.fft2(f, s=H.shape))
    img_back = np.real(np.fft.ifft2(np.fft.ifftshift(dft_shift * H)))
    return img_back[:rows, :cols]


def log_spectrum(img):
    return np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(img.astype(np.float32)))))


def homomorphic_filter(img, d0=30, c=1, gh=1.5, gl=0.5):
    # homomorphic filter
    D = distance(2 * img.shape[0], 2 * img.shape[1])
    H = (gh - gl) * (1 - np.exp(-c * (D ** 2 / d0 ** 2))) + gl
    img_back = np.expm1(freq_filter(np.log1p(img.astype(np.float32) / 255.0), H))
    return cv2.normalize(img_back, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def butterworth_lowpass(img, d0=60, n=2):
    # Butterworth low-pass
    D = distance(2 * img.shape[0], 2 * img.shape[1])
    H = 1 / (1 + (D / d0) ** (2 * n))
    return np.clip(freq_filter(img.astype(np.float32), H), 0, 255).astype(np.uint8)


# Phase 2 - segmentation

def disk(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def opening(mask, r):
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, disk(r)) > 0


def closing(mask, r):
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, disk(r)) > 0


def erode(mask, r):
    return cv2.erode(mask.astype(np.uint8), disk(r)) > 0


def dilate(mask, r):
    return cv2.dilate(mask.astype(np.uint8), disk(r)) > 0


def global_threshold(values, tol=0.5):
    # basic global threshold
    t = values.mean()
    while True:
        above, below = values[values > t], values[values <= t]
        if above.size == 0 or below.size == 0:
            return t
        new = (above.mean() + below.mean()) / 2
        if abs(new - t) < tol:
            return new
        t = new


def find_liver(image, iterations=15, body_margin=15, factor=0.7, r_open=20, r_close=25):
    # find the liver
    body = image_body(image)
    smooth = anisotropic_diffusion(image, iterations)
    inner = erode(body, body_margin)
    t = global_threshold(smooth[body].astype(float))
    tissue = inner & (smooth > factor * t)
    liver = largest_piece(opening(tissue, r_open))
    return ndi.binary_fill_holes(closing(liver, r_close))


def keep_dark_regions(image, mask, area, darker, max_part, ring_mask):
    # keep dark regions
    labels, n = ndi.label(mask)
    out = np.zeros(mask.shape, bool)
    for i in range(1, n + 1):
        region = labels == i
        size = region.sum()
        if size < area or size > max_part * ring_mask.sum():
            continue
        ring = dilate(region, 7) & ~region & ring_mask
        if ring.sum() < 30:
            continue
        if np.median(image[ring]) - np.median(image[region]) >= darker:
            out |= region
    return out


def threshold_segmentation(image, liver, margin=8, r_open=5, r_close=9, area=300, darker=8,
                           max_part=0.5):
    # Strategy A: global threshold
    core = erode(liver, margin)
    if core.sum() < 500:
        return np.zeros(liver.shape, bool)
    t = global_threshold(image[core].astype(float))
    dark = opening(core & (image < t), r_open)
    tumour = keep_dark_regions(image, dark, area, darker, max_part, core)
    if tumour.any():
        tumour |= dilate(tumour, margin) & (image < t) & liver
    return ndi.binary_fill_holes(closing(tumour, r_close)) & liver


def log_response(image, sigma):
    # Laplacian of Gaussian
    return sigma ** 2 * ndi.gaussian_laplace(image.astype(np.float32), sigma)


def log_segmentation(image, liver, sigma=6, strength=1, margin=8, r_close=9, area=300, darker=8,
                     max_part=0.5):
    # Strategy B: LoG blobs
    core = erode(liver, margin)
    if core.sum() < 500:
        return np.zeros(liver.shape, bool)
    blobs = (log_response(image, sigma) > strength) & core
    tumour = keep_dark_regions(image, blobs, area, darker, max_part, core)
    return ndi.binary_fill_holes(closing(tumour, r_close)) & liver


def dice(pred, truth):
    p, t = pred > 0, truth > 0
    total = p.sum() + t.sum()
    return 2 * (p & t).sum() / total if total else 1.0


def iou(pred, truth):
    p, t = pred > 0, truth > 0
    union = (p | t).sum()
    return (p & t).sum() / union if union else 1.0


# Phase 3 - features

TUMOUR_CLASS = 2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from group_features import COLUMNS, extract  # noqa: E402


def rakan_features_csv(path=DATA_DIR / "tumour_features.csv"):
    rows = []
    for split in ("Training", "Testing"):
        for s in load_split(split):
            predicted = rakan_segment(s["image"])
            rows.append({"image": s["name"], "split": split, **extract(s["image"], predicted),
                         "class": TUMOUR_CLASS})
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return rows


# app functions

RAKAN_SETTINGS = {"num_iter": 10}


def rakan_test_images():
    # names of my test slices
    return [r["name"] for r in read_manifest() if r["split"] == "Testing"]


def rakan_load(name):
    # load one slice
    for r in read_manifest():
        if r["name"] == name:
            return load_slice(r)
    raise ValueError(f"{name} is not one of my slices")


def rakan_enhance(image):
    # Phase 1: anisotropic diffusion
    return anisotropic_diffusion(image, RAKAN_SETTINGS["num_iter"])


def rakan_liver(image):
    # liver found by my code
    return find_liver(image)


def rakan_segment(image):
    # Phase 2: tumour mask
    return threshold_segmentation(rakan_enhance(image), rakan_liver(image))
