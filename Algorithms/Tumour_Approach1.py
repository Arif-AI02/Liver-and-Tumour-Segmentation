# Tumour Approach 1 (Muhammad)

from pathlib import Path
from functools import lru_cache
import csv

import cv2
import nibabel as nib
import numpy as np


# folders

ROOT = Path(__file__).resolve().parents[1]
LITS_DIR = ROOT.parent / "LiTS"
DATA_DIR = ROOT / "Data" / "Tumour_Approach1"
SPLIT_DIRS = {"train": "Training", "test": "Testing"}
RESULTS_DIR = DATA_DIR / "Outputs"
FIGURES_DIR = RESULTS_DIR / "figures"


# settings

# my 10 patients

# patient: how many slices to take
TRAIN_PATIENTS = {27: 6, 110: 6, 4: 6, 26: 6, 109: 5, 64: 5, 88: 6}
TEST_PATIENTS = {70: 6, 82: 6, 56: 5}

# my own test slice swaps
SWAP = {(56, 183): 184, (56, 202): 203, (82, 390): 392}

# stretch limits
LOW_PERCENT, HIGH_PERCENT = 20, 95

# rules for picking a slice
MIN_LIVER_SHARE = 0.30
MIN_TUMOUR, MAX_TUMOUR = 0.05, 0.30
MIN_CNR = 2.5

# mask values


# prepare the slices

def otsu_threshold(values, bins=256):
    # Otsu threshold
    hist, edges = np.histogram(values, bins=bins)
    p = hist / hist.sum()
    centres = (edges[:-1] + edges[1:]) / 2
    w = np.cumsum(p)
    mu = np.cumsum(p * centres)
    between = (mu[-1] * w - mu) ** 2 / np.maximum(w * (1 - w), 1e-12)
    return centres[np.argmax(between)]


def fill_outside(mask):
    # fill holes
    m = cv2.copyMakeBorder(mask.astype(np.uint8) * 255, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    cv2.floodFill(m, None, (0, 0), 255)
    return mask | (m[1:-1, 1:-1] == 0)


def ct_body_mask(ct):
    # body mask
    t = otsu_threshold(ct[ct > ct.min()])
    n, labels, stats, _ = cv2.connectedComponentsWithStats((ct > t).astype(np.uint8))
    if n < 2:
        return np.zeros(ct.shape, bool)
    return fill_outside(labels == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA]))


def stretch_limits(ct_file):
    # limits for one patient
    n_slices = ct_file.shape[2]
    values = []
    for z in range(0, n_slices, max(n_slices // 25, 1)):
        ct = np.asarray(ct_file.dataobj[:, :, z], dtype=np.float32)
        body = ct_body_mask(ct)
        if body.sum() > 5000:
            values.append(ct[body][::7])
    low, high = np.percentile(np.concatenate(values), [LOW_PERCENT, HIGH_PERCENT])
    return float(low), float(high)


def normalize(ct, low, high):
    # contrast stretching
    return (np.clip((ct - low) / (high - low), 0, 1) * 255).astype(np.uint8)


def to_display(slice_2d, affine):
    # turn to screen direction
    first, second, _ = nib.aff2axcodes(affine)
    out = slice_2d.T
    if second == "A":
        out = out[::-1, :]
    if first == "R":
        out = out[:, ::-1]
    return np.ascontiguousarray(out)


def pick_cnr(img, mask):
    # tumour CNR
    liver = img[mask == 1].astype(np.float64)
    tumour = img[mask == 2].astype(np.float64)
    return (liver.mean() - tumour.mean()) / max(liver.std(), 1e-6)


def pick_slices(ct_file, mask, low, high, n):
    # size rules first
    tumour = (mask == 2).sum(axis=(0, 1))
    liver = (mask >= 1).sum(axis=(0, 1))
    share = tumour / np.maximum(liver, 1)
    ok = (liver >= MIN_LIVER_SHARE * liver.max()) & (share >= MIN_TUMOUR) & (share <= MAX_TUMOUR)

    # CNR rule
    passed = []
    for z in np.where(ok)[0]:
        img = normalize(np.asarray(ct_file.dataobj[:, :, z], dtype=np.float32), low, high)
        if pick_cnr(cv2.medianBlur(img, 9), mask[:, :, z]) >= MIN_CNR:
            passed.append(int(z))
    if len(passed) < n + 2:
        raise ValueError(f"only {len(passed)} slices pass the rule, need at least {n + 2}")

    # spread slices
    positions = np.linspace(0, len(passed) - 1, n + 2)[1:-1]
    return [passed[int(round(p))] for p in positions], len(passed)


def slice_name(pid, z):
    # e.g. case_27_slice_399
    return f"case_{pid:02d}_slice_{z:03d}"


def prepare_data():
    # build my slices from LiTS
    prepared = []
    rows = []
    for split, patients in (("train", TRAIN_PATIENTS), ("test", TEST_PATIENTS)):
        for pid, n_slices in patients.items():
            ct_file = nib.load(LITS_DIR / "volumes" / f"volume-{pid}.nii")
            seg_file = nib.load(LITS_DIR / "segmentations" / f"segmentation-{pid}.nii")
            mask = np.asarray(seg_file.dataobj).astype(np.uint8)
            low, high = stretch_limits(ct_file)
            slices, n_passed = pick_slices(ct_file, mask, low, high, n_slices)
            slices = [SWAP.get((pid, z), z) for z in slices]

            for z in slices:
                ct = to_display(np.asarray(ct_file.dataobj[:, :, z], dtype=np.float32), ct_file.affine)
                m = to_display(mask[:, :, z], seg_file.affine)
                img = normalize(ct, low, high)
                name = slice_name(pid, z)
                prepared.append((split, name, ct, m))
                rows.append({
                    "split": split,
                    "patient": pid,
                    "slice": z,
                    "name": name,
                    "tumour_pixels": int((m == 2).sum()),
                    "liver_pixels": int((m >= 1).sum()),
                    "cnr": round(pick_cnr(cv2.medianBlur(img, 9), m), 2),
                    "stretch_low": repr(low),
                    "stretch_high": repr(high),
                })
            print(f"{split:5s} patient {pid}: {n_passed} slices pass the rule, took {slices}")

    for split in ("train", "test"):
        for sub in ("CT", "Masks"):
            (DATA_DIR / SPLIT_DIRS[split] / sub).mkdir(parents=True, exist_ok=True)

    for split, name, ct, m in prepared:
        np.save(DATA_DIR / SPLIT_DIRS[split] / "CT" / f"{name}.npy", ct)
        np.save(DATA_DIR / SPLIT_DIRS[split] / "Masks" / f"{name}.npy", m)

    with open(DATA_DIR / "manifest.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    n_train = sum(r["split"] == "train" for r in rows)
    print(f"\nSaved {len(rows)} slices: {n_train} train, {len(rows) - n_train} test")
    print(f"Output folder: {DATA_DIR}")


def load_split(split):
    # split: "train" or "test"
    with open(DATA_DIR / "manifest.csv") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == split]

    slices = []
    for r in rows:
        folder = DATA_DIR / SPLIT_DIRS[split]
        raw = np.load(folder / "CT" / f"{r['name']}.npy")
        mask = np.load(folder / "Masks" / f"{r['name']}.npy")
        slices.append({
            "name": r["name"],
            "patient": int(r["patient"]),
            "raw": raw,
            # contrast stretching
            "image": normalize(raw, float(r["stretch_low"]), float(r["stretch_high"])),
            # masks for scoring only
            "tumour": mask == 2,
            "liver": mask >= 1,
        })
    return slices


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


# Phase 1 - enhancement

def psnr(reference, result):
    mse = np.mean((reference.astype(np.float64) - result.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def cnr(img, tumour, liver):
    liver_only = liver & ~tumour
    if not tumour.any() or not liver_only.any():
        raise ValueError("CNR needs a slice that has both tumour and liver pixels")
    t = img[tumour].astype(np.float64)
    l = img[liver_only].astype(np.float64)
    return abs(t.mean() - l.mean()) / (l.std() + 1e-12)


def run(func, img, param, value):
    return func(img) if param is None else func(img, **{param: value})


def tumour_box(tumour, margin=60):
    # zoom box around the tumour
    rows, cols = np.nonzero(tumour)
    h, w = tumour.shape
    side = min(max(rows.max() - rows.min(), cols.max() - cols.min()) + 2 * margin, h, w)
    r0 = int(np.clip((rows.min() + rows.max()) // 2 - side // 2, 0, h - side))
    c0 = int(np.clip((cols.min() + cols.max()) // 2 - side // 2, 0, w - side))
    return slice(r0, r0 + side), slice(c0, c0 + side)


# spatial filters

def bilateral(img, d=9, sigma_color=30):
    # d = filter size
    return cv2.bilateralFilter(img, d, sigma_color, d / 2)


def median(img, k=5):
    # k x k
    return cv2.medianBlur(img, k)


def average(img, k=5):
    return cv2.blur(img, (k, k))


# intensity and sharpening

def gamma_correction(img, gamma=1.0):
    return (255.0 * (img / 255.0) ** gamma).astype(np.uint8)


def unsharp_masking(img, k=1.0, sigma=3):
    f = img.astype(np.float64)
    blurred = cv2.GaussianBlur(f, (0, 0), sigma)
    return np.clip(f + k * (f - blurred), 0, 255).astype(np.uint8)


def laplacian_sharpening(img, c=0.5):
    f = img.astype(np.float64)
    return np.clip(f - c * cv2.Laplacian(f, cv2.CV_64F, ksize=3), 0, 255).astype(np.uint8)


# histogram

def histogram_equalization(img):
    return cv2.equalizeHist(img)


def clahe(img, clip_limit=2.0, tiles=8):
    return cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tiles, tiles)).apply(img)


# frequency filters

@lru_cache(maxsize=None)
def distance_grid(P, Q):
    # distance from the centre
    u = np.arange(Q) - Q // 2
    v = np.arange(P) - P // 2
    U, V = np.meshgrid(u, v)
    return np.sqrt(U ** 2 + V ** 2)


def make_lpf(kind, P, Q, D0, n=2):
    # D0 = cut-off
    D = distance_grid(P, Q)
    if kind == "gaussian":
        return np.exp(-(D ** 2) / (2 * D0 ** 2))
    raise ValueError(kind)


def apply_filter(f, H):
    # filter in the frequency domain
    M, N = f.shape
    P, Q = H.shape
    F = np.fft.fftshift(np.fft.fft2(f, s=(P, Q)))
    g = np.real(np.fft.ifft2(np.fft.ifftshift(H * F)))
    return g[:M, :N]


def log_spectrum(img):
    # log(1 + |F|)
    return np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(img.astype(np.float64)))))


def frequency_lowpass(img, kind, D0=60, n=2):
    # smaller D0 = more smoothing
    f = img.astype(np.float64) / 255.0
    H = make_lpf(kind, 2 * f.shape[0], 2 * f.shape[1], D0, n)
    return np.clip(apply_filter(f, H) * 255, 0, 255).astype(np.uint8)


def frequency_highpass(img, kind, D0=30, n=2, k=0.5):
    # high-frequency emphasis
    f = img.astype(np.float64) / 255.0
    H_hp = 1.0 - make_lpf(kind, 2 * f.shape[0], 2 * f.shape[1], D0, n)
    return np.clip(apply_filter(f, 1.0 + k * H_hp) * 255, 0, 255).astype(np.uint8)


def gaussian_lpf(img, D0=60):
    return frequency_lowpass(img, "gaussian", D0)


def gaussian_hpf(img, D0=30):
    return frequency_highpass(img, "gaussian", D0)


# Phase 2 - segmentation

MIN_AREA = 30


# structuring elements and morphology

def disk(r):
    # round SE with radius r
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    return (x ** 2 + y ** 2 <= r ** 2).astype(np.uint8)


def erosion(mask, se):
    return cv2.erode(mask.astype(np.uint8), se).astype(bool)


def dilation(mask, se):
    return cv2.dilate(mask.astype(np.uint8), se).astype(bool)


def opening(mask, se):
    # erosion then dilation: removes small spots
    return dilation(erosion(mask, se), se)


def closing(mask, se):
    # dilation then erosion: fills small gaps
    return erosion(dilation(mask, se), se)


def fill_holes(mask):
    # fill holes
    return fill_outside(mask)


def remove_small(mask, min_area=MIN_AREA):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    return keep[labels]


# scores

def dice(pred, gt):
    inter = (pred & gt).sum()
    return 2 * inter / (pred.sum() + gt.sum()) if (pred.sum() + gt.sum()) else 1.0


def iou(pred, gt):
    union = (pred | gt).sum()
    return (pred & gt).sum() / union if union else 1.0


def accuracy(pred, gt):
    return (pred == gt).mean()


def grid(params):
    # all combinations
    combos = [{}]
    for k in params:
        combos = [dict(c, **{k: v}) for c in combos for v in params[k]]
    return combos


def liver_box(liver, margin=15):
    rows, cols = np.nonzero(liver)
    h, w = liver.shape
    return (slice(max(rows.min() - margin, 0), min(rows.max() + margin, h)),
            slice(max(cols.min() - margin, 0), min(cols.max() + margin, w)))


def show_overlay(ax, s, pred, title):
    # red = ours, green = truth
    box = liver_box(s["liver"])
    ax.imshow(s["image"][box], cmap="gray", vmin=0, vmax=255)
    ax.contour(s["tumour"][box], levels=[0.5], colors="lime", linewidths=1)
    if pred.any():
        ax.contour(pred[box], levels=[0.5], colors="red", linewidths=1)
    ax.set_title(title, fontsize=9)
    ax.axis("off")


MORPH_GRID = grid({"r_open": [0, 2, 4, 6, 8, 10, 12], "r_close": [0, 2, 4, 6, 8, 10]})


def morphology(mask, liver, r_open=0, r_close=0):
    if r_open:
        mask = opening(mask, disk(r_open))
    if r_close:
        mask = closing(mask, disk(r_close))
    mask = fill_holes(mask) & liver
    return remove_small(mask)


def morph_dice(raw, s, box, m):
    # faster Dice inside the liver box
    pred = morphology(raw[box], s["found"][box], **m)
    total = pred.sum() + s["tumour"].sum()
    return 2 * (pred & s["tumour"][box]).sum() / total if total else 1.0


# find the liver

MIN_CONTACT = 0.15
SURE_CONTACT = 0.4
MIN_THICK = 16
TOO_BIG = 0.8


def body_mask(img):
    # body = biggest bright region
    n, labels, stats, _ = cv2.connectedComponentsWithStats((img > 20).astype(np.uint8))
    if n < 2:
        return np.zeros(img.shape, bool)
    return fill_holes(labels == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA]))


def liver_core(img, body, lo, t):
    # liver core
    empty = np.zeros(img.shape, bool)
    if not body.any():
        return empty, 0
    vals = img[body]
    vals = vals[(vals >= lo) & (vals < 250)]
    if vals.size == 0:
        return empty, 0
    hist = np.convolve(np.bincount(vals, minlength=256), np.ones(9) / 9, "same")
    ref = int(np.argmax(hist))
    near = opening(body & (np.abs(img.astype(int) - ref) <= t), disk(5))
    n, labels = cv2.connectedComponents(near.astype(np.uint8), connectivity=4)
    if n < 2:
        return empty, ref
    area = np.bincount(labels.ravel(), minlength=n)
    area[0] = 0
    return fill_holes(labels == np.argmax(area)), ref


def find_liver(img, lo=120, t=20, t_dark=90):
    body = body_mask(img)
    core, ref = liver_core(img, body, lo, t)
    liver = core.copy()
    f = img.astype(int)
    if core.any():
        # add dark edge pieces
        dark = opening(body & ~core & (f >= ref - t_dark) & (f < ref - t), disk(7))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(dark.astype(np.uint8), connectivity=8)
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] > TOO_BIG * core.sum():
                continue
            piece = labels == i
            ring = dilation(piece, disk(8)) & ~piece
            contact = (ring & core).sum() / ring.sum()

            # piece thickness
            thick = cv2.distanceTransform(piece.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE).max()
            if contact >= SURE_CONTACT or (contact >= MIN_CONTACT and thick >= MIN_THICK):
                liver |= piece
        liver = fill_holes(closing(liver, disk(6)))
    healthy = liver & core & (np.abs(f - ref) <= t)
    return liver, healthy


# strategy A: adaptive local thresholding

local_means = {}


def local_mean(s, block, weight):
    key = (s["name"], block, weight)
    if key not in local_means:
        f = s["input"].astype(np.float64)
        m = s["found"].astype(np.float64)
        if weight == "gaussian":
            local_sum = cv2.GaussianBlur(f * m, (0, 0), block / 6)
            local_n = cv2.GaussianBlur(m, (0, 0), block / 6)
        else:
            local_sum = cv2.boxFilter(f * m, -1, (block, block), normalize=False, borderType=cv2.BORDER_CONSTANT)
            local_n = cv2.boxFilter(m, -1, (block, block), normalize=False, borderType=cv2.BORDER_CONSTANT)
        local_means[key] = local_sum / np.maximum(local_n, 1e-6)
    return local_means[key]


def adaptive_threshold(s, block=101, C=10, weight="mean"):
    # local adaptive threshold
    return s["found"] & (s["input"] < local_mean(s, block, weight) - C)


# strategy B: region splitting and merging

def liver_stats(s):
    # median and spread of healthy liver
    vals = s["input"][s["healthy"]].astype(np.float64)
    if vals.size == 0:
        return 0.0, 1.0
    med = np.median(vals)
    sd = 1.4826 * np.median(np.abs(vals - med))
    return med, sd

def split_merge(s, k=2.0, max_sd=15, min_size=4):
    img, liver = s["input"], s["found"]
    med, sd = liver_stats(s)
    f = img.astype(np.float64)
    mask = np.zeros(img.shape, bool)

    def predicate(r0, c0, size):
        # keep dark uniform blocks
        inside = liver[r0:r0 + size, c0:c0 + size]
        v = f[r0:r0 + size, c0:c0 + size][inside]
        return inside.mean() >= 0.5 and v.std() <= max_sd and v.mean() < med - k * sd

    def split(r0, c0, size):
        if not liver[r0:r0 + size, c0:c0 + size].any():
            return
        if predicate(r0, c0, size):
            mask[r0:r0 + size, c0:c0 + size] = True
        elif size > min_size:
            h = size // 2
            for dr, dc in ((0, 0), (0, h), (h, 0), (h, h)):
                split(r0 + dr, c0 + dc, h)

    split(0, 0, img.shape[0])
    # merge, cut to the liver
    return mask & liver


# extra: K-means

def kmeans(s, k=3, iters=30):
    # K-means (comparison only)
    img, liver = s["input"], s["found"]
    mask = np.zeros(img.shape, bool)
    vals = img[liver].astype(np.float64)
    if vals.size < k:
        return mask
    centers = np.quantile(vals, (np.arange(k) + 0.5) / k)
    for _ in range(iters):
        labels = np.argmin(np.abs(vals[:, None] - centers[None, :]), axis=1)
        new = np.array([vals[labels == i].mean() if (labels == i).any() else centers[i] for i in range(k)])
        if np.allclose(new, centers):
            break
        centers = new
    mask[liver] = labels == np.argmin(centers)
    return mask


# Phase 3 - features

TUMOUR_CLASS = 2

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from group_features import (LEVELS, OFFSETS, COLUMNS, FEATURES, shape_features,  # noqa: E402
                            texture_features, intensity_features, extract)


# app functions

# my final settings
MUHAMMAD_SETTINGS = {"median_k": 9,
               "liver": {"lo": 120, "t": 20, "t_dark": 90},
               "params": {"block": 401, "C": 6, "weight": "gaussian"},
               "morphology": {"r_open": 10, "r_close": 8}}


def muhammad_test_images():
    # names of my test slices
    with open(DATA_DIR / "manifest.csv") as f:
        return [r["name"] for r in csv.DictReader(f) if r["split"] == "test"]


def muhammad_load(name):
    # load one slice
    for split in ("test", "train"):
        for s in load_split(split):
            if s["name"] == name:
                return s
    raise ValueError(f"{name} is not one of my slices")


def muhammad_enhance(image):
    # Phase 1: median filter
    return median(image, MUHAMMAD_SETTINGS["median_k"])


def muhammad_segment(image):
    # Phase 2: tumour mask
    s = {"name": "prototype", "input": muhammad_enhance(image)}
    s["found"], s["healthy"] = find_liver(s["input"], **MUHAMMAD_SETTINGS["liver"])
    local_means.clear()
    raw = adaptive_threshold(s, **MUHAMMAD_SETTINGS["params"])
    local_means.clear()
    return morphology(raw, s["found"], **MUHAMMAD_SETTINGS["morphology"])


def muhammad_liver(image):
    # liver found by my code
    return find_liver(muhammad_enhance(image), **MUHAMMAD_SETTINGS["liver"])[0]
