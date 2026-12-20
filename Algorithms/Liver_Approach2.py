# Liver Approach 2 (Ariful)
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage
from skimage.filters import threshold_multiotsu, threshold_otsu, sobel
from skimage.segmentation import watershed

# PHASE 1: ENHANCEMENT

def normalize_ct(raw_ct):
    """Normalize the slice to 0-255."""
    image = raw_ct.astype(np.float32)
    scanned = image[image > image.min()]
    low, high = np.percentile(scanned[scanned > threshold_otsu(scanned)], [5, 98])
    return ((np.clip(image, low, high) - low) / (high - low) * 255).astype(np.uint8)


def to_uint8(image):
    """Clip to 0-255 as uint8."""
    return np.clip(np.rint(image), 0, 255).astype(np.uint8)


def diffusion_by_iteration(image, iterations=30, k=20, step=0.2):
    """Perona-Malik anisotropic diffusion."""
    img, results = image.astype(np.float32), []
    for _ in range(iterations):
        p = np.pad(img, 1, mode="edge")
        neighbours = [p[:-2, 1:-1], p[2:, 1:-1], p[1:-1, :-2], p[1:-1, 2:]]
        img += step * sum(np.exp(-((n - img) / k) ** 2) * (n - img) for n in neighbours)
        results.append(to_uint8(img))
    return results


def frequency_mask(shape, kind, cutoff, high_pass=False, order=2):
    """Frequency filter H(u, v)."""
    rows, cols = shape
    y, x = np.ogrid[-(rows // 2):rows - rows // 2, -(cols // 2):cols - cols // 2]
    d = np.sqrt(y ** 2 + x ** 2)
    low = {"ideal": lambda: (d <= cutoff).astype(float), "gaussian": lambda: np.exp(-d ** 2 / (2 * cutoff ** 2)),
           "butterworth": lambda: 1 / (1 + (d / cutoff) ** (2 * order))}[kind]()
    return 1 - low if high_pass else low


def frequency_filter(image, mask):
    """Filter in the frequency domain."""
    spectrum = np.fft.fftshift(np.fft.fft2(image.astype(np.float64)))
    return np.fft.ifft2(np.fft.ifftshift(spectrum * mask)).real


def log_spectrum(image):
    """Log magnitude spectrum."""
    return np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(image))))


GAUSSIAN_SIZE, BUTTERWORTH_D0, CLAHE_CLIP, CLAHE_TILES = 5, 100, 2.0, 8
BUTTERWORTH_HP_D0 = 40
ANISOTROPIC_ITERATIONS = 30


def gaussian(image, size=None):
    return cv2.GaussianBlur(image, (size or GAUSSIAN_SIZE,) * 2, 0)


def clahe(image, clip=None, tiles=None):
    return cv2.createCLAHE(clipLimit=clip or CLAHE_CLIP, tileGridSize=(tiles or CLAHE_TILES,) * 2).apply(image)


def low_pass(image, kind, cutoff):
    return to_uint8(frequency_filter(image, frequency_mask(image.shape, kind, cutoff)))


def butterworth_high_pass(image, cutoff=None):
    """Butterworth high-pass, stretched to 0-255."""
    edges = frequency_filter(image, frequency_mask(image.shape, "butterworth", cutoff or BUTTERWORTH_HP_D0, high_pass=True))
    return cv2.normalize(edges, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def sharpen(image, kind):
    """High-frequency emphasis."""
    return to_uint8(image + 0.5 * frequency_filter(image, frequency_mask(image.shape, kind, 40, high_pass=True)))


def log_sharpen(image):
    """Laplacian sharpening."""
    blurred = cv2.GaussianBlur(image.astype(np.float32), (0, 0), 1.0)
    return to_uint8(image - 0.5 * cv2.Laplacian(blurred, cv2.CV_32F, ksize=3))


STEPS = {
    "Gaussian Smoothing": gaussian,
    "Anisotropic Diffusion": lambda img: diffusion_by_iteration(img, ANISOTROPIC_ITERATIONS)[-1],
    "Histogram Equalization": cv2.equalizeHist,
    "CLAHE": clahe,
    "Butterworth Low-Pass": lambda img: low_pass(img, "butterworth", BUTTERWORTH_D0),
    "Butterworth High-Pass": butterworth_high_pass,
    "Bilateral Filter": lambda img: cv2.bilateralFilter(img, 7, 30, 7),
    "Median Filter": lambda img: cv2.medianBlur(img, 3),
    "Gaussian Low-Pass": lambda img: low_pass(img, "gaussian", 80),
    "Ideal Low-Pass": lambda img: low_pass(img, "ideal", 80),
    "Gaussian High-Pass Sharpening": lambda img: sharpen(img, "gaussian"),
    "Ideal High-Pass Sharpening": lambda img: sharpen(img, "ideal"),
    "LoG Sharpening": log_sharpen,
}
OWN_METHODS, ARROW = list(STEPS)[:6], " → "


def enhance(image, name):
    """Apply one method or a stack."""
    for step in name.split(ARROW):
        image = STEPS[step](image)
    return image


def stacked_pipelines(best):
    """Combinations of the best method."""
    after = ["Bilateral Filter", "Median Filter", "Gaussian Low-Pass", "Ideal Low-Pass", "Gaussian High-Pass Sharpening",
             "Ideal High-Pass Sharpening", "LoG Sharpening", "CLAHE", "Histogram Equalization"]
    names = [best + ARROW + s for s in after if s != best]
    names += [s + ARROW + best for s in ["Bilateral Filter", "Median Filter", "CLAHE"] if s != best]
    return names + [best + ARROW + "Bilateral Filter" + ARROW + "Gaussian Low-Pass",
                    "Median Filter" + ARROW + best + ARROW + "Bilateral Filter"]


def psnr(reference, result):
    """PSNR in dB."""
    mse = np.mean((reference.astype(np.float64) - result.astype(np.float64)) ** 2)
    return np.inf if mse == 0 else 10 * np.log10(255 ** 2 / mse)


def cnr(image, liver, background):
    """CNR of liver vs background."""
    noise = image[background].std()
    return abs(image[liver].mean() - image[background].mean()) / noise if noise > 0 else np.nan


def liver_and_background(image, labels):
    """Liver and the ring around it."""
    liver = labels == 1
    grow = lambda size: cv2.dilate(liver.astype(np.uint8), ellipse(size)) > 0
    return liver, grow(31) & ~grow(7) & (labels == 0) & (image > 10) & (image < 245)


def evaluate_settings(ct_files, settings, index="Setting"):
    """Mean PSNR and CNR per method."""
    rows = []
    for path in ct_files:
        image = normalize_ct(np.load(path))
        liver, background = liver_and_background(image, load_labels(path))
        for label, function in settings.items():
            out = image if function is None else function(image)
            rows.append({index: label, "PSNR (dB)": np.nan if function is None else psnr(image, out),
                         "CNR": cnr(out, liver, background)})
    return pd.DataFrame(rows).groupby(index, sort=False).mean().round(2)


def evaluate_enhancement(ct_files, names):
    return evaluate_settings(ct_files, {"Normalised CT": None, **{n: (lambda img, n=n: enhance(img, n)) for n in names}}, "Method")


def select_best_enhancement(table, min_psnr=28):
    """Best CNR with enough PSNR."""
    return table[table["PSNR (dB)"] >= min_psnr]["CNR"].idxmax()

# PHASE 2: SEGMENTATION

def load_labels(ct_path):
    """Mask file of a slice."""
    return np.load(ct_path.parent.parent / "Masks" / ct_path.name)


def load_image_and_mask(ct_path, enhancement):
    """Enhanced image and liver mask."""
    return enhance(normalize_ct(np.load(ct_path)), enhancement), load_labels(ct_path) > 0


def box_around(point, size=15):
    return (slice(max(point[0] - size, 0), point[0] + size + 1), slice(max(point[1] - size, 0), point[1] + size + 1))


def find_seed(image):
    """Seed point from the image."""
    pixels = image.astype(np.float32)
    mean, mean_sq = cv2.blur(pixels, (15, 15)), cv2.blur(pixels ** 2, (15, 15))
    smooth = np.sqrt(np.maximum(mean_sq - mean ** 2, 0)) < 12
    candidates = smooth & (image > threshold_otsu(image)) & (image > 40) & (image < 220)
    blob = ndimage.binary_fill_holes(largest_blob(cv2.morphologyEx(candidates.astype(np.uint8), cv2.MORPH_OPEN, ellipse(21))) > 0)
    if not blob.any():
        return None
    depth = ndimage.distance_transform_edt(blob)
    return tuple(int(v) for v in np.unravel_index(depth.argmax(), depth.shape))


def global_threshold(image, tolerance=0.5):
    """Iterative global threshold."""
    t = image.mean()
    while True:
        new_t = (image[image > t].mean() + image[image <= t].mean()) / 2
        if abs(new_t - t) < tolerance:
            return new_t
        t = new_t

# segmentation stages

def multi_otsu_stage(image, seed, mask=None):
    """Multi-Otsu with 4 classes."""
    classes = np.digitize(image, threshold_multiotsu(image, classes=4)) + 1
    return classes == classes[seed] if mask is None else mask & (classes == np.bincount(classes[mask]).argmax())


def region_growing_stage(image, seed, mask=None, tolerance=10):
    """Region growing from the seed."""
    smooth, start = cv2.medianBlur(image, 5), seed
    if mask is not None and mask.any():
        blobs, _ = ndimage.label(mask)
        depth = ndimage.distance_transform_edt(blobs == (blobs[seed] or np.bincount(blobs[blobs > 0]).argmax()))
        start = np.unravel_index(depth.argmax(), depth.shape)
        reference = np.median(smooth[box_around(start)][mask[box_around(start)]])
    else:
        reference = np.median(smooth[box_around(start)])
    regions, _ = ndimage.label(np.abs(smooth.astype(int) - reference) <= tolerance)
    if regions[start]:
        return regions == regions[start]
    nearby = regions[box_around(start)]
    nearby = nearby[nearby > 0]
    return regions == np.bincount(nearby).argmax() if nearby.size else np.zeros(image.shape, bool)


def watershed_stage(image, seed, mask=None):
    """Watershed from inside and outside markers."""
    mask = region_growing_stage(image, seed) if mask is None else mask
    inside = cv2.blur(mask.astype(np.float32), (9, 9)) > 0.99
    if not inside.any():
        return mask
    markers = np.zeros(image.shape, np.int32)
    markers[cv2.blur(mask.astype(np.float32), (25, 25)) == 0], markers[inside] = 1, 2
    return watershed(sobel(cv2.GaussianBlur(image, (5, 5), 0).astype(float)), markers) == 2


def global_threshold_stage(image, seed, mask=None):
    bright = image > global_threshold(image)
    return bright if mask is None else mask & bright


def adaptive_threshold_stage(image, seed, mask=None):
    """Local mean threshold."""
    bright = cv2.adaptiveThreshold(image, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 101, -5) > 0
    return bright if mask is None else mask & bright


def log_edges_stage(image, seed, mask=None):
    """Remove strong-edge pixels."""
    flat = np.abs(cv2.Laplacian(cv2.GaussianBlur(image.astype(np.float32), (0, 0), 2), cv2.CV_32F)) < 4
    return flat if mask is None else mask & flat


STAGES = {"Multi-Otsu": multi_otsu_stage, "Region Growing": region_growing_stage, "Watershed": watershed_stage,
          "Global Threshold": global_threshold_stage, "Adaptive Threshold": adaptive_threshold_stage,
          "LoG Edges": log_edges_stage}
OWN_STAGES = {"Multi-Otsu", "Region Growing"}
SINGLE_CHAINS = ["Multi-Otsu", "Region Growing"]
STACKED_CHAINS = [
    "Multi-Otsu → Region Growing", "Multi-Otsu → Watershed", "Region Growing → Watershed",
    "Region Growing → Multi-Otsu", "Global Threshold → Region Growing", "Global Threshold → Multi-Otsu",
    "Adaptive Threshold → Region Growing", "Multi-Otsu → Region Growing → Watershed",
    "Multi-Otsu → Watershed → Region Growing", "Multi-Otsu → Region Growing → Global Threshold",
    "Multi-Otsu → Region Growing → LoG Edges", "Multi-Otsu → LoG Edges → Region Growing",
    "Global Threshold → Multi-Otsu → Region Growing", "Global Threshold → Region Growing → Watershed",
    "Adaptive Threshold → Multi-Otsu → Region Growing", "Region Growing → Watershed → Region Growing",
    "Multi-Otsu → Region Growing → Watershed → Global Threshold", "Multi-Otsu → Region Growing → Watershed → Region Growing",
    "Multi-Otsu → Global Threshold → Region Growing → Watershed", "Global Threshold → Multi-Otsu → Region Growing → Watershed",
    "Adaptive Threshold → Multi-Otsu → Region Growing → Watershed", "Multi-Otsu → LoG Edges → Region Growing → Watershed",
]


def segment(image, chain, seed=None):
    """Run a segmentation chain."""
    seed, mask = find_seed(image) if seed is None else seed, None
    if seed is None:
        return np.zeros(image.shape, np.uint8)
    for stage in chain.split(ARROW):
        mask = STAGES[stage](image, seed, mask)
    return np.where(mask, 255, 0).astype(np.uint8)


def dice(predicted, truth):
    """Dice score."""
    predicted = predicted > 0
    return 2 * np.sum(predicted & truth) / (np.sum(predicted) + np.sum(truth))


def iou(predicted, truth):
    """IoU score."""
    predicted = predicted > 0
    return np.sum(predicted & truth) / np.sum(predicted | truth)


def ellipse(size):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def largest_blob(mask):
    """Keep the biggest blob."""
    blobs, count = ndimage.label(mask > 0)
    return mask if count == 0 else np.where(blobs == np.bincount(blobs.ravel())[1:].argmax() + 1, 255, 0).astype(np.uint8)


OPEN_SIZE, CLOSE_SIZE = 3, 25


def clean_mask(mask, open_size=None, close_size=None):
    """Clean the mask with morphology."""
    mask = largest_blob(cv2.morphologyEx(mask, cv2.MORPH_OPEN, ellipse(open_size or OPEN_SIZE)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, ellipse(close_size or CLOSE_SIZE))
    return np.where(ndimage.binary_fill_holes(mask > 0), 255, 0).astype(np.uint8)


def show_overlay(ax, image, mask, truth, title=""):
    """Draw red and green outlines."""
    ax.imshow(image.T, cmap="gray", origin="lower")
    ax.contour(truth.T, levels=[0.5], colors="lime", linewidths=1.5)
    ax.contour((mask > 0).T, levels=[0.5], colors="red", linewidths=1.5)
    ax.set_title(title)
    ax.axis("off")

# PHASE 3: FEATURES

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from group_features import extract as group_extract  # noqa: E402


LABEL_COLUMNS, CLASS_NAMES = ("image", "split", "class"), ["None", "Liver"]


def extract_features(ct_path, chain, enhancement):
    """16 features of one slice."""
    image, truth = load_image_and_mask(ct_path, enhancement)
    mask = clean_mask(segment(image, chain))
    original = normalize_ct(np.load(ct_path))
    return {"image": ct_path.stem, "split": ct_path.parent.parent.name,
            **group_extract(original, mask), "class": int(truth.any())}


def build_feature_csv(ct_files, chain, enhancement, csv_path, no_liver_count=10):
    """Save the feature CSV."""
    rows = [extract_features(p, chain, enhancement) for p in ct_files]
    names = [k for k in rows[0] if k not in LABEL_COLUMNS]
    for split in ("Training", "Testing"):
        rows += [{"image": f"no_liver_{split.lower()}_{i + 1:02d}", "split": split, **dict.fromkeys(names, 0.0), "class": 0}
                 for i in range(no_liver_count)]
    table = pd.DataFrame(rows)
    table.to_csv(csv_path, index=False)
    return table

# app functions

FINAL_ENHANCEMENT, FINAL_CHAIN = "Gaussian Smoothing", "Region Growing"
DATA_FOLDER = Path(__file__).resolve().parent.parent / "Data" / "Liver_Approach2"


def ariful_test_images():
    """Test image names."""
    return sorted(p.stem for p in (DATA_FOLDER / "Testing" / "CT").glob("*.npy"))


def ariful_load(name):
    """Load one test image."""
    return load_image_and_mask(next(DATA_FOLDER.glob(f"*/CT/{name}.npy")), FINAL_ENHANCEMENT)


def ariful_segment(image):
    """Final liver mask."""
    return clean_mask(segment(image, FINAL_CHAIN))
