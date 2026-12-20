import csv
import numpy as np
import cv2
import matplotlib.pyplot as plt



def normalize_ct_slice(image):
    return cv2.normalize(
        image.astype(np.float32),
        None,
        0,
        255,
        cv2.NORM_MINMAX
    ).astype(np.uint8)


# 1. Bilateral filter (keeps edges)
def bilateral_filter(image, diameter=15, sigma_color=50, sigma_space=10):
    return cv2.bilateralFilter(image, diameter, sigma_color, sigma_space)


# 2. Gaussian filter (normal smoothing)
def gaussian_filter(image, kernel_size=9, sigma=10):
    return cv2.GaussianBlur(image, (kernel_size, kernel_size), sigma)


# 3. Average filter
def average_filter(image, kernel_size=5):
    return cv2.blur(image, (kernel_size, kernel_size))

# Histogram equalization (whole image at once)
def histogram_equalization(image):
    return cv2.equalizeHist(image)


# CLAHE (contrast changed in small tiles)
def clahe_equalization(image, clip_limit=1.0, tile_grid_size=(4, 4)):
    clahe = cv2.createCLAHE(
        clipLimit=clip_limit,
        tileGridSize=tile_grid_size
    )
    return clahe.apply(image)

# 2D DFT and its log spectrum
def compute_dft(image):
    dft = np.fft.fft2(image)
    dft_shifted = np.fft.fftshift(dft)
    magnitude_spectrum = np.log1p(np.abs(dft_shifted))

    return dft_shifted, magnitude_spectrum

# Ideal low-pass filter (ILPF)
def ideal_lowpass(image, cutoff=40):
    # 2D DFT
    dft_shifted, _ = compute_dft(image)

    # distance from the centre
    rows, cols = image.shape
    u = np.arange(rows) - rows // 2
    v = np.arange(cols) - cols // 2
    U, V = np.meshgrid(u, v, indexing="ij")
    D = np.sqrt(U**2 + V**2)

    # H = 1 inside the cut-off
    H = (D <= cutoff).astype(np.float64)

    # multiply by H
    filtered_dft = dft_shifted * H

    # back to the image
    filtered_image = np.fft.ifft2(
        np.fft.ifftshift(filtered_dft)
    ).real

    return np.clip(filtered_image, 0, 255).astype(np.uint8)

# Ideal high-pass filter (IHPF)
def ideal_highpass(image, cutoff=30):
    # 2D DFT
    dft_shifted, _ = compute_dft(image)

    # distance from the centre
    rows, cols = image.shape
    u = np.arange(rows) - rows // 2
    v = np.arange(cols) - cols // 2
    U, V = np.meshgrid(u, v, indexing="ij")
    D = np.sqrt(U**2 + V**2)

    # H = 0 inside the cut-off
    H = (D > cutoff).astype(np.float64)

    # multiply by H
    filtered_dft = dft_shifted * H

    # back to the image
    filtered_image = np.fft.ifft2(
        np.fft.ifftshift(filtered_dft)
    ).real

    return np.clip(filtered_image, 0, 255).astype(np.uint8)

# PSNR
def calculate_psnr(reference, enhanced):
    reference = reference.astype(np.float64)
    enhanced = enhanced.astype(np.float64)

    mse = np.mean((reference - enhanced) ** 2)

    if mse == 0:
        return float("inf")

    return 10 * np.log10((255 ** 2) / mse)


# CNR
def calculate_cnr(image, mask):
    image = image.astype(np.float64)

    # liver pixels
    liver = mask == 1

    # ring around the liver
    kernel = np.ones((21, 21), dtype=np.uint8)
    surrounding = cv2.dilate(
        liver.astype(np.uint8), kernel
    ).astype(bool) & ~liver

    # drop very dark pixels
    surrounding = surrounding & (image > 10)

    liver_pixels = image[liver]
    background_pixels = image[surrounding]

    if len(liver_pixels) == 0 or len(background_pixels) == 0:
        return np.nan

    mean_liver = np.mean(liver_pixels)
    mean_background = np.mean(background_pixels)

    std_liver = np.std(liver_pixels)
    std_background = np.std(background_pixels)

    denominator = np.sqrt(std_liver**2 + std_background**2)

    if denominator == 0:
        return np.nan

    return abs(mean_liver - mean_background) / denominator


# Watershed segmentation
def watershed_segmentation(
    image,
    lower_threshold=130,
    upper_threshold=155,
    distance_threshold=20,
    return_steps=False
):
    # Step 1: first threshold
    binary = cv2.inRange(
    image, lower_threshold, upper_threshold
    )

    # Step 2: Dilation
    kernel = np.ones((3, 3), dtype=np.uint8)
    dilated = cv2.dilate(binary, kernel, iterations=1)

    # Step 3: Distance transform
    distance = cv2.distanceTransform(
        dilated, cv2.DIST_L2, 5
    )

    # Step 4: sure foreground
    _, sure_fg = cv2.threshold(
        distance, distance_threshold, 255, 0
    )

    sure_fg = sure_fg.astype(np.uint8)

    # Step 5: Unknown region
    unknown = cv2.subtract(binary, sure_fg)

    # Step 6: Connected components
    _, markers = cv2.connectedComponents(sure_fg)

    connected = markers.copy()

    # Step 7: background becomes 1
    markers = markers + 1

    shifted = markers.copy()

    # Step 8: unknown region = 0
    markers[unknown == 255] = 0

    restored = markers.copy()

    # Step 9: Watershed segmentation
    color_image = cv2.cvtColor(
        image, cv2.COLOR_GRAY2BGR
    )

    markers = cv2.watershed(color_image, markers)

    # Step 10: keep the biggest region
    segmented = np.zeros(image.shape, dtype=np.uint8)

    labels = np.unique(markers)
    labels = labels[labels > 1]

    if len(labels) > 0:
        largest_label = max(
            labels,
            key=lambda label: np.count_nonzero(
                markers == label
            )
        )

        segmented[markers == largest_label] = 255

    # steps for the figures
    if return_steps:
        return {
            "Initial Thresholding": binary,
            "Dilation": dilated,
            "Distance Transform": distance,
            "Second Thresholding": sure_fg,
            "Unknown Region": unknown,
            "Connected Components": connected,
            "Add 1 to Markers": shifted,
            "Restore Unknown Region": restored,
            "Watershed": markers,
            "Final Segmentation": segmented
        }

    return segmented


def dice_iou(predicted, ground_truth):

    p = predicted > 0
    g = ground_truth > 0

    # Intersection
    inter = np.sum(p & g)

    # Union
    union = np.sum(p | g)

    # both areas added
    total = p.sum() + g.sum()

    # Dice
    dsc = 2 * inter / total if total > 0 else np.nan

    # IoU
    iou = inter / union if union > 0 else np.nan

    return dsc, iou



def contour_overlay(image, segmented, ground_truth):

    fig, ax = plt.subplots(figsize=(8, 8))

    # the grey image underneath
    ax.imshow(
        image.T,
        cmap="gray",
        origin="lower",
        vmin=0,
        vmax=255
    )

    # our outline in red
    ax.contour(
        (segmented > 0).T,
        levels=[0.5],
        colors="red",
        linewidths=1.5
    )

    # ground truth outline in green
    ax.contour(
        (ground_truth > 0).T,
        levels=[0.5],
        colors="lime",
        linewidths=1.5
    )

    # Legend
    ax.plot([], [], color="red", label="Predicted Segmentation")
    ax.plot([], [], color="lime", label="Ground Truth")

    ax.legend(loc="upper right")
    ax.axis("off")

    return fig, ax





def prewitt_segmentation(
    image,
    threshold=5,
    min_area=500,
    max_std=3,
    return_steps=False
):
    # Step 1: Prewitt kernels
    kernel_x = np.array([
        [-1, 0, 1],
        [-1, 0, 1],
        [-1, 0, 1]
    ], dtype=np.float64)

    kernel_y = np.array([
        [-1, -1, -1],
        [0, 0, 0],
        [1, 1, 1]
    ], dtype=np.float64)

    # Step 2: x and y gradients
    gx = cv2.filter2D(image, cv2.CV_64F, kernel_x)
    gy = cv2.filter2D(image, cv2.CV_64F, kernel_y)

    # Step 3: Gradient magnitude
    magnitude = np.sqrt(gx**2 + gy**2)

    magnitude = cv2.normalize(
        magnitude, None, 0, 255,
        cv2.NORM_MINMAX
    ).astype(np.uint8)

    # Step 4: threshold the edge map
    _, edges = cv2.threshold(
        magnitude, threshold, 255,
        cv2.THRESH_BINARY
    )

    # Step 5: find the contours
    contours, _ = cv2.findContours(
        edges,
        cv2.RETR_LIST,
        cv2.CHAIN_APPROX_SIMPLE
    )

    # Step 6: drop small contours (noise)
    candidates = [
        c for c in contours
        if cv2.contourArea(c) >= min_area
    ]

    # Step 7: Keep smooth regions only
    smooth_regions = []

    for contour in candidates:
        region = np.zeros(image.shape, dtype=np.uint8)
        cv2.drawContours(region, [contour], -1, 255, -1)

        values = image[region > 0]

        if values.std() < max_std:
            smooth_regions.append((contour, region, values.mean()))

    # Step 8: best smooth region
    segmented = np.zeros(image.shape, dtype=np.uint8)

    if smooth_regions:
        _, best_region, _ = max(
            smooth_regions,
            key=lambda r: cv2.contourArea(r[0]) * r[2]
        )

        segmented = best_region

    # Step 9: return the results
    if return_steps:
        return {
            "Input Image": image,
            "Prewitt X": gx,
            "Prewitt Y": gy,
            "Gradient Magnitude": magnitude,
            "Binary Edges": edges,
            "Final Segmentation": segmented
        }

    return segmented


def morphological_refinement(
    mask,
    method,
    kernel_size=5,
    iterations=1
):
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (kernel_size, kernel_size)
    )

    refined = mask.copy()

    operations = {
        "opening": cv2.MORPH_OPEN,
        "closing": cv2.MORPH_CLOSE
    }

    for operation in method.split("+"):

        refined = cv2.morphologyEx(
            refined,
            operations[operation],
            kernel,
            iterations=iterations
        )

    return refined


# group interface

from pathlib import Path

HAMZA_DATA = Path(__file__).resolve().parent.parent / "Data" / "Liver_Approach1"


def hamza_test_images():
    # names of my test slices
    return sorted(p.stem for p in (HAMZA_DATA / "test" / "images").glob("*.npy"))


def hamza_load(name):
    # load one slice and its mask
    for split in ("test", "train"):
        path = HAMZA_DATA / split / "images" / f"{name}.npy"
        if path.exists():
            mask = np.load(HAMZA_DATA / split / "masks" / f"{name}.npy")
            return {"image": np.load(path), "liver": mask >= 1}
    raise ValueError(f"{name} is not one of my slices")


def hamza_enhance(image):
    # Phase 1: best filter = Gaussian
    return gaussian_filter(image)


def hamza_segment(image):
    # Phase 2: Gaussian, Prewitt, closing
    mask = prewitt_segmentation(hamza_enhance(image))
    mask = morphological_refinement(
        mask, method="closing", kernel_size=15, iterations=4
    )
    return mask > 0


# data: slices and manifest


def build_manifest():
    # list of saved slices
    rows = []
    for split in ("train", "test"):
        for image_path in sorted((HAMZA_DATA / split / "images").glob("*.npy")):
            _, case, _, k = image_path.stem.split("_")
            rows.append({"case": int(case), "slice": int(k), "split": split,
                         "image": f"{split}/images/{image_path.name}",
                         "mask": f"{split}/masks/{image_path.name}"})

    with open(HAMZA_DATA / "manifest.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["case", "slice", "split", "image", "mask"])
        writer.writeheader()
        writer.writerows(rows)
    return rows


def extract_slices(lits_dir):
    # rebuild slices from LiTS
    import nibabel as nib

    lits_dir = Path(lits_dir)
    with open(HAMZA_DATA / "manifest.csv") as f:
        rows = list(csv.DictReader(f))

    for case in sorted({int(r["case"]) for r in rows}):
        volume = nib.load(lits_dir / "volumes" / f"volume-{case}.nii")
        labels = nib.load(lits_dir / "segmentations" / f"segmentation-{case}.nii")

        for r in rows:
            if int(r["case"]) != case:
                continue
            k = int(r["slice"])

            # normalize to 0-255
            image = np.asarray(volume.dataobj[:, :, k], dtype=np.float32)
            image = normalize_ct_slice(image)

            # liver mask (label 1)
            mask = (np.asarray(labels.dataobj[:, :, k]) == 1).astype(np.uint8)

            (HAMZA_DATA / r["image"]).parent.mkdir(parents=True, exist_ok=True)
            (HAMZA_DATA / r["mask"]).parent.mkdir(parents=True, exist_ok=True)
            np.save(HAMZA_DATA / r["image"], image)
            np.save(HAMZA_DATA / r["mask"], mask)

    return len(rows)


# Phase 3 - features

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from group_features import COLUMNS, extract  # noqa: E402

LIVER_CLASS = 1


def hamza_features_csv(path=HAMZA_DATA / "liver_features.csv"):
    # one row per slice
    rows = []
    for split, label in (("train", "Training"), ("test", "Testing")):
        for image_path in sorted((HAMZA_DATA / split / "images").glob("*.npy")):
            image = np.load(image_path)
            predicted = hamza_segment(image)
            rows.append({"image": image_path.stem, "split": label,
                         **extract(image, predicted), "class": LIVER_CLASS})

    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return rows
