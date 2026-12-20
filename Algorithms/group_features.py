
import cv2
import numpy as np

LEVELS = 32
# GLCM directions
OFFSETS = [(0, 1), (-1, 1), (-1, 0), (-1, -1)]

COLUMNS = ["image", "split", "area", "perimeter", "circularity", "compactness", "eccentricity",
           "solidity", "perimeter_area_ratio", "glcm_contrast", "glcm_energy", "glcm_homogeneity",
           "glcm_correlation", "glcm_entropy", "mean_intensity", "variance_intensity",
           "skewness_intensity", "kurtosis_intensity", "class"]
FEATURES = COLUMNS[2:-1]


def shape_features(mask):
    # shape features
    m = np.ascontiguousarray(mask > 0, dtype=np.uint8)
    area = float(m.sum())
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    perimeter = sum(cv2.arcLength(c, True) for c in contours)

    # eccentricity
    points = np.argwhere(m).astype(np.float64)
    centered = points - points.mean(axis=0)
    small, big = np.linalg.eigvalsh(centered.T @ centered / area)
    eccentricity = np.sqrt(1 - np.clip(small / big, 0, 1)) if big > 0 else 0.0

    # solidity
    hull = cv2.convexHull(np.vstack(contours))
    hull_img = np.zeros_like(m)
    cv2.fillConvexPoly(hull_img, hull, 1)
    solidity = area / hull_img.sum()

    return {"area": area,
            "perimeter": perimeter,
            "circularity": 4 * np.pi * area / perimeter ** 2 if perimeter > 0 else 0.0,
            "compactness": perimeter ** 2 / area,
            "eccentricity": eccentricity,
            "solidity": solidity,
            "perimeter_area_ratio": perimeter / area}


def glcm(levels, mask, dr, dc):
    # GLCM inside the mask
    h, w = levels.shape
    r0, r1 = max(0, -dr), min(h, h - dr)
    c0, c1 = max(0, -dc), min(w, w - dc)
    a, b = levels[r0:r1, c0:c1], levels[r0 + dr:r1 + dr, c0 + dc:c1 + dc]
    both = mask[r0:r1, c0:c1] & mask[r0 + dr:r1 + dr, c0 + dc:c1 + dc]
    P = np.zeros((LEVELS, LEVELS))
    np.add.at(P, (a[both], b[both]), 1)
    P = P + P.T
    total = P.sum()
    return P / total if total else P


def texture_features(img, mask):
    # average the directions
    levels = img.astype(np.uint8) // 8
    mask = mask > 0
    i, j = np.indices((LEVELS, LEVELS))
    rows = []
    for dr, dc in OFFSETS:
        P = glcm(levels, mask, dr, dc)
        if not P.any():
            continue
        mi, mj = (i * P).sum(), (j * P).sum()
        si, sj = np.sqrt(((i - mi) ** 2 * P).sum()), np.sqrt(((j - mj) ** 2 * P).sum())
        correlation = 1.0
        if min(si, sj) >= 1e-15:
            correlation = ((i - mi) * (j - mj) * P).sum() / (si * sj)
        nz = P[P > 0]
        rows.append([((i - j) ** 2 * P).sum(),
                     np.sqrt((P ** 2).sum()),
                     (P / (1 + (i - j) ** 2)).sum(),
                     correlation,
                     -(nz * np.log2(nz)).sum()])
    names = ["glcm_contrast", "glcm_energy", "glcm_homogeneity", "glcm_correlation", "glcm_entropy"]
    if not rows:
        return dict.fromkeys(names, 0.0)
    return dict(zip(names, np.mean(rows, axis=0)))


def intensity_features(img, mask):
    # grey values inside the mask
    v = img[mask > 0].astype(np.float64)
    mean, variance = v.mean(), v.var()
    skewness = kurtosis = 0.0
    if variance > 0:
        z = (v - mean) / np.sqrt(variance)
        skewness = (z ** 3).mean()
        kurtosis = (z ** 4).mean() - 3
    return {"mean_intensity": mean,
            "variance_intensity": variance,
            "skewness_intensity": skewness,
            "kurtosis_intensity": kurtosis}


def extract(img, mask):
    """Get the 16 features."""
    img, mask = np.asarray(img), np.asarray(mask)
    if img.ndim != 2 or mask.shape != img.shape:
        raise ValueError("Expected a 2D slice and a mask with the same shape")
    if img.dtype.kind not in "buif" or not np.all((img >= 0) & (img <= 255)):
        raise ValueError("Expected finite grayscale values in the range 0–255")
    if not (mask > 0).any():
        return dict.fromkeys(FEATURES, 0.0)
    return {**shape_features(mask), **texture_features(img, mask), **intensity_features(img, mask)}
