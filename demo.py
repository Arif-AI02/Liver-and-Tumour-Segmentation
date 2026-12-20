"""Run Liver Approach 2 on an artificial shape without using patient data."""
import cv2
import numpy as np
from Algorithms import Liver_Approach2 as liver


def main():
    image = np.full((256, 256), 25, dtype=np.uint8)
    cv2.ellipse(image, (128, 128), (85, 55), 20, 0, 360, 145, -1)
    enhanced = liver.enhance(image, liver.FINAL_ENHANCEMENT)
    mask = liver.ariful_segment(enhanced)
    if mask.shape != image.shape or not 0 < np.count_nonzero(mask) < mask.size:
        raise RuntimeError("Expected a nonempty mask covering part of the image.")
    if not cv2.imwrite("synthetic_demo.png", np.hstack([image, enhanced, mask])):
        raise OSError("Could not save synthetic_demo.png")
    print("Saved synthetic_demo.png (input, filtered image, mask).")


if __name__ == "__main__":
    main()
