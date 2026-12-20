# Liver and tumour segmentation on abdominal CT

**IPPR Group 14** · Python 3.12 · OpenCV · scikit-image · scikit-learn · Tkinter

Compare four approaches to liver and tumour segmentation on CT slices from the LiTS benchmark. The desktop app shows how each method processes a scan, where its predicted outline differs from the reference, and how much the two masks overlap.

[Run the app](#run-the-app) · [Compare methods](#one-slice-three-masks) · [View results](#segmentation-results) · [Explore the code](#contributors-and-code)

![Desktop app showing the original CT, Gaussian smoothing, liver outline, predicted mask and reference mask for case 10, slice 375](docs/images/lits-prototype.webp)

*Case 10, slice 375. Liver Approach 2 scored **0.977 Dice** on this slice and averaged **0.961 Dice** across 10 test slices.*

## One slice, three masks

[Md Ariful Islam’s Liver Approach 2](Algorithms/Liver_Approach2.py) compares two ways of deciding which pixels belong to the liver. The images below use the same test slice as the app screenshot. Red traces the prediction and green traces the reference.

| Multi-Otsu | Region Growing | Region Growing after cleanup |
| :---: | :---: | :---: |
| ![Multi-Otsu includes the liver and surrounding tissue](docs/images/multi-otsu.png) | ![Region Growing isolates the connected liver region](docs/images/region-growing.png) | ![Final liver outline closely follows the reference](docs/images/final.png) |
| Dice 0.466 | Dice 0.942 | **Dice 0.977** |

Multi-Otsu groups pixels by intensity. On this slice, it also picks up tissue far from the liver. Region Growing starts at an automatically selected point and follows connected pixels with similar intensity. This removes much of the extra tissue. The remaining improvement comes from cleaning up the mask.

<details>
<summary>How Liver Approach 2 selects and refines the mask</summary>

1. **Enhance the CT slice.** Among six filters, a 5 × 5 Gaussian kernel gave the highest contrast-to-noise ratio (1.20) while meeting the 28 dB image fidelity threshold. Its peak signal-to-noise ratio was 28.72 dB.
2. **Find a seed.** The detector looks for a uniform region and selects a point away from its boundary. The seed fell inside the reference liver mask on all 40 training slices.
3. **Grow the region.** The algorithm selects connected pixels within ±10 intensity levels of the local reference value.
4. **Clean the mask.** A 3 × 3 opening removes small regions. The algorithm keeps the largest connected component, applies a 25 × 25 closing and fills holes.

[Explore the parameter comparisons and experiments](Notebooks/Liver_Approach2.ipynb)

</details>

## Segmentation results

The table reports mean overlap for Liver Approach 2. Dice and intersection over union (IoU) both reach 1 when the prediction matches the reference exactly.

| Method | Evaluation set | Mean Dice | Mean IoU |
| --- | --- | ---: | ---: |
| Multi-Otsu | 40 training slices | 0.615 | 0.458 |
| Region Growing | 40 training slices | 0.909 | 0.836 |
| Region Growing after cleanup | 40 training slices | 0.947 | 0.900 |
| Region Growing with Watershed after cleanup | 10 test slices | 0.929 | 0.868 |
| **Region Growing after cleanup** | **10 test slices** | **0.961** | **0.925** |

Adding Watershed improved the training Dice before cleanup. Once both methods used the same cleanup steps, Region Growing alone scored higher on the test slices. All 10 final masks scored at least 0.75 Dice.

**What the classifier measures.** The app uses Extra Trees to classify a mask using 16 shape, texture and intensity features. The 99% in the screenshot is the model’s probability for the liver class. Dice measures segmentation quality. The classification experiment used synthetic all-zero records for the empty class, which limits what its scores say about real negative scans.

[Group classification notebook](Notebooks/Group_Classification.ipynb) · [Classifier scores](Data/classification_results.csv) · [Feature extraction](Algorithms/group_features.py)

## Run the app

Use **Python 3.12** with Tkinter and a desktop display. The repository includes prepared slices, masks and a trained group classifier. The requirements pin scikit-learn to 1.10.0 to match the saved model. Load the model only from a source you trust.

Clone the repository or extract the downloaded ZIP and open the folder containing `app.py`.

```bash
git clone https://github.com/Arif-AI02/Liver-and-Tumour-Segmentation.git
cd Liver-and-Tumour-Segmentation
```

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

### macOS and Linux

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python app.py
```

### Reproduce the screenshot

1. Select **Md Ariful Islam** and choose **case_10_slice_375**.
2. Click **Load**, then **Enhance** to see the effect of Gaussian smoothing.
3. Click **Segment**, then **Ground truth**. Compare the two masks and look for a liver Dice score of approximately **0.977**.

For a quick check without CT data, run [demo.py](demo.py) with the same environment. It saves an artificial ellipse, filtered image and mask in `synthetic_demo.png`.

## Contributors and code

| Contributor | Approach | Implementation | Experiments |
| --- | --- | --- | --- |
| Hamza Hussein Roble | Liver 1 | [Python](Algorithms/Liver_Approach1.py) | [Notebook](Notebooks/Liver_Approach1.ipynb) |
| Md Ariful Islam | Liver 2 | [Python](Algorithms/Liver_Approach2.py) | [Notebook](Notebooks/Liver_Approach2.ipynb) |
| Muhammad Ghazi Alqubati | Tumour 1 | [Python](Algorithms/Tumour_Approach1.py) | [Notebook](Notebooks/Tumour_Approach1.ipynb) |
| Rakan Khalid A Alshaya | Tumour 2 | [Python](Algorithms/Tumour_Approach2.py) | [Notebook](Notebooks/Tumour_Approach2.ipynb) |

The [desktop app](app.py) reads prepared arrays from [Data](Data/). The [test image gallery](Test_images/) contains 40 PNG previews. To repeat the experiments, run the four individual notebooks before the group classification notebook. Rerunning them can overwrite feature files, results and the saved model.

## Data and limitations

Group 14 prepared a subset of two-dimensional slices and masks from the [LiTS challenge](https://competitions.codalab.org/competitions/17094). The results above describe that subset. The project has no clinical validation and is intended for education and research.

Credit for the original scans and annotations belongs to the LiTS contributors. Follow the applicable dataset terms and permissions when reusing these materials.

Bilic et al. (2023). [The Liver Tumor Segmentation Benchmark (LiTS)](https://doi.org/10.1016/j.media.2022.102680). *Medical Image Analysis*, 84, 102680. [Full bibliography](References.txt)
