# Liver and tumour segmentation on LiTS CT slices

IPPR Group 14 compared four classical image processing approaches for segmenting liver tissue and tumours in abdominal CT slices. The project includes a Tkinter prototype, five experiment notebooks and a shared module for extracting 16 shape, texture and intensity features.

## Contributors

| Contributor | Implementation |
| --- | --- |
| Hamza Hussein Roble | [Liver Approach 1](Algorithms/Liver_Approach1.py) |
| Md Ariful Islam | [Liver Approach 2](Algorithms/Liver_Approach2.py) |
| Muhammad Ghazi Alqubati | [Tumour Approach 1](Algorithms/Tumour_Approach1.py) |
| Rakan Khalid A Alshaya | [Tumour Approach 2](Algorithms/Tumour_Approach2.py) |

## Run the group prototype

The prepared project subset is included. No separate volume download or training step is needed for the prototype. Use Python 3.12 with Tkinter. In the project root, run the following commands in Windows PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

If Python is missing from PATH, use the full path to your Python 3.12 executable for the first command. On Linux or macOS use `python3.12` and `.venv/bin/python` instead.

Choose a contributor and a test slice. Select **Load**, **Enhance**, **Segment** and **Ground truth**. Red outlines show predictions and green outlines show reference masks.

- `Data/` contains the prepared slices and masks, feature files, results and group classifier. Use the pinned scikit-learn version for compatibility. Only load model files from a trusted source.
- `Test_images/` contains 40 PNG previews. The application reads the prepared arrays in Data.
- `Notebooks/` contains the original notebooks with saved results. To repeat the experiments, launch Jupyter in the same environment and run the four individual notebooks before Group_Classification.ipynb. Rerunning may replace saved results and model files.

See [the original setup notes](README.txt) for details.

## Try the synthetic demo

With Python 3.12 in a fresh virtual environment, run these commands from the repository root.

```sh
python -m pip install numpy opencv-python pandas scipy scikit-image
python demo.py
```

Open `synthetic_demo.png` to see the input, filtered image and mask from left to right. This checks that Liver Approach 2 runs on a simple ellipse. It does not measure performance on CT scans.

## Liver Approach 2 results

Md Ariful Islam compared six enhancement methods and selected 5 × 5 Gaussian smoothing. Region Growing used an automatic seed and an intensity tolerance of ±10. Mask cleanup included a 3 × 3 opening, largest component selection, a 25 × 25 closing and hole filling.

| Method | Slices | Mean Dice | Mean IoU |
| --- | --- | ---: | ---: |
| Multi-Otsu before cleanup | 40 training | 0.615 | 0.458 |
| Region Growing before cleanup | 40 training | 0.909 | 0.836 |
| Region Growing after cleanup | 40 training | 0.947 | 0.900 |
| Region Growing after cleanup | 10 test | 0.961 | 0.925 |

These are the original [notebook](Notebooks/Liver_Approach2.ipynb) results on a small subset. They describe mask overlap. The separate classification experiment used synthetic zero-valued negative records, limiting conclusions about real negative scans. This is an educational project with no clinical validation.

## Data and references

See the [LiTS challenge](https://competitions.codalab.org/competitions/17094), [Bilic et al. (2023)](https://doi.org/10.1016/j.media.2022.102680) and [project bibliography](References.txt). Follow the terms of your dataset source. 

Group 14 selected two-dimensional slices from the LiTS CT volumes, prepared arrays and reference masks, and generated image previews and experimental outputs. This repository contains the project subset, not the entire LiTS benchmark. Credit for the original imaging data and annotations belongs to the LiTS contributors. The original dataset terms and any applicable permissions continue to apply. No separate software licence is granted here.
