IPPR group assignment (CT036-3-3-IPPR), Group 14, LiTS liver CT
Liver and tumour segmentation with classical image processing.

MEMBERS
  Hamza Hussein Roble        Liver Approach 1     Algorithms/Liver_Approach1.py     Notebooks/Liver_Approach1.ipynb
  Md Ariful Islam            Liver Approach 2     Algorithms/Liver_Approach2.py     Notebooks/Liver_Approach2.ipynb
  Muhammad Ghazi Alqubati    Tumour Approach 1    Algorithms/Tumour_Approach1.py    Notebooks/Tumour_Approach1.ipynb
  Rakan Khalid A Alshaya     Tumour Approach 2    Algorithms/Tumour_Approach2.py    Notebooks/Tumour_Approach2.ipynb

FOLDERS
  app.py        the group prototype
  Algorithms    one file per member, and group_features.py (the 16 features everyone uses)
  Data          each member's slices (.npy) and feature file, and the group files
  Notebooks     one notebook per member, and Group_Classification.ipynb
  Test_images     the 40 test slices as PNG (10 per member, one folder each), the same
                  slices the prototype shows. They are for viewing only; the app reads Data.
  References.txt  the references used in the report

SETUP (one time)
  Python 3.12 or newer is needed (scikit-learn 1.10.0 does not install on older versions).
  Open a terminal in this folder and run:

      pip install -r requirements.txt

  scikit-learn must be version 1.10.0, because the saved classifier was made with it.

RUN THE PROTOTYPE
      python app.py

  Pick a member, pick one or more test images (at most 10 per member), then press
  1 Load, 2 Enhance, 3 Segment and 4 Ground truth.
  Enhance shows the image after the member's Phase 1 filter. Segment shows the mask and the
  overlays (red line = our segmentation, green line = ground truth), the Dice, and the class
  that the saved group classifier gives to the mask (Phase 3). Ground truth shows the correct
  mask alone. The table under the pictures has the test results of all group classifiers.
  The Organ box picks which organ is shown. Muhammad and Rakan can choose Tumour or Liver
  (their code finds the liver first). Hamza and Ariful have Liver only.
  If the window says a module is missing, run pip install -r requirements.txt again.

RUN THE NOTEBOOKS
      jupyter notebook

  Open a notebook from the Notebooks folder and choose Run All. The order is:
  1. The four member notebooks (any order). Each one ends by saving its feature file in Data.
  2. Group_Classification.ipynb. Its first step joins the four feature files, one after the
     other, into Data/group_features.csv. Then it trains the classifiers and saves
     classification_results.csv and group_classifier.joblib.

  The LiTS dataset is not needed. All the slices are already saved in Data as .npy files.
  Tumour_Approach1.ipynb takes a few minutes because it tries many settings.
  If a folder named LiTS (with volumes and segmentations inside) sits next to this folder,
  Tumour_Approach1.ipynb builds its slices again from it. Without that folder it uses the saved ones.

GROUP FILES IN Data
  group_features.csv            227 rows: class 0 = no liver and no tumour (rows of zeros),
                                1 = liver, 2 = tumour
  classification_results.csv    one row per classifier (the prototype shows it)
  group_classifier.joblib       the trained classifier, saved to use without training again
