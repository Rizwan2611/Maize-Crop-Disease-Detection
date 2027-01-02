# Maize Crop Disease Detection

A deep learning computer vision project for classifying maize (corn) leaf images into four health/disease categories: **Blight**, **Common_Rust**, **Gray_Leaf_Spot**, and **Healthy**.

---

## Current Project Progress

| Phase | Notebook / Artifact | Status | Summary |
| :--- | :--- | :--- | :--- |
| **1. Problem Understanding** | [`notebooks/01_problem_understanding.ipynb`](notebooks/01_problem_understanding.ipynb) | **Completed** | Verified Python ML environment, inspected raw class counts (`4,188` images), and generated initial distribution and sample visualizations. |
| **2. Data Cleaning & Preprocessing** | [`notebooks/02_Data_Cleaning_and_Preprocessing.ipynb`](notebooks/02_Data_Cleaning_and_Preprocessing.ipynb) | **Completed** | Validated all `4,188` images (`0` corrupted), audited dimensions/formats, detected `2` cross-category duplicate pairs via MD5, and standardized all images to `256 x 256` RGB JPEGs. |
| **3. Exploratory Data Analysis** | [`notebooks/03_Exploratory_Data_Analysis.ipynb`](notebooks/03_Exploratory_Data_Analysis.ipynb) | **Completed** | Analyzed processed dataset balance, pixel intensity statistics per category, and RGB channel distributions. |
| **4. Model Prototyping & Diagnostics** | [`notebooks/04_Model_Development_and_Traning.ipynb`](notebooks/04_Model_Development_and_Traning.ipynb) | **Completed** | Built baseline CNN pipeline, added data augmentation, `BatchNormalization`, and balanced `class_weights`, trained for 20 epochs, diagnosed split/shuffle/class-collapse issues, and prototyped a `224 x 224` shuffled `tf.data` pipeline. |
| **5. Consolidated CNN Training** | [`notebooks/05_CNN_Model_Development.ipynb`](notebooks/05_CNN_Model_Development.ipynb) | **In Progress** | Consolidated all data-pipeline fixes (`224 x 224` resizing, full-buffer shuffle, `AUTOTUNE`, `val_dataset` split fix, `EarlyStopping`, `ModelCheckpoint`). Trained Epoch 1 and saved [`notebooks/best_maize_model.keras`](notebooks/best_maize_model.keras); full training completion and final test evaluation are pending. |

---

## Completed Steps & Technical Details

### 1. Problem Understanding (`01_problem_understanding.ipynb`)
- Verified core data-science dependencies (`NumPy 2.5.4`, `Pandas 3.1.1`, `Scikit-learn 1.9.1`).
- Audited the raw `dataset/` folder (`4,188` total images across 4 classes):
  - `Blight`: `1,146` images
  - `Common_Rust`: `1,306` images
  - `Gray_Leaf_Spot`: `574` images *(minority class)*
  - `Healthy`: `1,162` images
- Saved exploratory plots in [`visualizations/class_distribution.png`](visualizations/class_distribution.png) and [`visualizations/sample_leaf_images.png`](visualizations/sample_leaf_images.png).

### 2. Data Cleaning & Preprocessing (`02_Data_Cleaning_and_Preprocessing.ipynb`)
- **Integrity Validation:** Ran `PIL.Image.verify()` on all `4,188` files; confirmed `4,188` valid images and `0` corrupted files.
- **Dimension & Aspect Ratio Audit:** Found `266` unique resolutions ranging from `180 x 116` up to `5184 x 5184` pixels (`3,852` images were already `256 x 256`).
- **Format Audit:** Identified `4,183` JPEG, `4` PNG, and `1` MPO file.
- **Duplicate Detection:** Computed MD5 hashes across all `4,188` images and flagged `2` exact duplicate pairs appearing under conflicting labels (`Blight` vs. `Gray_Leaf_Spot`):
  - `Corn_Gray_Spot (564).jpg` and `Corn_Blight (1104).jpg`
  - `Corn_Gray_Spot (19).jpg` and `Corn_Blight (77).jpg`
- **Standardization:** Converted all images to `RGB`, applied aspect-preserving Lanczos resize and black-border padding (`ImageOps.pad`) to `256 x 256`, and exported `4,188` JPEG images (quality `95`) to `processed_dataset/`.
- **Filename Collision Fix:** Resolved a stem collision between `Corn_Blight (1).jpg` and `Corn_Blight (1).jpeg` by saving the `.jpeg` image as `Corn_Blight (1)_jpeg.jpg`, ensuring all `4,188` processed files remain intact.

### 3. Exploratory Data Analysis (`03_Exploratory_Data_Analysis.ipynb`)
- Verified every processed image across all 4 categories has uniform `(256, 256)` dimensions, `RGB` mode, and `JPEG` format.
- Computed class-level mean pixel intensities:
  - `Healthy`: `137.68` (brightest on average)
  - `Gray_Leaf_Spot`: `109.06`
  - `Blight`: `106.85`
  - `Common_Rust`: `84.39`
- Inspected RGB color-channel histograms to compare intensity spread across Red, Green, and Blue channels.

### 4. Model Development, Training & Diagnostics (`04_Model_Development_and_Traning.ipynb`)
- **Dataset Preparation:** Loaded `4,188` processed image paths, filtered out `4` filenames (`4,184` images remaining), encoded string labels (`Blight: 0`, `Common_Rust: 1`, `Gray_Leaf_Spot: 2`, `Healthy: 3`), and performed a stratified **70% / 15% / 15%** split:
  - Training: `2,928` images (`Blight: 801`, `Common_Rust: 914`, `Gray_Leaf_Spot: 400`, `Healthy: 813`)
  - Validation: `628` images (`Blight: 171`, `Common_Rust: 196`, `Gray_Leaf_Spot: 86`, `Healthy: 175`)
  - Testing: `628` images (`Blight: 172`, `Common_Rust: 196`, `Gray_Leaf_Spot: 86`, `Healthy: 174`)
- **CNN Architecture:** Sequential model (`TensorFlow 2.22.0` / `Keras 3.16.0`) with:
  - Inline augmentation (`RandomFlip("horizontal")`, `RandomRotation(0.08)`, `RandomZoom(0.1)`)
  - Three convolutional blocks (`Conv2D` with `32`, `64`, and `128` `3x3` ReLU filters + `BatchNormalization` + `MaxPooling2D`)
  - `GlobalAveragePooling2D` -> `Dense(128, activation="relu")` -> `Dropout(0.5)` -> `Dense(4, activation="softmax")`
- **Class Balancing & Training:** Computed balanced class weights (`{0: 0.9139, 1: 0.8009, 2: 1.83, 3: 0.9004}`) and trained for 20 epochs with `adam` and `sparse_categorical_crossentropy`, reaching `92.38%` training accuracy (`loss: 0.2258`) and `87.58%` validation accuracy (`val_loss: 0.2930`) in the updated run.
- **Diagnostics & Fixes Identified:** Earlier test evaluation recorded `83.28%` test accuracy where `Gray_Leaf_Spot` was heavily confused with `Blight` (`84` of `86` samples), and notebook audits caught two pipeline bugs (`val_dataset` pointing to `test_paths` and unshuffled `train_dataset`) plus a shift to `(224, 224)` inputs with `AUTOTUNE` parallel preprocessing.

### 5. Consolidated CNN Pipeline (`05_CNN_Model_Development.ipynb`)
- Cleanly combines all pipeline improvements (`224 x 224` resizing via `tf.image.decode_image` + `tf.image.resize`, full-buffer shuffling `buffer_size=len(train_paths)` with `seed=42`, `val_dataset` using `(val_paths, val_labels)`, parallel `.map(..., num_parallel_calls=AUTOTUNE)`, and `.prefetch(AUTOTUNE)`).
- Summarizes the augmented + BatchNorm CNN (`111,172` total parameters: `110,724` trainable, `448` non-trainable).
- Configures `EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)` and `ModelCheckpoint("best_maize_model.keras", monitor="val_loss", save_best_only=True)`.
- **Current Run State:** Executed through model compilation and Epoch 1 of 20 (`accuracy: 0.7476`, `loss: 0.6659`, `val_accuracy: 0.4045`, `val_loss: 1.2939`), saving [`notebooks/best_maize_model.keras`](notebooks/best_maize_model.keras); Epoch 2 paused at step `50/92`, with remaining epochs, test evaluation, confusion matrix plotting, and final `maize_disease_cnn.keras` export ready to run.

---

## Imports Reference Across the Project

### Python Standard Library
| Import | Used In | Purpose |
| :--- | :--- | :--- |
| `os` | Notebooks 01–05 | Traverse class directories (`os.listdir`), join paths (`os.path.join`), inspect file extensions (`os.path.splitext`), and create output directories (`os.makedirs`). |
| `sys` | Notebook 04 | Print the active Python version (`sys.version`) and virtual environment executable path (`sys.executable`). |
| `random` | Notebook 01 | Randomly select one sample image per class (`random.choice`) for visual inspection. |
| `hashlib` | Notebook 02 | Compute MD5 file checksums (`hashlib.md5`) on raw image bytes to detect exact cross-category duplicate files. |
| `collections.Counter` | Notebook 02 | Count image formats (`JPEG`, `PNG`, `MPO`), file extensions, and filename stems to detect naming collisions. |
| `collections.defaultdict` | Notebook 02 | Group `(category, filename)` pairs sharing the same MD5 hash into duplicate buckets. |

### Numerical Computing, Data & Visualization
| Import | Used In | Purpose |
| :--- | :--- | :--- |
| `numpy as np` | Notebooks 01, 03, 04, 05 | Convert images to numeric arrays, compute pixel statistics (`mean`, `min`, `max`), encode label arrays, count class occurrences (`np.bincount`), and convert predicted probabilities to class indices (`np.argmax`). |
| `pandas as pd` | Notebooks 01, 02, 03, 04, 05 | Store and tabulate class counts, image dimensions, aspect ratios, and average pixel intensities in DataFrames. |
| `matplotlib.pyplot as plt` | Notebooks 01–05 | Create and save class distribution plots, sample image grids, duplicate comparisons, RGB histograms, training/validation accuracy & loss curves, and confusion matrix heatmaps. |
| `seaborn as sns` | Notebooks 01, 03 | Render clean categorical bar charts (`sns.barplot`) for dataset distribution and average pixel intensity. |

### Image Processing & Notebook Display
| Import | Used In | Purpose |
| :--- | :--- | :--- |
| `PIL.Image` | Notebooks 01, 02, 03 | Open images, inspect formats/dimensions/modes, verify integrity (`img.verify()`), and convert images to `RGB`. |
| `PIL.ImageOps` | Notebook 02 | Resize and pad images to uniform `256 x 256` squares using `ImageOps.pad` with `Image.Resampling.LANCZOS` without distorting aspect ratios. |
| `IPython.display.display` | Notebooks 02, 03 | Render full-detail duplicate images and formatted Pandas DataFrames directly inside notebook cell outputs. |

### Scikit-Learn (Data Splitting, Balancing & Evaluation)
| Import | Used In | Purpose |
| :--- | :--- | :--- |
| `sklearn` | Notebook 01 | Confirm the installed Scikit-learn version during environment verification. |
| `sklearn.model_selection.train_test_split` | Notebooks 04, 05 | Split image paths and labels into stratified 70% train, 15% validation, and 15% test sets while preserving class ratios. |
| `sklearn.preprocessing.LabelEncoder` | Notebook 04 | Imported alongside label-encoding utilities (explicit `label_map` dictionary is used to map class names to `0–3`). |
| `sklearn.utils.class_weight.compute_class_weight` *(also `sklearn.utils.compute_class_weight`)* | Notebooks 04, 05 | Compute balanced inverse-frequency weights (`"balanced"`) to counteract class imbalance (especially for `Gray_Leaf_Spot`). |
| `sklearn.metrics.confusion_matrix` | Notebooks 04, 05 | Compute the 4×4 matrix comparing true vs. predicted disease labels on the test dataset. |
| `sklearn.metrics.classification_report` | Notebooks 04, 05 | Generate per-class precision, recall, F1-score, and overall accuracy reports. |

### TensorFlow & Keras (Deep Learning & Data Pipelines)
| Import | Used In | Purpose |
| :--- | :--- | :--- |
| `tensorflow as tf` | Notebooks 04, 05 | Core deep learning framework: `tf.data.Dataset` pipelines (`from_tensor_slices`, `.map`, `.shuffle`, `.batch`, `.prefetch`), `tf.io.read_file`, `tf.image.decode_jpeg` / `decode_image`, `tf.image.resize`, `tf.keras.Sequential`, and `tf.keras.layers`. |
| `tensorflow.data.AUTOTUNE` | Notebook 04 *(used via `tf.data.AUTOTUNE` in 04 & 05)* | Dynamically tune parallel data loading and prefetching threads for optimal input pipeline throughput. |
| `keras` | Notebook 04 | Check the installed Keras version (`3.16.0`). |
| `tensorflow.keras.layers`, `tensorflow.keras.models` | Notebook 05 | Imported for modular Keras layer and model building (`Conv2D`, `BatchNormalization`, `MaxPooling2D`, `GlobalAveragePooling2D`, `Dense`, `Dropout`, augmentation layers). |
| `keras.src.callbacks.model_checkpoint`, `keras.src.callbacks.early_stopping` | Notebook 05 | Imported at module level alongside `tf.keras.callbacks.EarlyStopping` and `tf.keras.callbacks.ModelCheckpoint` used to stop training on stalled `val_loss` and save `best_maize_model.keras`. |

---

## Repository Structure

```text
Maize-Crop-Disease-Detection/
├── .gitignore
├── README.md
├── requirements.txt
├── notebooks/
│   ├── 01_problem_understanding.ipynb
│   ├── 02_Data_Cleaning_and_Preprocessing.ipynb
│   ├── 03_Exploratory_Data_Analysis.ipynb
│   ├── 04_Model_Development_and_Traning.ipynb
│   ├── 05_CNN_Model_Development.ipynb
│   └── best_maize_model.keras
├── visualizations/
│   ├── class_distribution.png
│   └── sample_leaf_images.png
├── models/          # Reserved for exported production models (empty locally)
├── report/          # Reserved for final project report (empty locally)
├── dataset/         # Raw dataset (4,188 images, git-ignored)
└── processed_dataset/ # Standardized 256x256 RGB dataset (4,188 images, git-ignored)
```

---

## Pending / Next Steps
1. Complete the full 20-epoch (or early-stopped) training run in [`notebooks/05_CNN_Model_Development.ipynb`](notebooks/05_CNN_Model_Development.ipynb) and execute test evaluation, loss curves, `classification_report`, confusion matrix, and model export (`maize_disease_cnn.keras`).
2. Compare `Gray_Leaf_Spot` vs. `Blight` recall after the `224 x 224` shuffled pipeline fix and consider transfer learning (e.g., MobileNetV2 / EfficientNet) if further accuracy gains are needed.
3. Populate `requirements.txt` with pinned package versions and store final model artifacts and summary reports in `models/` and `report/`.
