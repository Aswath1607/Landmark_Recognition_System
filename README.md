# Street View: Google Landmark Recognition System

https://colab.research.google.com/drive/1vSoqInOyrarzFichB_CybREUXiFCf7-K?usp=sharing

## 1. Project Overview
This project implements an end-to-end **Google Street View Landmark Recognition System** using deep convolutional neural networks (CNNs) in TensorFlow/Keras. Given street-level architectural and landmark imagery, the model learns hierarchical spatial features and classifies images into their corresponding `landmark_id` categories.

The repository includes:
- **`Landmark_Recognition_System_Landmark_Recognition_GUVI.ipynb`**: Complete Google Colab notebook replicating the module workflow, including dataset preparation, exploratory data analysis, class balancing (undersampling + oversampling), Keras data augmentation, 5-block CNN training, learning curve diagnostics, and test set evaluation.
- **`Landmark_Recognition_System_landmark_recognition.py`**: Standalone modular Python script for local or server execution.
- **`Landmark_Recognition_System_requirements.txt`**: Python package dependencies required to execute the project.

---

## 2. Dataset & Preprocessing
### Dataset Structure (`Google Landmark Recognition 2021` Schema)
- **Metadata (`train.csv`)**: Maps each unique 16-character image hash (`id`) to its ground-truth `landmark_id` label (spanning up to 1.58M images across 81,313 classes in the full Kaggle benchmark).
- **Hierarchical Storage**: Images are organized by the first three characters of their hash ID (`train/<id[0]>/<id[1]>/<id[2]>/<id>.jpg`) for fast filesystem lookup.
- **Built-in Fallback Generator**: If the full Kaggle dataset is not mounted at `../input/landmark-recognition-2021`, `prepare_landmark_dataset()` automatically generates a structured multi-class landmark dataset following the exact `train.csv` and folder hierarchy so the notebook executes out-of-the-box.

### Preprocessing & Class Balancing Pipeline
1. **Subset Filtering (`MIN_CLASS` to `MAX_CLASS`)**: Filters landmark IDs within `(0, 500]` to build a tractable multi-class training subset (`186` classes / `3,218` images in the reference notebook).
2. **Majority-Class Undersampling**: Caps over-represented landmarks at `UNDERSAMPLING_THRESHOLD = 80` samples per class to prevent dominant classes from skewing gradients.
3. **Resizing & Normalization**: Resizes all images to **`128 × 128 × 3`** (`IMG_SIZE = 128`) and scales RGB pixel intensities to **`[0, 1]`** (`float32`).
4. **Train / Validation / Test Split**: Splits data into **90% train+test / 10% validation**, followed by **95% train / 5% test** (`random_state=42`, `shuffle=True`).
5. **Minority-Class Oversampling & Class Weights**: Oversamples under-represented classes up to `OVERSAMPLING_THRESHOLD` (`0.2 * UNDERSAMPLING_THRESHOLD`) and computes balanced `class_weight` dictionaries via `sklearn.utils.class_weight`.

---

## 3. Methodology & CNN Architecture
The model (`create_model()`) combines real-time geometric/photometric data augmentation with a 5-stage Convolutional Neural Network:
1. **On-the-Fly Data Augmentation**:
   - `RandomZoom(height_factor=(-0.2, 0.2))`
   - `RandomContrast(0.4)`
   - `RandomTranslation(height_factor=(-0.2, 0.2), width_factor=(-0.2, 0.2))`
   - `RandomRotation(factor=(-0.1, 0.1))`
2. **5-Block Feature Extractor**:
   - **Block 1**: `Conv2D(32, 3×3, ReLU, same)` → `BatchNormalization` → `MaxPool2D(2×2)`
   - **Block 2**: `Conv2D(64, 3×3, ReLU, same)` → `BatchNormalization` → `MaxPool2D(2×2)`
   - **Block 3**: `Conv2D(128, 3×3, ReLU, same)` → `BatchNormalization` → `MaxPool2D(2×2)`
   - **Block 4**: `Conv2D(256, 3×3, ReLU, same)` → `BatchNormalization` → `MaxPool2D(2×2)`
   - **Block 5**: `Conv2D(512, 3×3, ReLU, same)` → `BatchNormalization` → `MaxPool2D(2×2)`
3. **Regularized Classification Head**:
   - `Flatten()` → `Dense(512, ReLU, L2(0.01))` → `Dropout(0.5)` → `BatchNormalization()` → `Dense(N_CLASS, Softmax)`.
4. **Optimization & Callbacks**:
   - Trained using **SGD with Momentum** (`lr=0.01, momentum=0.9`) and `sparse_categorical_crossentropy` loss.
   - Controlled by `EarlyStopping` (`patience=15`, `restore_best_weights=True`), `ReduceLROnPlateau` (`factor=0.7`), and `ModelCheckpoint` (`best-weights.weights.h5`).

---

## 4. Steps to Run the Project

### Option A: Google Colab (Recommended)
1. Upload `Landmark_Recognition_System_Landmark_Recognition_GUVI.ipynb` to [Google Colab](https://colab.research.google.com/).
2. *(Optional)* Enable GPU acceleration via **Runtime → Change runtime type → T4 GPU**.
3. Click **Runtime → Run all** to execute all cells sequentially.
4. Once training finishes, press **Ctrl + S** to save all learning curves, confusion matrices, and visual test predictions inside the notebook.

### Option B: Local Environment
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the standalone script:
   ```bash
   python landmark_recognition.py
   ```

---

## 5. Results & Insights
### Evaluation & Diagnostics
- **Learning Curves**: Plots training vs. validation `loss` and `sparse_categorical_accuracy` across epochs, highlighting the minimum validation loss and peak validation accuracy (`~67.08%` validation accuracy vs. `~99.95%` training accuracy in the reference run).
- **Test Set Metrics**: Evaluates held-out test samples using `model.evaluate()`, a multi-class `classification_report` (precision, recall, F1-score), a Seaborn confusion matrix heatmap, and a visual grid of predicted `landmark_id` labels with confidence percentages.

### Challenges & Potential Improvements
- **Train-Validation Overfitting Gap**: A custom CNN trained from scratch can memorize training views (`~99.9%` train vs. `~67%` validation accuracy). Replacing the scratch feature extractor with a pretrained **EfficientNetB0 / ResNet50** backbone (Transfer Learning) improves generalization on unseen viewpoints.
- **Extreme Long-Tail Class Imbalance**: Real-world landmark datasets contain thousands of classes with only 1–2 images alongside famous monuments with thousands of images. Combining **ArcFace / CosFace metric learning** with **focal loss** handles extreme class imbalance more effectively than standard softmax cross-entropy.
- **Background Clutter & Occlusions**: Street-view photos frequently include pedestrians, vehicles, and trees; **random erasing (Cutout)** augmentation and higher input resolution (`224 × 224`) help the network focus on architectural landmarks.
