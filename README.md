# White Blood Cell (WBC) Classification Using Machine Learning

A CNN-based system that classifies microscopic white blood cell images into four categories — **Eosinophil, Lymphocyte, Monocyte, and Neutrophil** — to assist rapid, automated WBC differential counting.

Field Project — B.Tech (Information Technology), VNR Vignana Jyothi Institute of Engineering & Technology, 2026.

---

## 1. Problem

Manual WBC differential counting by hematologists is slow, subjective, and requires expert skill. This project automates it with a deep learning image classifier, wrapped in a web app so a user can upload a blood smear image and get an instant prediction with a confidence score.

## 2. Dataset

- **Source:** Kaggle — [Blood Cell Images](https://www.kaggle.com/datasets/paultimothymooney/blood-cells) (derived from the BCCD dataset)
- **Size:** ~12,500 labeled JPEG microscopic images across 4 classes
- **Split:** Train ~70–80% (~9,500 images), Validation ~10–15% (~1,500), Test ~10–15% (~1,500)
- **Preprocessing:** resized to 64×64 (custom CNN) or 224×224 (MobileNetV2 variant), pixel values normalized ([0,1] or MobileNetV2's [-1,1] preprocessing), on-the-fly augmentation (flip, rotation, zoom, contrast) via Keras `ImageDataGenerator` / `tf.data` pipelines to reduce overfitting.


The 4 blood cell classes are:
<img width="516" height="467" alt="image" src="https://github.com/user-attachments/assets/d9b9a65d-8ac8-4927-95f2-5be91dda4402" />

## 3. Models

Two model variants were built and compared:

### 3.1 Custom CNN (built from scratch)

A simple Sequential CNN trained end-to-end on 64×64 images:

| Layer | Type | Parameters | Output Shape |
|---|---|---|---|
| Conv2D_1 | Convolutional | 32 filters, 3×3, ReLU | (62, 62, 32) |
| MaxPooling2D_1 | Pooling | 2×2 | (31, 31, 32) |
| Conv2D_2 | Convolutional | 64 filters, 3×3, ReLU | (29, 29, 64) |
| MaxPooling2D_2 | Pooling | 2×2 | (14, 14, 64) |
| Flatten | Reshape | — | (12544,) |
| Dense_1 | Fully Connected | 128 units, ReLU | (128,) |
| Dense_2 (Output) | Fully Connected | 4 units, Softmax | (4,) |

- **Params:** ~1.65M trainable
- **Compile:** Adam optimizer (lr = 0.001), categorical crossentropy loss, accuracy metric
- **Training:** 10 epochs, batch size 32, on Google Colab with a Tesla T4 GPU
- **Result:** ~77% training accuracy, ~73% validation accuracy, ~26 MB model size

```python
model = Sequential([
    Conv2D(32, (3,3), activation="relu", input_shape=(64,64,3)),
    MaxPooling2D(2,2),
    Conv2D(64, (3,3), activation="relu"),
    MaxPooling2D(2,2),
    Flatten(),
    Dense(128, activation="relu"),
    Dense(4, activation="softmax")
])
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.fit(train_data, epochs=10, validation_data=test_data)
model.save('wbc_model.keras')
```

### 3.2 MobileNetV2 Transfer Learning (fine-tuned variant)

- Backbone: **MobileNetV2**, pre-trained on ImageNet, input 224×224
- **Two-stage strategy:** Stage 1 trains only the custom classification head with the MobileNetV2 base frozen; Stage 2 progressively unfreezes the top layers of the base for fine-tuning.
- Further iterations in the notebook layered on: stronger augmentation (flip, rotation, zoom, contrast, translation), `EarlyStopping` (monitor `val_loss`, patience 3, restore best weights), `ReduceLROnPlateau`, lower learning rates (down to 5e-5) for stability, an added Dropout(0.3) layer, and an SGD+Nesterov optimizer variant with label smoothing — experiments aimed at pushing validation accuracy toward 80%.
- **Result:** ~91% training accuracy, ~80% peak validation accuracy, ~14 MB model size (best-performing variant)

### 3.3 Comparison

| Metric | Custom CNN | MobileNetV2 Fine-tuned |
|---|---|---|
| Training Accuracy | ~77% | ~91% |
| Validation Accuracy | ~73% | ~80% |
| Training Loss | ~0.58 | ~0.50 |
| Validation Loss | ~0.65 | ~0.59 |
| Model Size | ~26 MB | ~14 MB |

Evaluation also included confusion matrices and `sklearn.classification_report` per class, generated on the held-out validation/test split.

## 4. System Architecture

Three-tier design:
1. **Frontend** — Python (Flask and Tensor Flow)
2. **Backend** — Flask REST API: receives an uploaded image, preprocesses it to match training input, runs inference, returns predicted class + confidence as JSON
3. **Model** — the trained `.keras` file, loaded by the Flask backend for inference

Sample predictions from the deployed app: Lymphocyte (78.74% confidence), Eosinophil (75.37%), Neutrophil (85.89%).

## User Interface 
Fig. 3.6: Classification Output — Lymphocyte with 78.74% confidence
<img width="784" height="373" alt="image" src="https://github.com/user-attachments/assets/3159254d-9698-4a41-abcf-4288ec1f46b6" />

Fig. 3.7: Classification Output — Eosinophil with 75.37% confidence
<img width="776" height="380" alt="image" src="https://github.com/user-attachments/assets/c7c66243-b207-4582-97e9-1860526449b0" />

Fig. 3.8: Classification Output — Neutrophil with 85.89% confidence
<img width="772" height="383" alt="image" src="https://github.com/user-attachments/assets/64ec3305-22e5-499d-a2dc-354fad2deff4" />

Blood Cell Classifier Web Application User Interface
<img width="749" height="510" alt="image" src="https://github.com/user-attachments/assets/27c5c490-d71b-4b35-bba2-ea1922d14689" />


## 5. Tools & Tech Stack

- Python 3.10
- TensorFlow / Keras (model building, training, export)
- NumPy, Pillow (preprocessing)
- scikit-learn, seaborn, matplotlib (evaluation: confusion matrix, classification report, training curves)
- Flask (backend REST API)
- HTML/CSS/JS, React.js (frontend)
- Google Colab (GPU training — Tesla T4)
- Git/GitHub (version control)

## 6. Repository Contents

- `cell.ipynb` — training/experimentation notebook: data loading (Kaggle/Drive), model loading, evaluation, fine-tuning experiments (augmentation, EarlyStopping, MobileNetV2 preprocessing, confusion matrices), and saved model checkpoints (`wbc_model.keras`, `optimized_blood_model.keras`, `high_accuracy_blood_model.keras`, `ultra_80pct_target_model.keras`)
- Project report — full write-up (literature review, methodology, results, conclusions)

## 7. How to Reproduce

1. Download the dataset: `kagglehub.dataset_download("paultimothymooney/blood-cells")`
2. Point `train_dir`/`test_dir` at the extracted `TRAIN`/`TEST` folders
3. Run the training cells in `cell.ipynb` (Colab with GPU recommended)
4. The trained model saves as a `.keras` file
5. Load the `.keras` file in the Flask backend for serving predictions via the web UI

## 8. Limitations & Future Work

- Trained only on the public Kaggle/BCCD dataset — not validated on real clinical slide data, which would be needed to raise generalization and clinical reliability
- Best validation accuracy (~80%) trails published research benchmarks (94–99%+), reflecting the tradeoff made here in favor of a small, deployable model with a working end-to-end web app rather than a research-only architecture
- Future improvements: larger/more diverse training data, more advanced architectures (ResNet, EfficientNet, attention-based models), cell-region segmentation to reduce background interference, and clinical validation
