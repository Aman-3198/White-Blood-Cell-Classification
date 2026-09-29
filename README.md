# White Blood Cell (WBC) Classification Using Machine Learning

[![Indian Patent Application](https://img.shields.io/badge/Indian%20Patent%20Application-IN202641087021%20A1-blue)](#7-patent)
[![Status](https://img.shields.io/badge/Patent%20status-Published%20(24--07--2026)-green)](#7-patent)

A CNN-based system that classifies microscopic white blood cell images into four categories — **Eosinophil, Lymphocyte, Monocyte, and Neutrophil** — to assist rapid, automated WBC differential counting.

Field Project — B.Tech (Information Technology), VNR Vignana Jyothi Institute of Engineering & Technology, 2026.

> 📄 **Patent:** This work is the subject of Indian Patent Application **No. 202641087021** (Publication No. **IN202641087021 A1**), published on **24-07-2026** in Patent Office Journal No. 30/2026. See [Section 7](#7-patent) for details.

---

## 1. Problem

Manual WBC differential counting by hematologists is slow, subjective, and requires expert skill. This project automates it with a deep learning image classifier, wrapped in a web app so a user can upload a blood smear image and get an instant prediction with a confidence score.

## 2. Dataset

- **Source:** Kaggle — [Blood Cell Images](https://www.kaggle.com/datasets/paultimothymooney/blood-cells) (derived from the BCCD dataset)
- **Size:** ~12,500 labeled JPEG microscopic images across 4 classes
- **Split (stratified sampling):** Train ~70–80% (~9,500 images), Validation ~10–15% (~1,500), Test ~10–15% (~1,500)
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

**Per-class behaviour:** the models performed strongly on Neutrophil and Lymphocyte (distinct morphologies) and with slightly lower confidence on the morphologically similar Monocytes and Eosinophils — areas flagged for future work (segmentation pre-processing, attention mechanisms).

**Comparison with published work (from the patent specification, Table 3.4):**

| Model | Architecture | Classes | Accuracy | Deployment |
|---|---|---|---|---|
| This project (CNN) | Custom Sequential CNN | 4 | ~77% | Flask + HTML |
| This project (MobileNetV2) | Transfer learning fine-tune | 4 | ~80% | Flask + HTML |
| Acevedo et al. | MobileNetV2 | 5 | ~94% | Research only |
| Kutlu et al. | CNN + SVM | 4 | 99.6% | Research only |
| AlDuailij et al. | SE-ResNet | 4 | 98.3% | Research only |

## 4. System Architecture

Three-tier design (see Fig. 3.3 in the patent drawings):
1. **Frontend** — HTML/CSS/JavaScript: drag-and-drop image upload and a result panel showing predicted class with confidence
2. **Backend** — Flask REST API: receives an uploaded image (POST, multipart form data), decodes it with Pillow, preprocesses it to match training input, runs inference, returns predicted class + confidence as JSON (predictions delivered in under a second in deployment tests)
3. **Model** — the trained `.keras` file (TensorFlow/Keras), loaded by the Flask backend for inference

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
- Patent documents (Form 2 complete specification, drawings, claims, abstract, publication front page) — see [Section 7](#7-patent)

## 7. Patent

This project has been filed as an Indian patent application, and the application has been published by the Intellectual Property Office, India.

| Field | Details |
|---|---|
| **Title** | System and Method for Automated White Blood Cell Classification Using Convolutional Neural Networks and Transfer Learning-Based Medical Image Analysis |
| **Application No.** | 202641087021 |
| **Publication No.** | IN202641087021 A1 |
| **Date of Filing** | 16-07-2026 |
| **Publication Date** | 24-07-2026 (Journal No. 30/2026) |
| **Applicant** | Vallurupalli Nageswara Rao Vignana Jyothi Institute of Engineering and Technology (VNR VJIET), Hyderabad |
| **Inventors** | Mrs. Soujanya Ambala, M. Varshini, M. Deeksha, Md Aman Mouzan, M. Geethika |
| **Patent Agent** | Mamillapalli Sudheer (IN/PA-3073), Volksphantom IP Solutions Pvt. Ltd. |
| **International Classification** | G06N 3/04, G06N 3/08, G06K 9/62, G06V 10/764, G06T 7/00 |

> **Note:** "Published" refers to publication of the patent *application* (A1). It does not mean a patent has been granted; grant follows examination by the Patent Office.

### 7.1 Invention in brief

The **Automated White Blood Cell Classification System (AWBCS)** is an end-to-end pipeline — data ingestion, preprocessing, dual-CNN modelling, evaluation/export, and a web deployment layer — for differentiating four leukocyte types from microscopic blood smear images. Its core idea is pairing a lightweight custom CNN with an ImageNet-pretrained, progressively fine-tuned MobileNetV2 model, served through a Flask API and a browser interface that returns a class with a confidence score.

### 7.2 Claims (summary)

1. An automated WBC classification system comprising a data ingestion module, image preprocessing module, dual CNN modelling module, evaluation module, and web-based deployment interface.
2. Preprocessing: resizing to a predetermined resolution, pixel intensity normalization, and augmentation (rotation, flipping, zooming).
3. Dual CNN module = a custom CNN plus a MobileNetV2-based transfer learning model.
4. Custom CNN: convolutional, max-pooling, fully connected layers and a softmax output layer.
5. MobileNetV2 uses pretrained ImageNet weights with progressive fine-tuning.
6. Classification into eosinophil, lymphocyte, monocyte, and neutrophil.
7. Evaluation module selects the best-performing model by accuracy/validation performance and stores it for deployment.
8. Flask backend that receives images, preprocesses them, runs inference, and returns outputs with confidence scores.
9. Interactive frontend for image upload, prediction visualization, and confidence-based presentation.
10. Deployable in hematology laboratories, telemedicine platforms, digital pathology systems, and remote diagnostic environments.

### 7.3 Intended applications (from the specification)

- Clinical hematology labs: accelerating routine differential counts and flagging abnormalities for expert review
- Second-opinion tool for pathologists; reducing workload and inter-observer variability
- Telemedicine and remote/resource-limited diagnostics
- Medical education (cell morphology training) and integration with digital pathology scanners
- Large-scale immune-profile research
- Planned extensions: immature forms/blasts classes, segmentation for multi-cell images, mobile deployment, attention-enhanced architectures

### 7.4 Patent figures and tables

The specification's drawings map to this project as follows: Fig. 3.1 (seven-stage methodology pipeline), Table 3.1 (dataset split), Table 3.2 and Fig. 3.2 (CNN architecture), Fig. 3.3 (three-tier system architecture), Table 3.3 (performance metrics), Fig. 3.4 / 3.5 (accuracy and loss vs. epoch), Table 3.4 (comparison with published models), Figs. 3.6–3.8 (classification outputs), Fig. 3.9 (web UI).

## 8. How to Reproduce

1. Download the dataset: `kagglehub.dataset_download("paultimothymooney/blood-cells")`
2. Point `train_dir`/`test_dir` at the extracted `TRAIN`/`TEST` folders
3. Run the training cells in `cell.ipynb` (Colab with GPU recommended)
4. The trained model saves as a `.keras` file
5. Load the `.keras` file in the Flask backend for serving predictions via the web UI

## 9. Limitations & Future Work

- Trained only on the public Kaggle/BCCD dataset — not validated on real clinical slide data, which would be needed to raise generalization and clinical reliability
- Best validation accuracy (~80%) trails published research benchmarks (94–99%+), reflecting the tradeoff made here in favor of a small, deployable model with a working end-to-end web app rather than a research-only architecture
- This is an assistive/decision-support prototype, not a validated diagnostic device
- Future improvements: larger/more diverse training data, more advanced architectures (ResNet, EfficientNet, attention-based models), cell-region segmentation to reduce background interference, mobile deployment, expansion to immature cell/blast classes, and clinical validation

## 10. Citation / Acknowledgement

If you use or refer to this work, please cite the patent application:

> Ambala, S., Varshini, M., Deeksha, M., Mouzan, M. A., Geethika, M. *System and Method for Automated White Blood Cell Classification Using Convolutional Neural Networks and Transfer Learning-Based Medical Image Analysis.* Indian Patent Application No. 202641087021 (Pub. No. IN202641087021 A1), VNR VJIET, published 24 July 2026.
