# Weed Detection Using Deep Learning (MobileNetV2)

This project implements a **deep learning–based computer vision system** for the **classification of plant seedlings and weeds** from images.  
It uses **Transfer Learning with MobileNetV2** and is designed for **academic and educational purposes** in the context of **Computer Vision and Artificial Intelligence**.

---

## Project Goals

- Classify plant seedlings into multiple categories
- Apply convolutional neural networks (CNNs) to real-world image data
- Use transfer learning to improve performance and reduce training time
- Demonstrate a full deep learning pipeline:
  - Data loading
  - Preprocessing
  - Training
  - Fine-tuning
  - Evaluation

---

## Repository Structure
├── main.py # Complete training, fine-tuning, and evaluation script
├── .gitignore # Excludes datasets, environments, models, and outputs
└── README.md # Project documentation


> **Note**  
> Large files such as datasets, trained models, environments, logs, and generated outputs are intentionally excluded from version control via `.gitignore`.

---

## Classification Classes

The model is designed to classify **12 plant species**:

1. Black-grass  
2. Charlock  
3. Cleavers  
4. Common Chickweed  
5. Common wheat  
6. Fat Hen  
7. Loose Silky-bent  
8. Maize  
9. Scentless Mayweed  
10. Shepherd’s Purse  
11. Small-flowered Cranesbill  
12. Sugar beet  

---

## Technologies & Libraries

- **Python 3**
- **TensorFlow / Keras**
- **MobileNetV2 (pretrained on ImageNet)**
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Pillow (PIL)

---

## Machine Learning Pipeline

1. Load image data from directory structure
2. Split dataset into:
   - Training set (70%)
   - Validation set (15%)
   - Test set (15%)
3. Preprocess images using MobileNetV2 preprocessing
4. Apply data augmentation:
   - Random flips
   - Rotations
   - Zoom
   - Contrast adjustment
5. Build CNN using transfer learning
6. Train model in two phases:
   - Feature extraction
   - Fine-tuning
7. Evaluate performance on test data

---

## Model Architecture

- MobileNetV2 backbone (without classification head)
- Global Average Pooling
- Batch Normalization
- Dense layer (256 units, ReLU, L2 regularization)
- Dropout (0.5)
- Dense layer (128 units, ReLU, L2 regularization)
- Dropout (0.3)
- Output Dense layer (12 units, Softmax)

---

## Training Strategy

### Phase 1 – Feature Extraction
- Base model frozen
- Optimizer: Adam
- Learning rate: `1e-4`
- Early stopping and learning rate reduction

### Phase 2 – Fine-Tuning
- Last layers of MobileNetV2 unfrozen
- Learning rate: `1e-5`
- Continued training with callbacks

---

## Evaluation

- Model evaluated on unseen test data
- Metrics used:
  - Accuracy
  - Precision
  - Recall
  - F1-score
- Confusion matrix computed programmatically

---

## How to Run

1. Ensure Python 3 and required libraries are installed
2. Place the dataset locally (ignored by Git)
3. Run the main script: