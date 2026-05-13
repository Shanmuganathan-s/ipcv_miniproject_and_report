# Facial Expression and Emotion Recognition using Gabor Filter Bank + SVM

This project implements a classical computer vision pipeline for facial expression recognition:

1. Face image preprocessing
2. Gabor filter bank feature extraction
3. Support Vector Machine (SVM) emotion classification

It is designed so you can:

- train on a folder-based dataset
- evaluate accuracy and confusion matrix
- save the trained model
- predict emotion for a new image
- optionally run webcam-based live prediction

## Project Structure

```text
ipcv/
|-- data/
|   |-- raw/
|   |   |-- train/
|   |   `-- test/
|   `-- processed/
|-- models/
|-- outputs/
|-- src/
|   `-- fer_gabor_svm/
|       |-- __init__.py
|       |-- config.py
|       |-- dataset.py
|       |-- features.py
|       |-- inference.py
|       |-- train.py
|       `-- utils.py
|-- requirements.txt
`-- run.py
```

## Dataset Format

Place your dataset in folder-per-class format:

```text
data/raw/train/
|-- angry/
|-- disgust/
|-- fear/
|-- happy/
|-- neutral/
|-- sad/
`-- surprise/

data/raw/test/
|-- angry/
|-- disgust/
|-- fear/
|-- happy/
|-- neutral/
|-- sad/
`-- surprise/
```

Each class folder should contain face images.

If you only have one dataset split, you can use the same structure and later create a train/test split in code.

## Installation

```bash
pip install -r requirements.txt
```

## Train the Model

```bash
python run.py train
```

If your dataset is not already split into `train/` and `test/`, prepare it first:

```bash
python run.py prepare --source data/raw/source --test-size 0.2 --seed 42
```

## Evaluate the Model

Evaluation is performed automatically after training on the test set if `data/raw/test` exists.

Outputs are saved to:

- `models/gabor_svm_model.joblib`
- `outputs/metrics.json`
- `outputs/confusion_matrix.png`
- `outputs/tuning_results.json`
- `outputs/dataset_summary.json`
- `outputs/dataset_distribution.png`

## Predict a Single Image

```bash
python run.py predict --image path/to/image.jpg
```

## Run Webcam Demo

```bash
python run.py webcam
```

Press `q` to quit the webcam window.

## Suggested Datasets

You can use any facial expression dataset that can be arranged into class folders, such as:

- FER-2013
- CK+
- JAFFE

## Project Workflow

1. Collect and arrange facial expression images by class.
2. Split the dataset into train and test folders if needed.
3. Resize and grayscale each face image.
4. Extract Gabor filter responses at multiple scales and orientations.
5. Convert filter responses into a fixed-length feature vector.
6. Train an SVM classifier.
7. Evaluate performance using accuracy, classification report, and confusion matrix.

## Report Ideas

For your project report/presentation, include:

- objective of emotion recognition
- why Gabor filters are useful for texture and facial muscle patterns
- why SVM works well for classical image classification
- dataset details and class distribution
- preprocessing steps
- feature extraction design
- classification results
- limitations and future improvements

## Notes

- The dataset itself is not included.
- Best results require cropped face images. The webcam mode uses OpenCV Haar cascade for live face detection.
- The training pipeline now performs SVM hyperparameter tuning with cross-validation automatically.
