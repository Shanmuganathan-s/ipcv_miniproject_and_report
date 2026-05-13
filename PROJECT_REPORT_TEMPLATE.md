# Project Report Template

## Title

Facial Expression and Emotion Recognition using Gabor Filter Bank and Support Vector Machine

## 1. Abstract

Briefly describe the goal of the project, the methods used, dataset, and final performance.

## 2. Introduction

- What is facial expression recognition?
- Why is it useful?
- Why is it important in computer vision and human-computer interaction?

## 3. Problem Statement

The goal of this project is to classify face images into emotional categories such as angry, disgust, fear, happy, neutral, sad, and surprise using handcrafted image features and a machine learning classifier.

## 4. Objectives

- preprocess facial images
- extract texture-based features using a Gabor filter bank
- train an SVM classifier on the extracted features
- evaluate the recognition accuracy on unseen images

## 5. Methodology

### 5.1 Dataset

Describe:

- dataset name
- number of images
- emotion classes
- train/test split

### 5.2 Preprocessing

Describe:

- grayscale conversion
- image resizing to 96x96
- face cropping if applied

### 5.3 Gabor Filter Bank

Mention:

- multiple scales
- multiple orientations
- texture representation capability
- statistics extracted from each filter response such as mean, standard deviation, and maximum value

### 5.4 SVM Classifier

Mention:

- RBF kernel
- feature scaling using standardization
- multi-class emotion classification

## 6. Implementation

Tools and libraries used:

- Python
- OpenCV
- NumPy
- scikit-learn
- Matplotlib
- joblib

## 7. Results

Include:

- test accuracy
- classification report
- confusion matrix
- example predictions

## 8. Advantages

- simple and interpretable pipeline
- no need for deep learning hardware
- good for academic demonstration of classical computer vision

## 9. Limitations

- sensitive to lighting, face alignment, and dataset quality
- usually less accurate than modern deep learning models
- requires feature engineering

## 10. Future Scope

- use better face detection and alignment
- tune Gabor parameters
- perform hyperparameter optimization for SVM
- compare with CNN-based models
- deploy as a real-time application

## 11. Conclusion

Summarize how Gabor features and SVM can be used together for facial emotion recognition and discuss the overall performance.

## 12. References

Add books, papers, dataset references, and library documentation.
