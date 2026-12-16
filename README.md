# Weather Image Classification (Deep Learning)

**Deep Learning-Based Weather Phenomena Classification from Images Using Class Weighting and Data Augmentation to Handle Class Imbalance**

---

## 1. Project Description

### 1.1 Background

Weather conditions strongly influence daily activities such as agriculture, transportation, aviation, and disaster preparedness. Weather information is traditionally collected through meteorological stations and satellites, yet their coverage is limited, especially in remote or rural areas. At the same time, people capture and share large numbers of outdoor photos every day, many of which show real-time weather conditions such as rain, fog, snow, or lightning. These images could serve as a supplementary source of weather information, but they are unlabeled and unstructured, which makes them difficult to use directly.

Deep learning, particularly Convolutional Neural Networks (CNNs), has proven effective for image classification because it learns visual features automatically from raw pixels. Transfer learning with pretrained architectures such as MobileNet or ResNet further reduces training time and data requirements, which makes it practical for projects with limited computing resources.

Weather image classification, however, faces a notable challenge: **class imbalance**. Some weather phenomena are far more common or easier to photograph than others, so the number of images per class is uneven. A model trained on such data tends to favor the majority classes and perform poorly on the minority ones, even when overall accuracy looks high. For this reason, this project does not rely on accuracy alone. It combines **class weighting** and **data augmentation** to reduce the bias toward majority classes, and evaluates the model using precision, recall, F1-score, and a confusion matrix.

This project uses the [Weather Image Recognition](https://www.kaggle.com/datasets/jehanbhathena/weather-dataset) dataset from Kaggle, which contains 6,862 images across 11 weather categories: dew, fog/smog, frost, glaze, hail, lightning, rain, rainbow, rime, sandstorm, and snow. To make the model usable in practice, the trained classifier is deployed behind a custom web dashboard (PHP, HTML, CSS, JavaScript) that connects to a Python inference API, so users can upload an image and see the predicted weather phenomenon.

### 1.2 Problem Statement

1. Weather observation coverage from stations is limited, while public weather photos remain unlabeled and unused.
2. Manual labeling of weather images is slow, inconsistent, and does not scale.
3. The weather dataset has an uneven class distribution, which can bias a model toward majority classes and hide poor performance on minority classes.

### 1.3 Objectives

The objectives of this project are to:

1. Build an image classification model based on deep learning (a baseline CNN and a transfer learning model) that recognizes 11 weather phenomena from images.
2. Apply **class weighting** and **data augmentation** to handle class imbalance, and measure their effect on model performance.
3. Evaluate the models with accuracy, precision, recall, F1-score, and a confusion matrix, with particular attention to minority-class performance.
4. Compare the baseline CNN with the transfer learning model to determine which gives the best balance of accuracy and efficiency.
5. Develop a custom web dashboard (PHP, HTML, CSS, JavaScript) connected to a Python inference API, so that users can upload an image and obtain a weather prediction with its confidence score.

### 1.4 Benefits

- Provides a way to turn unlabeled public weather photos into structured information.
- Demonstrates a practical approach to handling class imbalance in image classification.
- Offers a working end-to-end example, from model training to a user-facing web application.