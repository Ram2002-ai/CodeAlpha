# Handwritten Character Recognition – CodeAlpha Task 3

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15-orange)](https://tensorflow.org/)
[![Gradio](https://img.shields.io/badge/Gradio-4.19-green)](https://gradio.app/)

This repository contains two complete deep learning solutions for handwritten character recognition, developed as part of the **CodeAlpha Machine Learning Internship** (Task 3).  
You can recognise **handwritten digits (0–9)** using the MNIST dataset, or **uppercase letters (A–Z)** using the EMNIST Letters dataset.

> ✅ Fully functional CNN models  
> ✅ Gradio web app for easy prediction (drag & drop images)  
> ✅ Handles real‑world images (colour, light background, different sizes)  
> ✅ Ready for extension to full word recognition (CRNN)

---

## 📌 Table of Contents

- [Project Overview](#project-overview)
- [Features](#features)
- [Installation & Setup](#installation--setup)
- [Dataset Details](#dataset-details)
- [Model Architecture](#model-architecture)
- [Training the Models](#training-the-models)
- [Running the Gradio Web App](#running-the-gradio-web-app)
- [How to Use the Predictor](#how-to-use-the-predictor)
- [Project Structure](#project-structure)
- [Extending to Word Recognition (CRNN)](#extending-to-word-recognition-crnn)
- [Submission Guidelines (CodeAlpha)](#submission-guidelines-codealpha)
- [Troubleshooting](#troubleshooting)
- [License](#license)

---

## Project Overview

| Model         | Dataset        | Classes | Accuracy (Test) |
|---------------|----------------|---------|----------------|
| MNIST CNN     | MNIST (digits)  | 10 (0‑9) | ≥ 99%          |
| EMNIST CNN    | EMNIST Letters  | 26 (A‑Z) | ≥ 92%          |

Both models are **Convolutional Neural Networks (CNNs)** trained from scratch. The Gradio interface automatically preprocesses user‑uploaded images (resize, grayscale, invert if background is light) and returns the top‑3 predictions with confidence scores.

---

## Features

- **Automatic image preprocessing** – works with colour, white background, dark background, any size.
- **Two ready‑to‑use models** – choose digits or letters.
- **Interactive web UI** – built with Gradio, runs locally or as a public link.
- **High accuracy** – state‑of‑the‑art for these classic benchmarks.
- **Well documented code** – easy to extend to your own data.

---

## Installation & Setup

### 1. Clone the repository

```bash
git clone https://github.com/yourusername/CodeAlpha_HandwrittenCharacterRecognition.git
cd CodeAlpha_HandwrittenCharacterRecognition




### 2. Create a virtual environment (recommended)
# Using venv
python -m venv venv
source venv/bin/activate      # Linux/Mac
venv\Scripts\activate         # Windows

# Or using conda
conda create -n handwritten python=3.9
conda activate handwritten




### 3. Install dependencies
pip install -r requirements.txt


### Dataset Details
    MNIST (Digits)
    Source: Built into tensorflow.keras.datasets

    Content: 60,000 training + 10,000 test images of handwritten digits (28×28 grayscale).

    Classes: 0,1,2,3,4,5,6,7,8,9

    EMNIST Letters (Uppercase)
    Source: TensorFlow Datasets (tensorflow-datasets)

    Content: 124,800 training + 20,800 test images of handwritten letters (28×28 grayscale).

    Classes: A, B, C, …, Z (26 classes). Labels are shifted from 1‑26 to 0‑25.

    No manual download is needed – the scripts will fetch the data automatica