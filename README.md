# Handwritten Character Recognition with SVD and PyTorch

An implementation of a handwritten character recognition system using a pipeline that combines image preprocessing, segmentation, SVD for dimensionality reduction, and a Fully Connected Neural Network (FCNN) classifier built with PyTorch. The project is served via a Flask web application, providing an interface for image uploads, real-time predictions, and PDF report generation.

[![Python](https://img.shields.io/badge/Python-3.10+-blue?style=for-the-badge&logo=python)](https://python.org)
[![Flask](https://img.shields.io/badge/Flask-2.0-black?style=for-the-badge&logo=flask)](https://flask.palletsprojects.com/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.13-EE4C2C?style=for-the-badge&logo=pytorch)](https://pytorch.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.6-blue?style=for-the-badge&logo=opencv)](https://opencv.org/)

## Core Functionality

This system is designed to recognize handwritten characters from an input image and convert them into machine-readable text. The backend is built with **Flask**, serving a frontend built with standard HTML, CSS, and JavaScript.

The inference model relies on three key assets:
- **SVD Components**: A `joblib` file (`models/svd_components.joblib`) containing the pre-computed `mean` and `U_sub` matrices for dimensionality reduction.
- **Model Checkpoint**: A trained PyTorch model state dictionary (`models/emnist_svd_model_epoch_300.pth`).
- **Label Mapping**: A text file (`datasets/emnist-balanced-mapping.txt`) mapping EMNIST class indices to ASCII characters.

## Features

- **Image Upload**: Supports drag-and-drop and file picker for JPG, PNG, and BMP images.
- **Automated OCR Pipeline**: Automatically preprocesses, segments, and classifies characters from the input image.
- **Character Segmentation**: Isolates individual characters using contour detection before classification.
- **Confidence Scores**: Displays per-character prediction confidence levels.
- **Text Assembly**: Aggregates character predictions into a coherent text string.
- **PDF Reporting**: Generates and allows downloading of a PDF report summarizing the prediction results.
- **Responsive UI**: The web interface is optimized for both desktop and mobile devices.

## Processing Pipeline

The end-to-end character recognition process follows these steps:

1.  **Image Ingestion**: The image is uploaded and processed by the Flask backend.
2.  **Preprocessing**: The image is converted to grayscale and binarized using Otsu's method.
3.  **Segmentation**: Character boundaries are identified using Sobel edge detection, morphological operations, and contour analysis.
4.  **Normalization**: Each segmented character is cropped, padded into a square, and resized to 28x28 pixels.
5.  **Dimensionality Reduction**: The 784-dimensional feature vector of each character is projected onto a 70-dimensional subspace using the pre-computed SVD transformation.
6.  **Classification**: The reduced feature vector is fed into a Fully Connected Neural Network (FCNN) to predict the corresponding EMNIST character label.
7.  **Output Generation**: The final predictions are sent to the frontend and can be exported as a PDF document.

## Tech Stack

- **Backend**: Python, Flask
- **ML/CV**: PyTorch, OpenCV, NumPy, Joblib
- **PDF Generation**: FPDF
- **Frontend**: HTML, CSS, JavaScript

## System Requirements

- Python 3.10+
- All Python dependencies as listed in `requirements.txt`.
- The following pre-trained assets must be present in the designated paths:
  - `datasets/emnist-balanced-mapping.txt`
  - `models/svd_components.joblib`
  - `models/emnist_svd_model_epoch_300.pth`

## Getting Started

### Installation

1.  Clone the repository:
    ```bash
    git clone <repository-url>
    cd "Project Aljabar Linear"
    ```

2.  Create and activate the environment.

    **Using Conda (Recommended):**
    This will create an environment named `ocr` with all dependencies defined in the `environment.yml` file.
    ```bash
    conda env create -f environment.yml
    conda activate ocr
    ```

    **Using pip:**
    Create a new virtual environment and install dependencies from `requirements.txt`.
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
    pip install -r requirements.txt
    ```

### Running the Application

1.  Start the Flask development server:
    ```bash
    python app.py
    ```

2.  Open your web browser and navigate to:
    ```
    http://127.0.0.1:5000
    ```

## API Endpoints

The application exposes the following RESTful endpoints.

### `POST /predict`

Accepts a multipart/form-data request with an image file.

-   **Key**: `image`
-   **Content-Type**: `image/*`

**Success Response (200 OK):**
```json
{
  "image": "<base64_encoded_png>",
  "results": [
    {
      "char": "A",
      "confidence": 98.12,
      "bbox": { "x": 10, "y": 20, "w": 30, "h": 40 }
    }
  ],
  "word": "A"
}
```

### `POST /download-pdf`

Accepts a JSON payload containing prediction results to generate a PDF report.

**Request Body:**
```json
{
  "results": [
    {
      "char": "A",
      "confidence": 98.12
    }
  ]
}
```
**Success Response (200 OK):**
- Returns a PDF file as an attachment.

## Project Structure

```
.
├── app.py
├── requirements.txt
├── datasets/
│   ├── emnist-balanced-mapping.txt
│   └── ... (EMNIST data files)
├── models/
│   ├── emnist_svd_model_epoch_300.pth
│   └── svd_components.joblib
├── templates/
│   └── index.html
├── static/
│   ├── css/style.css
│   ├── img/
│   └── js/app.js
└── README.md
```

## Important Notes

- The backend is hardcoded to use the model checkpoint at `models/emnist_svd_model_epoch_300.pth`.
- The application will fail to run if the SVD components or model checkpoint files are missing.
- The model is optimized for the EMNIST Balanced dataset. Performance may vary on inputs that differ significantly from this distribution.

## License

This project is unlicensed. You are free to use, modify, and distribute it.
