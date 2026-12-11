# Real-Time Sign Language Recognition Using Deep Learning and Computer Vision

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-D00000?style=for-the-badge&logo=keras&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0097A7?style=for-the-badge)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![NLP](https://img.shields.io/badge/NLP-n--Gram-blue?style=for-the-badge)

## Project Overview

An AI-powered real-time American Sign Language (ASL) recognition system developed to help reduce communication barriers between deaf, hard-of-hearing, and hearing communities.

The system combines computer vision, deep learning, and natural language processing to recognize hand gestures through a standard webcam, classify them into alphabet characters, and assist users in constructing meaningful words and sentences.

The final architecture integrates MediaPipe for real-time hand landmark detection, a Multi-Layer Perceptron (MLP) neural network for gesture classification, and an n-gram language model for predictive text autocompletion.

The gesture classification model achieved a reported test accuracy of **99.73%** using a custom dataset containing **16,489 labeled gesture samples**.

This project was developed collaboratively as an Artificial Intelligence senior graduation project at the University of Jeddah, completed in May 2025.

## Project Objectives

- Develop an AI-powered real-time sign language recognition system.
- Recognize American Sign Language alphabet gestures through webcam input.
- Extract and classify hand landmarks using deep learning.
- Build a custom dataset for supervised machine learning.
- Improve text construction through statistical language modeling.
- Reduce computational requirements for real-time inference.
- Develop an interactive and accessible graphical user interface.
- Evaluate model performance using classification metrics.

## Project Highlights

| Metric | Result |
|---|---|
| Dataset size | 16,489 samples |
| Classification categories | 26 ASL letters |
| Hand landmarks | 21 |
| Input features per sample | 42 |
| Reported classification test accuracy | 99.73% |
| Top-3 word prediction accuracy | 65.96% |
| Top-10 word prediction accuracy | 89.36% |
| MLP training epochs | 100 |
| Batch size | 16 |
| Application input | Real-time webcam feed |
| Application output | Recognized letters and assisted sentence construction |

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| TensorFlow | Deep learning model development and inference |
| Keras | Neural network construction and training |
| MediaPipe | Real-time hand detection and landmark extraction |
| OpenCV | Webcam capture, image processing and visualization |
| YOLOv8n | Initial object detection baseline |
| Scikit-Learn | Feature normalization, label encoding and evaluation |
| NumPy | Numerical computing and feature vector processing |
| Pandas | Dataset manipulation and preprocessing |
| NLTK | Natural language processing and tokenization |
| n-Gram Language Model | Predictive word completion |
| Tkinter | Graphical user interface development |
| Pickle | Serialization of preprocessing artifacts and language model data |
| HDF5 (.h5) | Trained neural network storage |

## System Architecture

The system combines a computer vision pipeline with a natural language processing layer.

```text
           Real-Time Webcam Input
                     |
                     v
              OpenCV Capture
                     |
                     v
        MediaPipe Hand Landmark Detection
                     |
                     v
          21 Hand Landmarks (X, Y)
                     |
                     v
          42-Dimensional Feature Vector
                     |
                     v
            MinMax Normalization
                     |
                     v
         MLP Neural Network Classifier
                     |
                     v
              ASL Letter Prediction
                     |
                     v
               Label Decoding
                     |
                     v
           Recognized Letter Sequence
                     |
                     v
            n-Gram Language Model
                     |
                     v
             Top-K Word Suggestions
                     |
                     v
          Interactive Sentence Construction
                     |
                     v
             Tkinter User Interface
```

The standalone recognition script implements the webcam-to-letter classification pipeline. The complete graduation project additionally integrates predictive text and the graphical user interface.

## Dataset Development

A custom dataset was constructed by capturing ASL hand gestures using a webcam and extracting hand landmarks through MediaPipe.

Unlike traditional image-based classification datasets, the dataset represents gestures using structured numerical coordinates rather than complete images.

### Dataset Characteristics

| Attribute | Description |
|---|---|
| Total samples | 16,489 |
| Target classes | 26 alphabet letters (A–Z) |
| Landmarks per hand | 21 |
| Coordinates per landmark | X and Y |
| Features per record | 42 numerical features |
| Target variable | Corresponding ASL letter |
| Missing values | None, according to dataset validation |
| Training split | 80% |
| Testing split | 20% |

### Data Collection

Gestures were collected under varying conditions, including:

- Different hand orientations.
- Multiple camera angles.
- Different lighting conditions.
- Left-hand and right-hand gestures.

This approach was designed to improve model generalization and reduce sensitivity to environmental variations.

### Data Preprocessing

The preprocessing pipeline included:

- Extraction of hand landmark coordinates.
- Flattening coordinates into 42-dimensional feature vectors.
- Feature normalization using MinMaxScaler.
- Conversion of categorical labels using LabelEncoder.
- Missing value validation.
- Dataset splitting for supervised learning.
- Serialization of preprocessing components for consistent runtime inference.

## AI Models

### 1. YOLOv8n — Baseline Object Detection Model

YOLOv8n (You Only Look Once Version 8 Nano) was initially selected as a baseline model for detecting and classifying ASL gestures.

The model was evaluated for its computational efficiency, object detection capabilities, and suitability for real-time applications.

#### Training Configuration

| Parameter | Value |
|---|---|
| Model | YOLOv8 Nano |
| Training epochs | 50 |
| Image resolution | 416 × 416 |

#### Data Augmentation

The baseline training dataset underwent several preprocessing and augmentation techniques:

- Horizontal flipping.
- Image resizing.
- Cropping.
- Rotation between −5° and +5°.
- Horizontal and vertical shearing.
- Brightness adjustments.
- Image blurring.

#### Evaluation

The baseline model was evaluated using:

- Precision.
- Recall.
- Mean Average Precision (mAP).
- Confusion matrices.
- Precision-confidence curves.
- Training and validation loss.

Although YOLOv8n demonstrated promising performance, the project transitioned to a landmark-based recognition approach to reduce computational requirements and improve suitability for real-time hand tracking.

### 2. MediaPipe — Hand Landmark Detection

MediaPipe is used as the primary computer vision framework for detecting and tracking hand gestures.

The framework identifies 21 predefined hand landmarks, including:

- Wrist position.
- Finger joints.
- Fingertips.
- Finger base positions.

The implementation extracts the X and Y coordinates of each landmark, producing a feature vector containing 42 numerical values.

This approach reduces the amount of input data processed by the gesture classification model compared with full-image classification.

#### Key Advantages

- Efficient real-time hand tracking.
- Structured feature extraction.
- Reduced dimensionality.
- Lower computational requirements.
- Direct integration with webcam input.
- No specialized hardware required.

### 3. Multi-Layer Perceptron (MLP) — Gesture Classification

A supervised deep learning classification model was developed using TensorFlow and Keras.

The MLP receives normalized hand landmark coordinates and predicts the corresponding American Sign Language alphabet class.

#### Model Configuration

| Parameter | Value |
|---|---|
| Architecture | Multi-Layer Perceptron |
| Learning approach | Supervised learning |
| Input features | 42 |
| Output classes | 26 |
| Optimizer | Adam (configured in the inference script) |
| Loss function | Categorical cross-entropy |
| Training epochs | 100 |
| Batch size | 16 |
| Training data | 80% |
| Testing data | 20% |
| Evaluation metric | Classification accuracy |
| Reported test accuracy | 99.73% |

During inference, the predicted output probabilities are processed using NumPy's argmax function. The predicted class index is then converted into the corresponding alphabet character using the previously fitted label encoder.

### 4. n-Gram Language Model — Predictive Text Autocompletion

A statistical n-gram language model was developed using the Natural Language Toolkit (NLTK) to improve the usability and fluency of gesture-to-text recognition.

The model uses previous tokens and their statistical relationships to generate likely word completions.

#### Key Features

- Text tokenization.
- Vocabulary construction.
- N-gram frequency analysis.
- Probability-based word prediction.
- Context-aware suggestions.
- Top-k candidate ranking.
- Language model serialization and reuse.
- Interactive acceptance or rejection of suggested words.

For example, after recognizing individual letters, the language model can recommend likely word completions, allowing users to construct sentences with fewer gestures.

## Model Performance

### ASL Gesture Classification

The final MediaPipe and MLP-based classifier achieved the following reported result:

**Test accuracy: 99.73%**

The model was evaluated using:

- Training and validation accuracy.
- Training and validation loss.
- Confusion matrices.
- Classification report heatmaps.
- Precision, recall and F1-score analysis.

The results demonstrate strong classification performance on the project's test dataset.

### n-Gram Language Model Performance

| Evaluation Metric | Accuracy |
|---|---|
| Top-1 Accuracy | 48.94% |
| Top-3 Accuracy | 65.96% |
| Top-5 Accuracy | 78.72% |
| Top-7 Accuracy | 87.23% |
| Top-10 Accuracy | 89.36% |

Top-k accuracy represents the percentage of evaluated cases where the correct word appears among the model's k highest-ranked predictions.

The results demonstrate the benefit of presenting multiple word suggestions rather than relying exclusively on the highest-ranked prediction.

These metrics describe separate model evaluation tasks and should not be interpreted as the accuracy of the complete end-to-end sign language translation system.

## Key Features

### Real-Time Computer Vision

- Live webcam video capture.
- BGR-to-RGB image conversion.
- Automatic hand landmark detection.
- Real-time hand skeleton visualization.
- Frame-by-frame gesture processing.
- Live alphabet predictions displayed on the video feed.

### Deep Learning Inference

- Loading of a pretrained TensorFlow/Keras classification model.
- Hand landmark feature extraction.
- Feature normalization using the fitted training scaler.
- Multiclass gesture classification.
- Prediction decoding using a saved label encoder.
- Real-time visualization of recognized characters.

### Natural Language Processing

- Statistical language modeling.
- Predictive text autocompletion.
- Context-based word recommendations.
- Multiple ranked word suggestions.
- Interactive sentence construction.

### Graphical User Interface

The full graduation project implements an interactive desktop application using Tkinter and OpenCV.

The interface supports:

- Webcam activation.
- Real-time gesture recognition.
- Display of detected letters.
- Top-three word suggestions.
- Interactive word selection.
- Alternative suggestion generation.
- Keyboard-based editing.
- Sentence construction.
- Input reset functionality.
- Application exit controls.

## Core System Functions

The complete application documented in the final report includes the following functions:

| Function | Description |
|---|---|
| detect_and_draw() | Detects hand landmarks and predicts ASL letters |
| on_key() | Handles keyboard input for sentence construction |
| update_gui() | Updates the webcam feed and interface |
| accept_suggestion_choice() | Adds a selected word suggestion |
| dismiss_suggestions() | Generates alternative word suggestions |
| reset() | Resets current text and suggestion history |
| suggest() | Returns a probable word prediction |
| suggest_fast() | Performs faster vocabulary-filtered prediction |
| suggest_top_k() | Returns ranked word suggestions |
| train() | Trains the n-gram language model |
| save_model() | Serializes language model data |
| load_model() | Loads previously trained language model data |

## Suggested Repository Structure

```text
real-time-sign-language-recognition/
├── MediaPipeTry.py
├── models/
│   ├── asl_mlp_model_new.h5
│   ├── label_encoder.pkl
│   └── scaler.pkl
├── data/
├── training/
├── nlp/
├── gui/
├── results/
│   ├── confusion_matrix.png
│   ├── model_accuracy.png
│   └── autocomplete_accuracy.png
├── docs/
│   └── SeniorProject_Report.pdf
├── requirements.txt
├── .gitignore
└── README.md
```

The additional directories represent a recommended organization for the complete project, if the corresponding source files and model artifacts are available.

## Installation and Setup

### Prerequisites

- A Python environment compatible with TensorFlow and MediaPipe Hands.
- A functioning webcam.
- The trained MLP model.
- The fitted label encoder.
- The fitted MinMaxScaler.

### 1. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

### 2. Install Dependencies

```bash
pip install opencv-python mediapipe tensorflow numpy pandas scikit-learn nltk
```

Use compatible package versions from the original development environment where possible. Tkinter is also required for the complete graphical application.

### 3. Prepare the Trained Model Artifacts

Place the following files inside the `models/` directory:

```text
models/
├── asl_mlp_model_new.h5
├── label_encoder.pkl
└── scaler.pkl
```

These files contain the trained classification model and its associated preprocessing components.

### 4. Configure Model Paths

Update the model, scaler, and label encoder paths inside `MediaPipeTry.py` to reference their locations on your machine.

Repository-relative paths are recommended for portability.

The original fitted scaler must be available to ensure that inference uses the same preprocessing transformation as model training.

### 5. Run Real-Time Recognition

```bash
python MediaPipeTry.py
```

The application will activate the webcam, detect hand landmarks, classify the gesture, and display the predicted alphabet character.

Press `Q` to exit the recognition window.

The full Tkinter interface and n-gram language model require their corresponding application modules in addition to the standalone recognition script.

## Applications

Potential applications of this technology include:

- Assistive communication systems.
- Accessibility software.
- Sign language learning applications.
- Human-computer interaction.
- Gesture-controlled interfaces.
- Educational technology.
- Intelligent communication tools.

## Technical Skills Demonstrated

- Artificial Intelligence
- Deep Learning
- Computer Vision
- Natural Language Processing
- Supervised Machine Learning
- Neural Network Development
- Object Detection
- Hand Landmark Detection
- Real-Time Model Inference
- Multiclass Classification
- Feature Engineering
- Data Collection and Labeling
- Data Preprocessing
- Data Augmentation
- Model Training and Evaluation
- Statistical Language Modeling
- Python Application Development
- Graphical User Interface Development
- AI System Integration

## Challenges Addressed

- Real-time gesture recognition.
- Variation in hand positions and orientations.
- Environmental and lighting variability.
- Similarity between different ASL hand shapes.
- Computational efficiency during inference.
- Consistency between training and inference preprocessing.
- Converting individual character predictions into meaningful text.
- Integration of computer vision and natural language processing components.

## Limitations

- The system primarily focuses on alphabet-level ASL recognition rather than complete sign language interpretation.
- The standalone implementation detects one hand at a time.
- Frame-by-frame classification does not explicitly model temporal dependencies required for motion-based gestures, including letters such as J and Z.
- Performance may vary with unfamiliar signers, lighting conditions and hand orientations.
- The reported test accuracy does not establish equivalent performance in unrestricted real-world environments.
- Predictive text suggestions may require manual correction.
- The original model and preprocessing artifacts are required to reproduce the recognition pipeline.

## Future Improvements

- Expand the dataset to include more diverse signers and environments.
- Integrate LSTM, GRU or Transformer-based temporal models for dynamic gesture recognition.
- Support two-handed gestures.
- Extend recognition beyond alphabet characters to complete signs and phrases.
- Incorporate facial expressions and body posture.
- Improve contextual language understanding and grammar correction.
- Add text-to-speech functionality.
- Evaluate performance using signer-independent test datasets.
- Extend support to additional sign languages, including Arabic Sign Language.
- Optimize the model for mobile and embedded devices.

## Academic Information

**Project:** Real-Time Sign Language Recognition Using Deep Learning and Computer Vision

**University:** University of Jeddah

**Department:** Computer Science and Engineering

**Specialization:** Artificial Intelligence

**Project Type:** Senior Graduation Project

**Completion Date:** May 2025

**Supervisor:** Dr. Ahmed Al-Amin

## Contributors

- Khalid Nimri
- Aseel Mahmoud
- Mohammed Alateegi
- Bandr Albugami
- Mohammed Alshuaibi

## Project Documentation

The final graduation project report provides additional information about the research background, literature review, methodology, baseline model, dataset development, evaluation results, system architecture and graphical user interface.

## Disclaimer

This project was developed for academic research, educational purposes, and accessibility technology exploration.

It is a prototype for ASL alphabet recognition and assisted text construction and is not intended to replace professional sign language interpreters.
