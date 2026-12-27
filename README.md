<div align="center">

# 🎙️ SHL Grammar Scoring Engine

### AI-Powered Speech Analysis & Grammar Scoring System

**Transforming Spoken Responses into Intelligent Grammar Predictions.**

<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=21&duration=3000&pause=1000&color=00D9FF&center=true&vCenter=true&width=750&lines=Speech+Processing+%7C+NLP+%7C+Machine+Learning;Automated+Grammar+Scoring;Audio+Feature+Engineering;Intelligent+Prediction+Pipeline" alt="Typing SVG" />

<br/>

<img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" />
<img src="https://img.shields.io/badge/Machine-Learning-orange?style=for-the-badge" />
<img src="https://img.shields.io/badge/NLP-Text%20Analysis-blue?style=for-the-badge" />
<img src="https://img.shields.io/badge/Speech-AI-purple?style=for-the-badge" />
<img src="https://img.shields.io/badge/CatBoost-Gradient%20Boosting-yellow?style=for-the-badge" />

</div>

---

## 🌟 Overview

**SHL Grammar Scoring Engine** is an AI/ML-based system designed to analyze spoken language responses and predict grammar-related scores using speech processing, natural language processing (NLP), and machine learning techniques.

The system combines information extracted from audio recordings and their corresponding transcripts to build a structured feature-engineering and prediction pipeline.

By integrating acoustic feature extraction, text-based linguistic analysis, and machine learning, the project aims to automate grammar scoring and support scalable speech assessment.

### 🎯 Key Objectives

- Automate grammar-related scoring from spoken responses.
- Extract meaningful linguistic features from speech transcripts.
- Analyze acoustic characteristics of audio recordings.
- Combine text and audio features for machine learning.
- Generate structured predictions through an automated pipeline.

---

## ✨ Key Features

<table>
<tr>
<td width="50%">

### 🎧 Speech Processing
- Audio transcription pipeline.
- Whisper-based speech recognition.
- Acoustic feature extraction.
- Audio processing and analysis.

</td>
<td width="50%">

### 📝 NLP & Text Analysis
- Transcript extraction.
- Linguistic feature engineering.
- Text-based feature generation.
- Structured text analysis.

</td>
</tr>
<tr>
<td width="50%">

### 🤖 Machine Learning
- CatBoost-based modeling.
- Feature-based prediction.
- Training and inference pipeline.
- Model evaluation utilities.

</td>
<td width="50%">

### ⚡ Performance & Optimization
- Parallel audio processing experiments.
- Execution-time benchmarking.
- Dependency and environment checks.
- Pipeline monitoring utilities.

</td>
</tr>
</table>

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    A["🎙️ Audio Responses"] --> B["🎧 Audio Processing"]
    A --> C["📝 Speech Transcription"]

    B --> D["Acoustic Feature Extraction"]
    C --> E["Text Feature Extraction"]

    D --> F["Feature Engineering"]
    E --> F

    F --> G["📊 Combined Feature Dataset"]
    G --> H["🤖 CatBoost Model"]
    H --> I["🎯 Grammar Score Prediction"]
    I --> J["📄 Submission Output"]

    style A fill:#2563eb,color:#fff
    style F fill:#0891b2,color:#fff
    style H fill:#7c3aed,color:#fff
    style I fill:#059669,color:#fff
```

---

## 🔬 Technical Workflow

### 1. Dataset Inspection
- Inspect the provided dataset.
- Understand the input structure.
- Analyze available features and target variables.
- Generate exploratory data analysis reports.

### 2. Speech Transcription
- Extract transcripts from audio recordings.
- Use Whisper-based speech recognition.
- Prepare text data for downstream analysis.

### 3. Acoustic Feature Extraction
- Process audio recordings.
- Extract acoustic information.
- Generate structured numerical features.

### 4. Text Feature Engineering
- Process extracted transcripts.
- Generate linguistic and text-based features.
- Prepare structured inputs for model training.

### 5. Model Training & Prediction
- Train the machine learning model.
- Utilize CatBoost for predictive modeling.
- Generate predictions using the extracted features.

### 6. Submission Generation
- Execute the end-to-end prediction pipeline.
- Generate structured CSV outputs.
- Validate the submission format.

---

## 🛠️ Tech Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Machine Learning | CatBoost |
| Speech Recognition | Whisper |
| NLP | Text Processing & Feature Engineering |
| Audio Processing | Acoustic Feature Extraction |
| Data Processing | Pandas, NumPy |
| Data Visualization | EDA Reports |
| Performance Optimization | Parallel Processing & Benchmarking |
| Output | CSV |

---

## 📂 Project Structure

```text
SHL-Grammar-Scoring-Engine/
│
├── Dataset_Final/                  # Dataset files
│
├── features/                       # Extracted features
│
├── eda_reports/                    # Exploratory analysis reports
│
├── catboost_info/                  # CatBoost training information
│
├── extract_acoustic_features.py    # Audio feature extraction
│
├── extract_text_features.py        # NLP feature extraction
│
├── extract_transcripts.py          # Speech transcription
│
├── phase1_inspect_dataset.py       # Initial dataset inspection
│
├── inspect_data.py                 # Data inspection utilities
│
├── run_pipeline.py                 # End-to-end pipeline execution
│
├── train_and_predict.py             # Model training and prediction
│
├── benchmark_speed.py              # Performance benchmarking
│
├── test_parallel_whisper.py        # Parallel transcription testing
│
├── test_whisper.py                 # Speech recognition testing
│
├── check_numba.py                  # Numba environment checks
│
├── check_packages.py               # Dependency verification
│
├── check_status.py                 # Pipeline status checks
│
├── submission.csv                  # Generated predictions
│
└── submission_sample_format.csv    # Expected submission format
```

---

## 🚀 Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/chandramouli9392/SHL-Grammar-Scoring-Engine.git
```

### 2. Navigate to the Project

```bash
cd SHL-Grammar-Scoring-Engine
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

**Windows:**

```bash
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### 4. Install Dependencies

Install the required packages based on your project environment.

```bash
pip install pandas numpy catboost openai-whisper
```

Additional dependencies may be required depending on the audio-processing and feature-extraction implementations.

### 5. Run the Pipeline

```bash
python run_pipeline.py
```

### 6. Generate Predictions

```bash
python train_and_predict.py
```

---

## 📊 Project Highlights

| Component | Implementation |
|---|---|
| Input Processing | Audio recordings |
| Transcription | Whisper |
| Audio Analysis | Acoustic feature extraction |
| Text Analysis | NLP feature extraction |
| Feature Engineering | Audio + Text |
| ML Algorithm | CatBoost |
| Prediction | Grammar scoring |
| Output | CSV submission |

---

## 🔮 Future Enhancements

- [ ] Advanced transformer-based linguistic feature extraction.
- [ ] Improved speech recognition accuracy.
- [ ] Deep learning-based speech assessment.
- [ ] Explainable AI for grammar predictions.
- [ ] Real-time speech scoring.
- [ ] Interactive grammar assessment dashboard.
- [ ] Model performance visualization.
- [ ] API integration for automated assessments.

---

## 👨‍💻 Developer

<div align="center">

### Chandramouli Boppana

**AI/ML Engineer | Machine Learning | NLP | Generative AI**

Interested in building intelligent systems using machine learning, natural language processing, and artificial intelligence.

<a href="https://github.com/chandramouli9392">
<img src="https://img.shields.io/badge/GitHub-Profile-181717?style=for-the-badge&logo=github" />
</a>

<a href="https://www.linkedin.com/in/chandramouli-boppana33/">
<img src="https://img.shields.io/badge/LinkedIn-Connect-0A66C2?style=for-the-badge&logo=linkedin" />
</a>

<br/><br/>

**Building AI Systems That Turn Speech into Intelligence. 🚀**

⭐ If you find this project interesting, consider giving it a star!

</div>
