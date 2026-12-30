# 🏦 Loan Approval Prediction Using Artificial Neural Networks

An Artificial Neural Network (ANN) based Deep Learning project that predicts loan approval using applicant information, financial details, and credit history.

This project uses TensorFlow and Keras to build and compare two Multi-Layer Perceptron (MLP) models. It also provides an interactive web application using Streamlit.

## 📌 Project Overview

The purpose of this project is to develop an intelligent system that predicts whether a loan application is likely to be approved or rejected based on applicant details.

The system uses an Artificial Neural Network to learn patterns from historical loan application data.

## 🎯 Objectives

- Understand and preprocess the loan prediction dataset.
- Handle missing values and categorical features.
- Build an ANN-based classification model.
- Train and evaluate two ANN configurations.
- Compare model performance using classification metrics.
- Develop an interactive Streamlit application for predictions.

## 📂 Dataset Information

- **Dataset:** Loan Prediction Problem Dataset
- **Source:** Kaggle
- **Total Records:** 614
- **Input Features:** 11
- **Target Variable:** Loan_Status
- **Approved:** Y
- **Rejected:** N

Dataset Link: [Loan Prediction Problem Dataset – Kaggle](https://www.kaggle.com/datasets/altruistdelhite04/loan-prediction-problem-dataset)

## 🛠️ Technologies Used

- Python
- TensorFlow
- Keras
- Scikit-learn
- Pandas
- NumPy
- Matplotlib
- Streamlit
- Google Colab
- GitHub

## ⚙️ Data Preprocessing

The following preprocessing techniques were applied:

1. Removed the Loan_ID column.
2. Handled missing numerical values using median imputation.
3. Handled missing categorical values using most frequent imputation.
4. Applied One-Hot Encoding to categorical features.
5. Applied Standard Scaling to numerical features.
6. Split the dataset into:
   - Training: 70%
   - Validation: 15%
   - Testing: 15%

## 🧠 ANN Model Architecture

Two ANN configurations were developed and compared.

### Model 1

- Input Layer: 20 features
- Hidden Layer 1: 32 neurons (ReLU)
- Dropout: 0.2
- Hidden Layer 2: 16 neurons (ReLU)
- Output Layer: 1 neuron (Sigmoid)

### Model 2

- Input Layer: 20 features
- Hidden Layer 1: 64 neurons (ReLU)
- Dropout: 0.3
- Hidden Layer 2: 32 neurons (ReLU)
- Output Layer: 1 neuron (Sigmoid)

### Training Configuration

- Optimizer: Adam
- Loss Function: Binary Crossentropy
- Batch Size: 16
- Maximum Epochs: 100
- Early Stopping: Used to help prevent overfitting.
- Classification Threshold: 0.5

## 📊 Model Evaluation and Results

Both models were evaluated using the test dataset.

| Evaluation Metric | Model 1 | Model 2 |
|---|---:|---:|
| Accuracy | 84.95% | 86.02% |
| Precision | 84.72% | 86.96% |
| Recall | 95.31% | 93.75% |
| F1-Score | 89.71% | 90.23% |

### Confusion Matrices

**Model 1**

[[18, 11],
 [3, 61]]

**Model 2**

[[20, 9],
 [4, 60]]

### Best Model

Model 2 achieved better accuracy, precision, and F1-score than Model 1.

Model 1 achieved higher recall.

Therefore, Model 2 was selected for the Streamlit application.

*Note: Results are from one train-validation-test split.*

## 🌐 Streamlit Web Application

An interactive web application was developed using Streamlit.

### Application Features

- Applicant information input form.
- Gender and marital status selection.
- Income and loan details input.
- Credit history selection.
- Loan approval prediction.
- Approval probability display.
- Interactive user interface.

## 📁 Project Structure

- `app.py` – Streamlit web application.
- `loan_approval_model.keras` – Trained ANN model.
- `preprocessor.pkl` – Saved preprocessing pipeline.
- `requirements.txt` – Required Python libraries.
- `README.md` – Project documentation.

## 🚀 How to Run the Project

### Step 1: Install Dependencies

`pip install -r requirements.txt`

### Step 2: Run Streamlit Application

`streamlit run app.py`

### Step 3: Open the Application

Open the local URL provided by Streamlit in your browser.

## 🔮 Future Improvements

- Improve prediction performance using more data.
- Experiment with additional ANN architectures.
- Add more evaluation and visualization features.
- Improve the user interface.
- Explore explainable AI techniques.

## ⚠️ Disclaimer

This project is developed for academic and educational purposes only. Its predictions should not be used as the sole basis for real financial or lending decisions.

## 👨‍💻 Author

**Muhammad Abbas**

BS Artificial Intelligence

Registration No: 14871

**Project:** ANN-03 – Loan Approval Prediction
