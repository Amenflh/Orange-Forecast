# 📈 Orange Tunisie Revenue Forecast Dashboard

An AI-powered forecasting dashboard developed during my Final Year Internship (PFE) at **Orange Tunisie**.

The application predicts future revenues using Deep Learning (LSTM), analyzes the impact of calendar events (Ramadan, public holidays, school vacations), and integrates an intelligent chatbot to assist business users.

---

## 📌 Project Overview

This project aims to help Orange Tunisie anticipate future revenues by leveraging historical sales data and Artificial Intelligence.

The dashboard enables users to:

- Forecast future revenues.
- Compare forecasting models.
- Analyze the impact of special events.
- Interact with an AI chatbot for business insights.

---

## ✨ Features

### 📊 Revenue Forecasting

- Daily revenue prediction
- LSTM-based forecasting model
- Interactive forecast visualization
- Historical vs predicted comparison

### 📅 Event Impact Analysis

- Ramadan impact
- Public holidays
- School vacations
- Weekly and monthly seasonality

### 🤖 AI Chatbot

- Ask questions about revenues
- Explain forecasting results
- Analyze business trends
- Answer questions about Ramadan and holidays

### 📈 Interactive Dashboard

- KPI cards
- Interactive charts
- Revenue evolution
- Forecast visualization

---

## 🛠 Technologies Used

### Programming

- Python

### Machine Learning

- TensorFlow
- Keras
- Scikit-learn

### Data Analysis

- Pandas
- NumPy

### Visualization

- Plotly
- Matplotlib

### Web Application

- Streamlit

### LLM & AI

- LangChain
- OpenAI / Azure OpenAI (if applicable)

---

## 📂 Project Structure

```
Forecast-Revenue-Orange/
│
├── data/
│   └── revenue_data.xlsx
│
├── models/
│   ├── lstm_model.keras
│   └── scaler.pkl
│
├── pages/
│   ├── Forecast.py
│   ├── Chatbot.py
│   └── Analytics.py
│
├── utils/
│
├── images/
│
├── Accueil.py
├── requirements.txt
└── README.md
```

---

## 🚀 Installation

### Clone the repository

```bash
git clone https://github.com/Amenflh/Forecast-Revenue-Orange.git
```

### Create a virtual environment

```bash
python -m venv venv
```

Windows

```bash
venv\Scripts\activate
```

Linux / macOS

```bash
source venv/bin/activate
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run the application

```bash
streamlit run Accueil.py
```

---

## 📊 Machine Learning Pipeline

1. Data collection
2. Data preprocessing
3. Feature engineering
4. Event encoding
5. LSTM model training
6. Forecast generation
7. Dashboard visualization

---

## 📈 Forecasting Models

The project evaluates multiple forecasting approaches, including:

- SARIMA
- Prophet
- XGBoost
- Random Forest
- LSTM (Selected Model)

The final dashboard uses the **LSTM model**, which achieved the best forecasting performance.

---

## 📅 External Features

The forecasting model incorporates several business-related variables:

- Ramadan
- Public holidays
- School vacations
- Day of week
- Month
- Weekend indicator
- Seasonal patterns

These features significantly improve forecasting accuracy.

---

## 📷 Dashboard

The application includes:

- 🏠 Home Dashboard
- 📈 Revenue Forecast
- 📊 Revenue Analytics
- 🤖 AI Chatbot

(Add screenshots in the `images/` folder.)

---

## 🎯 Objectives

- Improve revenue forecasting accuracy.
- Support business decision-making.
- Understand the impact of exceptional events.
- Provide an intuitive dashboard for business users.

---

## 👨‍💻 Author

**Amen Allah Felah**

Final Year Engineering Student

Final Year Internship (PFE)

Orange Tunisie

2026

---

## 📄 License

This project was developed as part of a Final Year Internship (PFE) at Orange Tunisie.

It is intended for academic and demonstration purposes only.