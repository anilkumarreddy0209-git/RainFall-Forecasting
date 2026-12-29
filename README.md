# Rainfall Forecasting

## Project Overview

Rainfall forecasting plays an important role in agriculture, water resource management, and disaster preparedness. This project uses a deep learning-based time-series forecasting approach to estimate future rainfall using historical rainfall data.

The project implements a **Bidirectional Long Short-Term Memory (BiLSTM) network with an Attention mechanism** using Python and TensorFlow/Keras. A graphical user interface (GUI) built with Tkinter allows users to select dates and view historical rainfall information along with future rainfall predictions.

## Objectives

- Analyze historical rainfall data.
- Preprocess rainfall records for time-series forecasting.
- Develop a deep learning model using BiLSTM and Attention.
- Forecast future monthly rainfall values.
- Display historical rainfall and predicted rainfall through a simple graphical interface.

## Technologies Used

- **Programming Language:** Python
- **Deep Learning:** TensorFlow, Keras
- **Model:** BiLSTM with Attention
- **Data Processing:** Pandas, NumPy
- **Data Normalization:** Scikit-learn (MinMaxScaler)
- **GUI:** Tkinter, tkcalendar
- **Image Handling:** Pillow
- **Dataset Format:** Excel

## Model Architecture

The forecasting model consists of:

1. Input layer for sequential rainfall data.
2. First Bidirectional LSTM layer with 256 units.
3. Dropout layer.
4. Second Bidirectional LSTM layer with 128 units.
5. Dropout layer.
6. LSTM layer with 64 units.
7. Attention mechanism.
8. Fully connected Dense layers with 64 and 32 neurons.
9. Output layer for rainfall prediction.

The model uses the AdamW optimizer and Mean Absolute Error (MAE) as its loss function.

## Data Preprocessing

The project performs the following preprocessing operations:

- Loads historical rainfall data from an Excel file.
- Converts the date column into datetime format.
- Extracts year, month, and day information.
- Aggregates rainfall values by month.
- Applies a rolling average with a five-month window.
- Normalizes rainfall values using MinMaxScaler.
- Creates sequences using the previous 12 months of rainfall data.
- Splits the data into training and testing sets.

## Application Features

- Select a past date using a calendar.
- Select a future date using a calendar.
- View historical yearly rainfall.
- View historical monthly rainfall.
- View historical daily rainfall.
- Generate future rainfall estimates.
- View yearly, monthly, and daily predicted rainfall.



## Installation and Execution

### 1. Clone the repository

```bash
git clone https://github.com/anilkumarreddy0209-git/Rainfall-Forecasting-Using-BiLSTM-Attention.git
```

### 2. Navigate to the project directory

```bash
cd Rainfall-Forecasting-Using-BiLSTM-Attention
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 4. Install the required libraries

```bash
pip install -r requirements.txt
```

### 5. Run the application

```bash
python src/FinalCode.py
```

The application will open a graphical interface where you can select dates and view rainfall information and predictions.

## Rainfall Prediction  Analytics Dashboard

<img width="1590" height="1082" alt="download" src="https://github.com/user-attachments/assets/5d29276e-0435-43e0-8636-46c077d14919" />




*This project was developed as a deep learning-based rainfall forecasting application using historical rainfall data.*
