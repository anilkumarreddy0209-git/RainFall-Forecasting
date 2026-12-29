import os
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, LSTM, Bidirectional, Dropout, Attention, Input, Flatten
from tensorflow_addons.optimizers import AdamW
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from tensorflow.keras.regularizers import l2
import tkinter as tk
from tkinter import messagebox, Label, Button
from tkcalendar import DateEntry
from PIL import Image, ImageTk

# Load dataset
file_path = "Doddaballapura_filtered_data_Final(1) (1).xlsx"
data = pd.read_excel(file_path)

# Convert Date column to datetime format
data["Date"] = pd.to_datetime(data["Date"])
data['Year'] = data['Date'].dt.year
data['Month'] = data['Date'].dt.month
data['Day'] = data['Date'].dt.day

# Process historical data for training
monthly_rainfall = data.groupby(['Year', 'Month'])['Rainfall'].sum().reset_index()
monthly_rainfall['Rainfall'] = monthly_rainfall['Rainfall'].rolling(window=5, min_periods=1).mean()

scaler_Y = MinMaxScaler()
monthly_rainfall[['Rainfall']] = scaler_Y.fit_transform(monthly_rainfall[['Rainfall']])

SEQ_LENGTH = 12

def create_sequences(data, seq_length):
    sequences, targets = [], []
    for i in range(len(data) - seq_length):
        sequences.append(data.iloc[i:i + seq_length, 2].values)
        targets.append(data.iloc[i + seq_length, 2])
    return np.array(sequences), np.array(targets)

X, y = create_sequences(monthly_rainfall, SEQ_LENGTH)
X = X.reshape(X.shape[0], X.shape[1], 1)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42)

# Define BiLSTM Model
def build_model():
    input_layer = Input(shape=(SEQ_LENGTH, 1))
    x = Bidirectional(LSTM(256, return_sequences=True, kernel_regularizer=l2(0.0005)))(input_layer)
    x = Dropout(0.3)(x)
    x = Bidirectional(LSTM(128, return_sequences=True, kernel_regularizer=l2(0.0005)))(x)
    x = Dropout(0.3)(x)
    x = LSTM(64, return_sequences=True, kernel_regularizer=l2(0.0005))(x)
    x = Dropout(0.3)(x)
    query = Dense(64)(x)
    value = Dense(64)(x)
    attention_output = Attention()([query, value])
    x = Flatten()(attention_output)
    x = Dense(64, activation='relu', kernel_regularizer=l2(0.0005))(x)
    x = Dense(32, activation='relu', kernel_regularizer=l2(0.0005))(x)
    output_layer = Dense(1, activation='linear')(x)
    model = Model(inputs=input_layer, outputs=output_layer)
    model.compile(optimizer=AdamW(learning_rate=0.0005, weight_decay=0.0001), loss='mae', metrics=['mae'])
    return model

# Try to load the model, if not found, train and save it
try:
    custom_objects = {"mae": tf.keras.metrics.MeanAbsoluteError()}
    model = tf.keras.models.load_model('trained_bilstm_model.h5', custom_objects=custom_objects)
    print("Model loaded successfully.")
except:
    print("Model not found. Training a new model...")
    model = build_model()
    early_stopping = EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=True)
    reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.3, patience=5, min_lr=1e-6)
    model.fit(X_train, y_train, validation_data=(X_test, y_test), epochs=10, batch_size=16, verbose=1, callbacks=[early_stopping, reduce_lr])
    model.save('trained_bilstm_model.h5')

# GUI functions
def fetch_rainfall_data():
    past_date = past_date_entry.get_date()
    future_date = future_date_entry.get_date()
    
    past_year, past_month, past_day = past_date.year, past_date.month, past_date.day
    future_year, future_month, future_day = future_date.year, future_date.month, future_date.day
    
    yearly_rainfall = data[data['Year'] == past_year]['Rainfall'].sum()
    monthly_rainfall_val = data[(data['Year'] == past_year) & (data['Month'] == past_month)]['Rainfall'].sum()
    daily_rainfall = data[(data['Year'] == past_year) & (data['Month'] == past_month) & (data['Day'] == past_day)]['Rainfall'].sum()
    
    last_sequence = monthly_rainfall.iloc[-SEQ_LENGTH:, 2].values.reshape(1, SEQ_LENGTH, 1)
    predicted_rainfall = []
    
    for _ in range(12):
        predicted_rainfall_scaled = model.predict(last_sequence)[0][0]
        predicted_rainfall.append(predicted_rainfall_scaled)
        last_sequence = np.roll(last_sequence, -1)
        last_sequence[0, -1, 0] = predicted_rainfall_scaled  
    
    predicted_rainfall_actual = scaler_Y.inverse_transform(np.array(predicted_rainfall).reshape(-1, 1))
    total_predicted_yearly = np.sum(predicted_rainfall_actual)
    total_predicted_monthly = predicted_rainfall_actual[future_month - 1][0] if future_month <= 12 else 0
    total_predicted_daily = total_predicted_monthly / 30
    if total_predicted_daily < 5:
        total_predicted_daily = 0
    
    result_message = (f"Past Rainfall:\nYearly: {yearly_rainfall:.2f} mm\nMonthly: {monthly_rainfall_val:.2f} mm\nDaily: {daily_rainfall:.2f} mm\n\n"
                      f"Future Rainfall Prediction:\nYearly: {total_predicted_yearly:.2f} mm\nMonthly: {total_predicted_monthly:.2f} mm\nDaily: {total_predicted_daily:.2f} mm")
    
    messagebox.showinfo("Rainfall Data", result_message)

# GUI using Tkinter
root = tk.Tk()
root.title("Rainfall Forecasting")
root.geometry("800x600")
root.configure(bg='#87CEEB')

title_label = Label(root, text="Rainfall Forecasting", font=("Arial", 24, "bold"), bg='#4682B4', fg="white", padx=20, pady=10)
title_label.pack(pady=20)

bg_image = Image.open("C:\\Users\\91756\\Pictures\\NewImage.jpg")
bg_image = bg_image.resize((root.winfo_screenwidth(), root.winfo_screenheight()))  # Resize to full screen
bg_photo = ImageTk.PhotoImage(bg_image)

bg_label = Label(root, image=bg_photo)
bg_label.place(x=0, y=0, relwidth=1, relheight=1)  # Cover entire window


title_label = Label(root, text="Rainfall Forecasting", font=("Arial", 24, "bold"), bg='#32CD32', fg="white", padx=20, pady=10)
title_label.pack(pady=(10, 30))  # Moves title higher by reducing top padding


frame = tk.Frame(root, bg='#CD853F', padx=120, pady=70)  # Increased padding for a bigger frame
frame.place(relx=0.5, rely=0.5, anchor='center')


Label(frame, text="Past Date:", font=("Arial", 14), bg='#F0E68C').grid(row=0, column=0, padx=10, pady=10)
past_date_entry = DateEntry(frame, date_pattern='y-mm-dd', font=("Arial", 12))
past_date_entry.grid(row=0, column=1, padx=10, pady=10)

Label(frame, text="Future Date:", font=("Arial", 14), bg='#F0E68C').grid(row=1, column=0, padx=10, pady=10)
future_date_entry = DateEntry(frame, date_pattern='y-mm-dd', font=("Arial", 12))
future_date_entry.grid(row=1, column=1, padx=10, pady=10)

Button(frame, text="Predict Rainfall", font=("Arial", 14), bg='#32CD32', fg='white', command=fetch_rainfall_data).grid(row=2, column=0, columnspan=2, pady=20, padx=20, sticky="ew")

root.mainloop()
