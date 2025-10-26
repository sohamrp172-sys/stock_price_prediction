import numpy as np 
import pandas as pd 
import yfinance as yf 
from keras.models import load_model
import streamlit as st 
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt

# Load the model (using relative path - place model in same folder as this file)
model = load_model('Stock Predictions Model.keras')

data = yf.download(stock, start, end)

st.subheader('Stock Data')
st.write(data)

# Split data into training and testing
data_train = pd.DataFrame(data.Close[0 : int(len(data) * 0.80)])
data_test = pd.DataFrame(data.Close[int(len(data) * 0.80) : ])

# Fit scaler on training data only
scaler = MinMaxScaler(feature_range=(0,1))
data_train_scaled = scaler.fit_transform(data_train)

# Prepare test data (need last 100 days from training for context)
past_100_days = data_train.tail(100)
final_df = pd.concat([past_100_days, data_test], ignore_index=True)
input_data = scaler.transform(final_df)

x_test = []
y_test = []

for i in range(100, input_data.shape[0]):
    x_test.append(input_data[i-100:i])
    y_test.append(input_data[i, 0])

# Convert to numpy arrays (FIXED: moved OUTSIDE the loop)
x_test, y_test = np.array(x_test), np.array(y_test)

# Reshape for LSTM input
x_test = x_test.reshape(x_test.shape[0], x_test.shape[1], 1)

# Make predictions
predictions = model.predict(x_test)
predictions = scaler.inverse_transform(predictions)
y_test = scaler.inverse_transform(y_test.reshape(-1, 1))

# Display results
st.subheader('Predictions vs Actual')
fig, ax = plt.subplots(figsize=(12, 6))
ax.plot(y_test, 'b', label='Actual Price')
ax.plot(predictions, 'r', label='Predicted Price')
ax.set_xlabel('Time')
ax.set_ylabel('Price')
ax.legend()
st.pyplot(fig)
