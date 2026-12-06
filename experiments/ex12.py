# Importing the required libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import zipfile

from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, Dropout

# Loading the training dataset
with zipfile.ZipFile('/content/DL_Exp_12_source_Files.zip', 'r') as z:
    with z.open('Google_Stock_Price_Train.csv') as f:
        df = pd.read_csv(f)

# Creating Close column if it is not available
if 'Close' not in df.columns:
    df['Close'] = df['Open']

# Extracting Close stock prices
train_set = df[['Close']].values

# Feature scaling
sc = MinMaxScaler(feature_range=(0, 1))
train_set = sc.fit_transform(train_set)

# Creating training data using previous 60 days
x_train = []
y_train = []

for i in range(60, len(train_set)):
    x_train.append(train_set[i-60:i, 0])
    y_train.append(train_set[i, 0])

x_train = np.array(x_train)
y_train = np.array(y_train)

# Reshaping input data
x_train = np.reshape(x_train, (x_train.shape[0], x_train.shape[1], 1))

# Building the LSTM model
model = Sequential()

model.add(LSTM(units=50, return_sequences=True,
               input_shape=(x_train.shape[1], 1)))

model.add(LSTM(units=50, return_sequences=False))

model.add(Dropout(0.25))

model.add(Dense(units=1))

# Compiling the model
model.compile(optimizer='adam', loss='mean_squared_error')

# Training the model
model.fit(x_train, y_train, batch_size=10, epochs=30)

# Loading the testing dataset
with zipfile.ZipFile('/content/DL_Exp_12_source_Files.zip', 'r') as z:
    with z.open('Google_Stock_Price_Test.csv') as f:
        test_df = pd.read_csv(f)

# Creating Close column if it is not available
if 'Close' not in test_df.columns:
    test_df['Close'] = test_df['Open']

# Extracting actual stock prices
actual_stock_price = test_df[['Close']].values

# Combining training and testing data
total_data = pd.concat([df[['Close']], test_df[['Close']]], axis=0)

# Getting the previous 60 days for each test prediction
inputs = total_data.iloc[len(df)-60:]['Close'].values.reshape(-1, 1)

# Scaling test inputs
inputs = sc.transform(inputs)

x_test = []

for i in range(60, len(inputs)):
    x_test.append(inputs[i-60:i, 0])

x_test = np.array(x_test)

# Reshaping test data
x_test = np.reshape(x_test, (x_test.shape[0], x_test.shape[1], 1))

# Predicting stock prices
predicted_stock_price = model.predict(x_test)

# Reversing feature scaling
predicted_stock_price = sc.inverse_transform(predicted_stock_price)

# Visualizing the results
plt.figure(figsize=(10, 6))

plt.plot(actual_stock_price, color='red',
         label='Actual Google Stock Price')

plt.plot(predicted_stock_price, color='blue',
         label='Predicted Google Stock Price')

plt.title('Google Stock Price Prediction')
plt.xlabel('Time')
plt.ylabel('Stock Price')
plt.legend()
plt.show()

# Predicting the next day's stock price
last_60_days = train_set[-60:]

last_60_days = np.reshape(last_60_days, (1, 60, 1))

next_day_prediction = model.predict(last_60_days)

next_day_prediction = sc.inverse_transform(next_day_prediction)

print("Predicted Next Day Stock Price:", next_day_prediction[0][0])
