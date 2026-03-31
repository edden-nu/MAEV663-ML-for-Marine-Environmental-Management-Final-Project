import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from keras.models import Sequential
from keras.layers import Dense
from matplotlib import pyplot as plt
from sklearn.metrics import r2_score
import numpy as np

# 讀取數據
data = pd.read_csv("TempOxyNoSo-10232023.csv")


# 檢查數據中包含NaN值的列
print("NaN values before imputation:")
print(data.isna().sum())

# 處理缺失值
imputer = SimpleImputer(strategy="mean")
data[['AvgOfTemperature', 'AvgOfOxygen']] = imputer.fit_transform(data[['AvgOfTemperature', 'AvgOfOxygen']])

# 再次檢查數據中包含NaN值的列
print("NaN values after imputation:")
print(data.isna().sum())

# 如果仍有NaN值，填充為0
if data.isnull().values.any():
    data = data.fillna(0)
    print("NaN values replaced with 0.")
    print(data.isna().sum())

# 特徵縮放
scaler = StandardScaler()
data[['AvgOfTemperature', 'AvgOfOxygen']] = scaler.fit_transform(data[['AvgOfTemperature', 'AvgOfOxygen']])

# 對數轉換
data['NORTHERN'] = np.log10(data['NORTHERN'] + 1)  # 加1以避免log(0)
data['SOUTHERN'] = np.log10(data['SOUTHERN'] + 1)

# 分割數據集
X = data[['AvgOfTemperature', 'AvgOfOxygen']]
y = data[['NORTHERN', 'SOUTHERN']]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 初始化模型
model = Sequential()

# 添加層
model.add(Dense(units=128, activation='relu', input_shape=(2,)))  # 增加隱藏層和神經元數量
model.add(Dense(units=64, activation='relu'))
model.add(Dense(units=32, activation='relu'))
model.add(Dense(units=2, activation='linear'))  # 輸出層

# 編譯模型
model.compile(optimizer='adam', loss='mae', metrics=['accuracy'])
model.fit(X_train, y_train, epochs=200, batch_size=64, validation_data=(X_test, y_test))

# 評估模型
loss, accuracy = model.evaluate(X_test, y_test)
print("Test Accuracy:", accuracy)

# 預測
predictions_train = model.predict(X_train)
predictions_test = model.predict(X_test)

# 檢查NaN和無窮大值
print("Train predictions contain NaN:", np.isnan(predictions_train).any())
print("Test predictions contain NaN:", np.isnan(predictions_test).any())
print("Train predictions contain inf:", np.isinf(predictions_train).any())
print("Test predictions contain inf:", np.isinf(predictions_test).any())

# 逆轉換預測值和實際值
y_train_inv = 10 ** y_train - 1
y_test_inv = 10 ** y_test - 1
predictions_train_inv = 10 ** predictions_train - 1
predictions_test_inv = 10 ** predictions_test - 1

# 確保數據中沒有無窮大或NaN值
predictions_train_inv = np.nan_to_num(predictions_train_inv, nan=0.0, posinf=1e10, neginf=-1e10)
predictions_test_inv = np.nan_to_num(predictions_test_inv, nan=0.0, posinf=1e10, neginf=-1e10)

# 繪製圖形
fig, ax = plt.subplots(2, 2, figsize=(14, 7), gridspec_kw={'width_ratios': [3, 1]})

# 訓練集結果
ax[0, 0].plot(y_train_inv.values[:, 0], label='NORTHERN observed', lw=2)
ax[0, 0].plot(predictions_train_inv[:, 0], label='NORTHERN predicted', lw=2)
ax[0, 0].plot(y_train_inv.values[:, 1], label='SOUTHERN observed', lw=2)
ax[0, 0].plot(predictions_train_inv[:, 1], label='SOUTHERN predicted', lw=2)
ax[0, 0].set_title('Training')
ax[0, 0].set_xlabel('Time')
ax[0, 0].set_ylabel('Proportion')
ax[0, 0].legend(loc='upper right')

# 計算最大值，用於設置對角線
max_train_val = max(predictions_train_inv.max().max(), y_train_inv.max().max())

ax[0, 1].scatter(predictions_train_inv[:, 0], y_train_inv.values[:, 0], c='k', marker='.')
ax[0, 1].scatter(predictions_train_inv[:, 1], y_train_inv.values[:, 1], c='r', marker='.')
ax[0, 1].plot([0, max_train_val], [0, max_train_val], 'k-', alpha=0.75, zorder=0)
ax[0, 1].set_title('Training (R2 NORTHERN=' + str(round(r2_score(y_train_inv.values[:, 0], predictions_train_inv[:, 0]), 3)) +
                   ', R2 SOUTHERN=' + str(round(r2_score(y_train_inv.values[:, 1], predictions_train_inv[:, 1]), 3)) + ')')
ax[0, 1].set_ylabel('Observed')
ax[0, 1].set_xlabel('Predicted')

# 測試集結果
ax[1, 0].plot(y_test_inv.values[:, 0], label='NORTHERN observed', lw=2)
ax[1, 0].plot(predictions_test_inv[:, 0], label='NORTHERN predicted', lw=2)
ax[1, 0].plot(y_test_inv.values[:, 1], label='SOUTHERN observed', lw=2)
ax[1, 0].plot(predictions_test_inv[:, 1], label='SOUTHERN predicted', lw=2)
ax[1, 0].set_title('Testing')
ax[1, 0].set_xlabel('Time')
ax[1, 0].set_ylabel('Proportion')
ax[1, 0].legend(loc='upper right')

# 計算最大值，用於設置對角線
max_test_val = max(predictions_test_inv.max().max(), y_test_inv.max().max())

ax[1, 1].scatter(predictions_test_inv[:, 0], y_test_inv.values[:, 0], c='k', marker='.')
ax[1, 1].scatter(predictions_test_inv[:, 1], y_test_inv.values[:, 1], c='r', marker='.')
ax[1, 1].plot([0, max_test_val], [0, max_test_val], 'k-', alpha=0.75, zorder=0)
ax[1, 1].set_title('Testing (R2 NORTHERN=' + str(round(r2_score(y_test_inv.values[:, 0], predictions_test_inv[:, 0]), 3)) +
                  ', R2 SOUTHERN=' + str(round(r2_score(y_test_inv.values[:, 1], predictions_test_inv[:, 1]), 3)) + ')')
ax[1, 1].set_ylabel('Observed')
ax[1, 1].set_xlabel('Predicted')

plt.tight_layout()
plt.show()

