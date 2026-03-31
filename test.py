import tkinter as tk
from tkinter import ttk
import numpy as np

# 導入模型和標準化器
from keras.models import load_model
from sklearn.preprocessing import StandardScaler

# 加載模型
model = load_model("final.py")

# 初始化標準化器
scaler = StandardScaler()

def predict():
    # 從輸入框獲取溫度和氧氣值
    temperature = float(temperature_entry.get())
    oxygen = float(oxygen_entry.get())
    
    # 使用模型進行預測
    input_data = np.array([[temperature, oxygen]])
    input_data_scaled = scaler.transform(input_data)  # 使用相同的標準化器對輸入進行縮放
    prediction = model.predict(input_data_scaled)
    
    # 將對數轉換的預測值轉換為原始比例
    prediction_inv = 10 ** prediction - 1
    
    # 更新結果標籤
    northern_label.config(text="Predicted NORTHERN value: {:.2f}".format(prediction_inv[0][0]))
    southern_label.config(text="Predicted SOUTHERN value: {:.2f}".format(prediction_inv[0][1]))

# 建立主視窗
root = tk.Tk()
root.title("Northern and Southern Prediction")

# 創建溫度輸入框和標籤
temperature_label = ttk.Label(root, text="Temperature:")
temperature_label.grid(row=0, column=0, padx=10, pady=5)
temperature_entry = ttk.Entry(root)
temperature_entry.grid(row=0, column=1, padx=10, pady=5)

# 創建氧氣輸入框和標籤
oxygen_label = ttk.Label(root, text="Oxygen level:")
oxygen_label.grid(row=1, column=0, padx=10, pady=5)
oxygen_entry = ttk.Entry(root)
oxygen_entry.grid(row=1, column=1, padx=10, pady=5)

# 創建預測按鈕
predict_button = ttk.Button(root, text="Predict", command=predict)
predict_button.grid(row=2, column=0, columnspan=2, padx=10, pady=5)

# 創建預測結果標籤
northern_label = ttk.Label(root, text="")
northern_label.grid(row=3, column=0, columnspan=2, padx=10, pady=5)
southern_label = ttk.Label(root, text="")
southern_label.grid(row=4, column=0, columnspan=2, padx=10, pady=5)

# 啟動主視窗的事件迴圈
root.mainloop()
