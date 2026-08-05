import math
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from tensorflow.keras import backend as K
import gc
plt.rcParams['font.sans-serif'] = ['Microsoft JhengHei']
plt.rcParams['axes.unicode_minus'] = False

from tensorflow import keras
from tensorflow.keras.callbacks import ModelCheckpoint
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.metrics import mean_absolute_percentage_error

gpus = tf.config.experimental.list_physical_devices('GPU')
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)

win = 7
out = 1
result_pre = []
class Traindata:
    def __init__(self, file, split_day=600, window_size=2):
        self.file = file
        self.split_day = split_day
        self.window_size = window_size

        self.df = None
        self.data_train = None
        self.data_test = None
        self.test_dates = None

    
    def data_clean(self):
        time_df = pd.DataFrame()
        data = pd.read_excel(self.file)
        data = data.dropna().reset_index(drop=True)

        feature_time = pd.to_datetime(roc_to_ad2(data['日期']))
        data['month'] = feature_time.dt.month
        data["dayofyear"] = feature_time.dt.dayofyear
        # data[['month_sin', 'month_cos']] = (
        #     data['month']
        #     .apply(lambda m: pd.Series(one_hot(m)))
        # )
        # print(data)
        # time_df.to_excel(f"C:/Users/User/Desktop/ls/scencie/paper/train_time.xlsx", index=False)
        df = data.drop(columns=['日期', '產品', '跟前一交易日比較%', '跟前一交易日比較%.1', '是否補值'])

        df['交易量(公斤)'] = (
            df['交易量(公斤)'].astype(str)
            .str.replace(',', '')
            .astype(float)
        )
        df.rename(columns={
            '上價': 'highest price',
            '中價': 'median price',
            '下價': 'lowest price',
            '平均價(元/公斤)': 'average price',
            '交易量(公斤)': 'volume'
        }, inplace=True)
        df = df.astype(np.float32)
        self.df = df
        # print(self.df)
        # 時間切割
        train_data = df.iloc[:-self.split_day].reset_index(drop=True)
        test_data = df.iloc[-self.split_day:].reset_index(drop=True)

        train_data = train_data[train_data['volume'] != 0]
        test_data = test_data[test_data['volume'] != 0]

        self.data_train = train_data
        self.data_test = test_data
        self.test_dates = data['日期'].iloc[-self.split_day:].reset_index(drop=True)

    
    def fit_normalize(self, df):
        self.mean = df.mean()
        self.max = df.max()
        self.min = df.min()
        return abs((df - self.mean) / (self.max - self.min + 1e-8))

    def transform_normalize(self, df):
        return abs((df - self.mean) / (self.max - self.min + 1e-8))

    
    def make_sliding_window(self, df, window_size=5, output_size=3):
        print(df.columns)
        print(df.head())
        X, y = [], []
        values = df.values

        for i in range(len(values) - window_size - output_size + 1):
            # 7 天輸入
            X.append(values[i:i+window_size, :])

            
            # y.append(values[i+window_size:i+window_size+output_size, 4])
            y.append(values[i+self.window_size+output_size-1, :5])
        # return np.array(X), np.array(y)
        return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)

    
    def train_model(self, epochs=50, batch_size=32):
        train_norm = self.fit_normalize(self.data_train)
        test_norm = self.transform_normalize(self.data_test)

        X_train, y_train = self.make_sliding_window(train_norm, window_size=win, output_size=out)
        X_test, y_test = self.make_sliding_window(test_norm, window_size=win, output_size=out)

        print("X_train shape:", X_train.shape)
        print("y_train shape:", y_train.shape)

        feature_num = X_train.shape[2]

        model = keras.models.Sequential([
            keras.layers.Input(shape=(win, feature_num)),
            keras.layers.LSTM(
                128,
                return_sequences=True,
                dropout=0.2
            ),
            keras.layers.LSTM(
                64,
                return_sequences=False,
                dropout=0.2
            ),
            keras.layers.Dense(32, activation='relu'),
            keras.layers.Dense(5)
        ])

        model.compile(optimizer='adam', loss='mse')

        checkpointer = ModelCheckpoint(
            filepath='weights_best.keras',
            save_best_only=True,
            verbose=1
        )

        early_stop = EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        )

        history = model.fit(
            X_train,
            y_train,
            validation_data=(X_test, y_test),
            epochs=3,
            batch_size=batch_size,
            callbacks=[
                checkpointer,
                early_stop
            ]
        )

        preds = model.predict(X_test)

        return model, history, X_test, y_test, preds

    
    def predict_new_data(self, model, new_file):
        time_df = pd.DataFrame()
        new_data = pd.read_excel(new_file)
        new_data = new_data.dropna().reset_index(drop=True)
        feature_time = pd.to_datetime(roc_to_ad2(new_data['日期']))
        new_data['month'] = feature_time.dt.month
        new_data["dayofyear"] = feature_time.dt.dayofyear
        # print(new_data)
        # time_df.to_excel(f"C:/Users/User/Desktop/ls/scencie/paper/val_time.xlsx", index=False)
        df = new_data.drop(columns=[
            '日期', '產品', '跟前一交易日比較%',
            '跟前一交易日比較%.1', '是否補值'
        ], errors='ignore')

        df['交易量(公斤)'] = (
            df['交易量(公斤)']
            .astype(str).str.replace(',', '')
            .astype(float)
        )

        df.rename(columns={
            '上價': 'highest price',
            '中價': 'median price',
            '下價': 'lowest price',
            '平均價(元/公斤)': 'average price',
            '交易量(公斤)': 'volume'
        }, inplace=True)

        
        df_norm = self.transform_normalize(df)

        X_new = []
        for i in range(len(df_norm) - self.window_size):
            X_new.append(df_norm.iloc[i:i+self.window_size, :].values)

        X_new = np.array(X_new, dtype=np.float32)

        preds = model.predict(X_new)

        return pd.DataFrame(
            preds,
            columns=[
                'highest price',
                'median price',
                'lowest price',
                'average price',
                'volume'
            ]
        )

def roc_to_ad(date_str):
    y, m, d = date_str.split("/")
    y = int(y) + 1911
    return pd.to_datetime(f"{y}/{m}/{d}")

def roc_to_ad2(date_series):
    def convert(date_str):
        y, m, d = date_str.split("/")
        y = int(y) + 1911
        return f"{y}/{m}/{d}"

    return date_series.astype(str).apply(convert)

def one_hot(month):
    theta = 2 * math.pi * (month - 1) / 12
    return math.sin(theta)*3, math.cos(theta)*3



def tra(train_file, val_file, val2_Data, title,j,k):
    td = Traindata(train_file, split_day=2000, window_size=win)
    td.data_clean()
    
    model, history, X_test, y_test, preds = td.train_model()

    df_pred_new = td.predict_new_data(model, val_file)

    real_data = pd.read_excel(val2_Data).dropna().reset_index(drop=True)

    real_data['交易量(公斤)'] = (
        real_data['交易量(公斤)']
        .astype(str).str.replace(',', '')
        .astype(float)
    )
    for col in df_pred_new.columns:
        df_pred_new[col] = (
            df_pred_new[col]
            * (td.max[col] - td.min[col])
            + td.mean[col]
        )

    volume_pred = df_pred_new['volume'].to_numpy()
    print(df_pred_new)
    # pd.DataFrame({
    # "預測交易量": volume_pred,
    # "實際交易量": [25460, 22180, 17027, 20074.5, 23122, 21470, 26087]
    # }).to_excel(
    #     f"C:/Users/banana/Desktop/ls/歸零/{title}_{j}.xlsx",
    #     index=False
    # )
    result_pre.append((volume_pred-25460)/25460)
    real_volume = real_data['交易量(公斤)'].to_numpy()

    dates = (
        real_data['日期']
        .astype(str)
        .apply(roc_to_ad)
        .to_numpy()
    )[0:]

    n = min(len(volume_pred), len(real_volume), len(dates))

    volume_pred = volume_pred[0:1]
    real_volume = real_volume[k:k+1]
    print(real_volume)
    if  k < 9:
        # print("空陣列")
        dates = dates[k:k+1]
        mape = mean_absolute_percentage_error(
            real_volume,
            volume_pred
        ) * 100

        print(f"MAPE = {mape:.2f}%")
        excel_path = f"train_data/{k}"
        os.makedirs(excel_path, exist_ok=True)
        df_pred_new.to_excel(f"train_data/{k}/{mape:.2f}.xlsx", index=False)
        print(f"start: {dates[0]}__end: {dates[-1]}")
    else:
        excel_path = f"train_data/{k}"
        os.makedirs(excel_path, exist_ok=True)
        df_pred_new.to_excel(f"train_data/{k}/{j}.xlsx", index=False)
        print(f"start: {dates[0]}__end: {dates[-1]}")

pre_month = "05"
for k in range(0, 30): 
    for j in range(0, 3):
        i = "A1 香蕉"
        train_file = f"may2/A1 香蕉/A1 香蕉front_5.xlsx"
        val_file = f"may2/A1 香蕉/A1 香蕉val_5.xlsx"
        val2_data = f"may2/A1 香蕉/A1 香蕉backend_5.xlsx"
        tra(train_file, val_file, val2_data, f"{i}", f"{j}", k)
    if k < 10:
        temp = os.listdir(f"train_data/{k}")
        files = [f for f in temp if f.endswith(".xlsx")]

        min_file = min(files, key=lambda x: float(os.path.splitext(x)[0]))

        
        pre_data = pd.read_excel(f"train_data/{k}/{min_file}")
        real_data = pd.read_excel(f"may2/A1 香蕉/A1 香蕉val_5.xlsx")

        pre_data = pre_data.rename(columns={
            'highest price': '上價',
            'median price': '中價',
            'lowest price': '下價',
            'average price': '平均價(元/公斤)',
            'volume': '交易量(公斤)'
        })
        pre_data = pre_data.tail(1)
        # print(pre_data)
        # 建立和 real_data 相同欄位的新資料
        new_rows = pd.DataFrame({
        '日期': [f'115/{pre_month}/{k+1:02d}'] * len(pre_data),
        '產品': ['A1 香蕉'] * len(pre_data),
        '是否補值': ['NO'] * len(pre_data),
        '上價': pre_data['上價'].values,
        '中價': pre_data['中價'].values,
        '下價': pre_data['下價'].values,
        '平均價(元/公斤)': pre_data['平均價(元/公斤)'].values,
        '交易量(公斤)': pre_data['交易量(公斤)'].values
        })
        # 接到原資料後面
        real_data = pd.concat(
            [real_data, new_rows],
            ignore_index=True
        )
        real_data = real_data.fillna(0)
        # print(real_data)
        real_data.to_excel(f"may2/A1 香蕉/A1 香蕉val_5.xlsx", index=False)
        # print(result_pre)
        # A 的第一列
        A = pd.read_excel("may2/A1 香蕉/A1 香蕉val_5.xlsx")
        B = pd.read_excel("may2/A1 香蕉/A1 香蕉front_5.xlsx")
        row = A.iloc[[0]]
        B = pd.concat([B, row], ignore_index=True)
        A = A.iloc[1:].reset_index(drop=True)

        A.to_excel(
            "may2/A1 香蕉/A1 香蕉val_5.xlsx",
            index=False
        )

        B.to_excel(
            "may2/A1 香蕉/A1 香蕉front_5.xlsx",
            index=False
        )
    else:
        temp = os.listdir(f"train_data/{k}")
        files = [f for f in temp if f.endswith(".xlsx")]

        min_file = min(files, key=lambda x: float(os.path.splitext(x)[0]))

        
        pre_data = pd.read_excel(f"train_data/{k}/{min_file}")
        real_data = pd.read_excel(f"may2/A1 香蕉/A1 香蕉val_5.xlsx")

        pre_data = pre_data.rename(columns={
            'highest price': '上價',
            'median price': '中價',
            'lowest price': '下價',
            'average price': '平均價(元/公斤)',
            'volume': '交易量(公斤)'
        })
        pre_data = pre_data.tail(1)
        # print(pre_data)
        # 建立和 real_data 相同欄位的新資料
        new_rows = pd.DataFrame({
        '日期': [f'115/{pre_month}/{k+1:02d}'] * len(pre_data),
        '產品': ['A1 香蕉'] * len(pre_data),
        '是否補值': ['NO'] * len(pre_data),
        '上價': pre_data['上價'].values,
        '中價': pre_data['中價'].values,
        '下價': pre_data['下價'].values,
        '平均價(元/公斤)': pre_data['平均價(元/公斤)'].values,
        '交易量(公斤)': pre_data['交易量(公斤)'].values
        })
        # 接到原資料後面
        real_data = pd.concat(
            [real_data, new_rows],
            ignore_index=True
        )
        real_data = real_data.fillna(0)
        # print(real_data)
        real_data.to_excel(f"may2/A1 香蕉/A1 香蕉val_5.xlsx", index=False)
        # print(result_pre)
        # A 的第一列
        A = pd.read_excel("may2/A1 香蕉/A1 香蕉val_5.xlsx")
        B = pd.read_excel("may2/A1 香蕉/A1 香蕉front_5.xlsx")
        row = A.iloc[[0]]
        B = pd.concat([B, row], ignore_index=True)
        A = A.iloc[1:].reset_index(drop=True)

        A.to_excel(
            "may2/A1 香蕉/A1 香蕉val_5.xlsx",
            index=False
        )

        B.to_excel(
            "may2/A1 香蕉/A1 香蕉front_5.xlsx",
            index=False
        )
