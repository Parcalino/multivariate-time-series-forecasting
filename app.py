from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

ROOT = Path(__file__).resolve().parent
WINDOW = 10

@st.cache_resource
def verileri_yukle():
    model = tf.keras.models.load_model(ROOT / "multivariate_stock_lstm.keras", compile=False)
    scaler = joblib.load(ROOT / "stock_scaler.joblib")
    names = list(getattr(scaler, "feature_names_in_", ["AAPL", "GOOG", "MSFT", "NFLX"]))
    raw = pd.read_csv(ROOT / "stocks.csv", parse_dates=["Date"])
    prices = raw.pivot(index="Date", columns="Ticker", values="Close").sort_index()[names].dropna()
    return model, scaler, names, prices

st.set_page_config(page_title="Hisse Serisi Tahmini", page_icon="📈")
st.title("Cok Degiskenli Zaman Serisi Tahmini")
st.write("Dort hissenin son kapanis degerlerini, egitilmis LSTM ile sonraki islem gunleri icin tahmin eder.")
model, scaler, names, prices = verileri_yukle()
horizon = st.slider("Kac islem gunu ileri", 1, 10, 5)
if st.button("Tahmin olustur", type="primary"):
    window = scaler.transform(prices.iloc[-WINDOW:]).astype(np.float32)
    future_scaled = []
    for _ in range(horizon):
        row = model.predict(window[None, ...], verbose=0)[0]
        future_scaled.append(row)
        window = np.vstack([window[1:], row])
    future = scaler.inverse_transform(np.asarray(future_scaled))
    dates = pd.bdate_range(prices.index[-1] + pd.offsets.BDay(1), periods=horizon)
    result = pd.DataFrame(future, columns=names, index=dates)
    st.dataframe(result.round(2), use_container_width=True)
    fig, ax = plt.subplots(figsize=(10, 4))
    for name in names:
        ax.plot(prices.index[-30:], prices[name].iloc[-30:], label=f"{name} gecmis")
        ax.plot(dates, result[name], "--o", label=f"{name} tahmin")
    ax.set_ylabel("Kapanis fiyati (USD)"); ax.grid(alpha=.25); ax.legend(ncol=2); fig.autofmt_xdate(); fig.tight_layout()
    st.pyplot(fig)
    st.caption("Bu egitim projesindeki kucuk veriyle yapilan tahmindir; yatirim tavsiyesi degildir.")
