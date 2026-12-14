---
title: Multivariate Stock Forecasting
emoji: 📈
colorFrom: blue
colorTo: green
sdk: gradio
app_file: app.py
pinned: false
---

# Çok Değişkenli Hisse Fiyatı Tahmini

Eğitilmiş LSTM, son 10 işlem gününün dört hisse kapanışını girdi olarak alır ve 1–10 işlem günü için ardışık tahmin üretir. Veri kümesi kısa olduğundan sonuçlar yalnızca eğitim amaçlıdır.

Space dosyaları arasında `multivariate_stock_lstm.keras`, `stock_scaler.joblib` ve `stocks.csv` bulunmalıdır.

## Streamlit uygulaması

[Streamlit uygulamasını aç](https://qjhkfb4mzbma93jtermqq7.streamlit.app/)
