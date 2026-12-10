import numpy as np
import pandas as pd

def compute_math_metrics(df: pd.DataFrame) -> dict:
    close = df["Close"]
    high = df["High"]
    low = df["Low"]

    # EMAs
    ema_20 = close.ewm(span=20, adjust=False).mean().iloc[-1]
    ema_50 = close.ewm(span=50, adjust=False).mean().iloc[-1]

    # RSI (14)
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = -delta.clip(upper=0).rolling(14).mean()
    rs = gain / (loss.replace(0, np.nan))
    rsi = (100 - (100 / (1 + rs))).iloc[-1]

    # ATR (14) for SL/TP volatility scaling
    tr = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low - close.shift()).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(14).mean().iloc[-1]

    current_price = float(close.iloc[-1])
    return {
        "current_price": round(current_price, 2),
        "ema_20": round(float(ema_20), 2),
        "ema_50": round(float(ema_50), 2),
        "trend_bias": "BULLISH" if ema_20 > ema_50 else "BEARISH",
        "rsi_14": round(float(rsi), 2) if not np.isnan(rsi) else 50.0,
        "atr_14": round(float(atr), 2) if not np.isnan(atr) else 0.0,
    }