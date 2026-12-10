import pandas as pd
import yfinance as yf


def _clean_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()

    cleaned = df.copy()
    if isinstance(cleaned.columns, pd.MultiIndex):
        cleaned.columns = cleaned.columns.get_level_values(0)

    cleaned = cleaned.loc[:, ~cleaned.columns.duplicated()]
    required = ["Open", "High", "Low", "Close"]
    if not all(col in cleaned.columns for col in required):
        return pd.DataFrame()

    cols = required + (["Volume"] if "Volume" in cleaned.columns else [])
    cleaned = cleaned[cols].dropna(subset=required)
    cleaned = cleaned[~cleaned.index.duplicated(keep="last")].sort_index()
    return cleaned


def _resample_ohlcv(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()

    agg_map = {
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
    }
    if "Volume" in df.columns:
        agg_map["Volume"] = "sum"

    resampled = df.resample(rule).agg(agg_map).dropna(subset=["Open", "High", "Low", "Close"])
    return resampled


def fetch_multi_timeframe_data(ticker: str) -> dict[str, pd.DataFrame]:
    t = yf.Ticker(ticker)

    df_1d = _clean_ohlcv(t.history(period="6mo", interval="1d"))
    df_1h_long = _clean_ohlcv(t.history(period="60d", interval="1h"))
    df_4h = _resample_ohlcv(df_1h_long, "4h")
    df_1h = df_1h_long.tail(180)
    df_15m = _clean_ohlcv(t.history(period="7d", interval="15m"))
    df_5m = _clean_ohlcv(t.history(period="5d", interval="5m"))
    df_1m = _clean_ohlcv(t.history(period="1d", interval="1m"))

    return {
        "1d": df_1d,
        "4h": df_4h,
        "1h": df_1h,
        "15m": df_15m,
        "5m": df_5m,
        "1m": df_1m,
    }


def fetch_scalp_data(ticker: str) -> tuple[pd.DataFrame, pd.DataFrame, float | None]:
    t = yf.Ticker(ticker)
    df_1m = _clean_ohlcv(t.history(period="1d", interval="1m"))
    df_5m = _resample_ohlcv(df_1m, "5min") if not df_1m.empty else pd.DataFrame()

    prev_close = None
    try:
        prev_close = getattr(t.fast_info, "previous_close", None)
    except Exception:
        prev_close = None

    return df_1m, df_5m, prev_close