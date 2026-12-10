import pandas as pd

def analyze_ict_concepts(df: pd.DataFrame, lookback: int = 20) -> dict:
    recent = df.tail(lookback).reset_index(drop=True)
    current_price = float(recent["Close"].iloc[-1])

    # 1. Fair Value Gaps (FVG)
    bullish_fvgs, bearish_fvgs = [], []
    for i in range(2, len(recent)):
        c1_high, c1_low = float(recent["High"].iloc[i - 2]), float(recent["Low"].iloc[i - 2])
        c3_high, c3_low = float(recent["High"].iloc[i]), float(recent["Low"].iloc[i])

        if c3_low > c1_high:
            bullish_fvgs.append((round(c1_high, 2), round(c3_low, 2)))
        elif c3_high < c1_low:
            bearish_fvgs.append((round(c3_high, 2), round(c1_low, 2)))

    # 2. Swing High / Low & Equilibrium (Premium vs Discount)
    swing_high = float(recent["High"].max())
    swing_low = float(recent["Low"].min())
    equilibrium = (swing_high + swing_low) / 2
    zone = "DISCOUNT" if current_price < equilibrium else "PREMIUM"

    # 3. Liquidity Sweep Check
    prev_high = float(recent["High"].iloc[:-1].max())
    prev_low = float(recent["Low"].iloc[:-1].min())
    last_high = float(recent["High"].iloc[-1])
    last_low = float(recent["Low"].iloc[-1])

    sweep = "NONE"
    if last_high > prev_high and current_price < prev_high:
        sweep = "BUY_SIDE_LIQUIDITY_SWEPT (BEARISH_REVERSAL_SIGNAL)"
    elif last_low < prev_low and current_price > prev_low:
        sweep = "SELL_SIDE_LIQUIDITY_SWEPT (BULLISH_REVERSAL_SIGNAL)"

    # 4. Simplified Order Block
    recent["body"] = (recent["Close"] - recent["Open"]).abs()
    impulse_idx = int(recent["body"].idxmax())
    ob_zone = None
    if impulse_idx > 0:
        ob_candle = recent.iloc[impulse_idx - 1]
        ob_type = "BULLISH_OB" if recent.iloc[impulse_idx]["Close"] > recent.iloc[impulse_idx]["Open"] else "BEARISH_OB"
        ob_zone = {
            "type": ob_type,
            "low": round(float(ob_candle["Low"]), 2),
            "high": round(float(ob_candle["High"]), 2),
        }

    return {
        "swing_high": round(swing_high, 2),
        "swing_low": round(swing_low, 2),
        "equilibrium": round(equilibrium, 2),
        "price_zone": zone,
        "liquidity_sweep": sweep,
        "latest_bullish_fvg": bullish_fvgs[-1] if bullish_fvgs else None,
        "latest_bearish_fvg": bearish_fvgs[-1] if bearish_fvgs else None,
        "order_block": ob_zone,
    }