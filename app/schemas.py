from pydantic import BaseModel

class TradeSignal(BaseModel):
    ticker: str
    action: str           # BUY, SELL, or HOLD
    entry_price: float
    stop_loss: float
    take_profit: float
    risk_reward_ratio: str
    confidence: str
    reasoning: str