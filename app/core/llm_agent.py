import os
import re
import json
from langchain_core.prompts import ChatPromptTemplate
from app.schemas import TradeSignal

def get_llm():
    groq_key = os.getenv("GROQ_API_KEY")
    if groq_key:
        from langchain_groq import ChatGroq
        return ChatGroq(
            api_key=groq_key,
            model=os.getenv("GROQ_MODEL_ID", "qwen/qwen3.8-27b"),
            temperature=0.1,
            max_tokens=1024,
        )

    from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
    llm = HuggingFaceEndpoint(
        repo_id=os.getenv("HF_MODEL_ID", "meta-llama/Llama-3.1-8B-Instruct"),
        task="text-generation",
        huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_API_TOKEN"),
        temperature=0.1,
        max_new_tokens=1024,
    )
    return ChatHuggingFace(llm=llm)

def generate_trade_prediction(ticker: str, mtf_analysis: dict) -> TradeSignal:
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are an institutional quantitative and ICT (Inner Circle Trader) trading analyst. "
            "Analyze the multi-timeframe math and ICT data (HTF 1D for bias, MTF 1H for structure, LTF 15M for entry). "
            "Return ONLY a valid JSON object matching this exact schema: "
            '{{"ticker": str, "action": "BUY"|"SELL"|"HOLD", "entry_price": float, '
            '"stop_loss": float, "take_profit": float, "risk_reward_ratio": str, '
            '"confidence": "HIGH"|"MEDIUM"|"LOW", "reasoning": str}}. '
            "Use ATR and ICT Order Blocks/Swing levels to place logical SL and TP."
        ),
        (
            "human",
            "Ticker: {ticker}\nMulti-Timeframe Analysis:\n{analysis_json}"
        ),
    ])

    chain = prompt | get_llm()
    response = chain.invoke({
        "ticker": ticker,
        "analysis_json": json.dumps(mtf_analysis, indent=2),
    })

    raw = response.content.strip()
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if match:
        raw = match.group(0)

    return TradeSignal(**json.loads(raw))