import time
import httpx
import pandas as pd
import json
from datetime import datetime
import asyncio
import os
import sys

# Config
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.schemas.prediction import OHLCBar

class TitanClient:
    def __init__(self, api_url: str = "http://localhost:8000"):
        self.api_url = api_url
        self.pairs = ["EURUSD", "GBPUSD", "XAUUSD"] # Example

    async def get_prediction(self, pair: str, recent_history: list[OHLCBar]):
        """
        Call Titan API to get signal.
        """
        payload = {
            "pair": pair,
            "timestamp": datetime.utcnow().isoformat(),
            "history": [bar.dict() for bar in recent_history],
            "check_news": True
        }
        
        async with httpx.AsyncClient() as client:
            try:
                resp = await client.post(f"{self.api_url}/predict", json=payload, timeout=5.0)
                resp.raise_for_status()
                return resp.json()
            except Exception as e:
                print(f"[API Error] {pair}: {e}")
                return None

    def execute_signal(self, signal_data):
        """
        Mock Execution Logic.
        """
        if not signal_data: return
        
        direction = signal_data['signal']
        pair = signal_data['pair']
        probs = (signal_data['buy_prob'], signal_data['sell_prob'])
        params = signal_data['trade_params']
        
        print(f"[{datetime.now()}] {pair} Signal: {direction} | Buy/Sell: {probs}")
        
        if direction != "HOLD":
            print(f" >>> EXECUTING {direction} {pair}")
            print(f"     TP: {params['tp_bps']} bps")
            print(f"     SL: {params['sl_bps']} bps")
            print(f"     Time Limit: {params['time_limit_mins']} mins")
            # Here: Connect to MT4/Exchange
            
    def _mock_fetch_history(self, pair):
        # Generate dummy 200 bars
        bars = []
        for i in range(200):
            bars.append(OHLCBar(
                timestamp=datetime.utcnow(),
                open=1.1000, high=1.1005, low=1.0995, close=1.1002, volume=100
            ))
        return bars

async def run_live_loop():
    client = TitanClient()
    print("Starting Titan Live Trader...")
    
    while True:
        print("--- Scanning Markets ---")
        for pair in client.pairs:
            # 1. Fetch Data (Mock)
            history = client._mock_fetch_history(pair)
            
            # 2. Get AI Decision
            prediction = await client.get_prediction(pair, history)
            
            # 3. Execute
            client.execute_signal(prediction)
            
        print("Sleeping 15 mins...")
        # In real life: time.sleep(900)
        break # Exit for test

if __name__ == "__main__":
    asyncio.run(run_live_loop())
