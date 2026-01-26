import requests
import json
import random
from datetime import datetime, timedelta

# Configuration
BASE_URL = "http://127.0.0.1:8001"
PAIR = "XAUUSD"
BARS_COUNT = 210

def generate_synthetic_history(count):
    history = []
    current_price = 2000.0
    current_time = datetime.utcnow() - timedelta(minutes=15 * count)
    
    for _ in range(count):
        open_price = current_price
        change = random.uniform(-1.0, 1.0)
        close_price = open_price + change
        high_price = max(open_price, close_price) + random.uniform(0, 0.5)
        low_price = min(open_price, close_price) - random.uniform(0, 0.5)
        volume = random.uniform(100, 1000)
        
        history.append({
            "timestamp": current_time.strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
            "open": open_price,
            "high": high_price,
            "low": low_price,
            "close": close_price,
            "volume": volume
        })
        
        current_price = close_price
        current_time += timedelta(minutes=15)
        
    return history, current_time

def test_predict():
    print(f"Generating {BARS_COUNT} bars of synthetic history...")
    history, last_time = generate_synthetic_history(BARS_COUNT)
    
    payload = {
        "pair": PAIR,
        "timestamp": last_time.strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
        "history": history,
        "current_time": datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
        "check_news": True
    }
    
    print(f"Sending request to {BASE_URL}/predict...")
    try:
        response = requests.post(f"{BASE_URL}/predict", json=payload, timeout=10)
        print(f"Status Code: {response.status_code}")
        print("Response Body:")
        try:
            print(json.dumps(response.json(), indent=2))
        except:
            print(response.text)
            
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    test_predict()
