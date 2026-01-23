import time
import requests
import subprocess
import signal
import os
import sys
import pytest

# Constants
PREDICT_PORT = 8000
TMS_PORT = 8001
HOST = "localhost"

@pytest.fixture(scope="module")
def services():
    """
    Start Prediction API and TMS services for integration testing.
    """
    env = os.environ.copy()
    env["PYTHONPATH"] = os.getcwd() # Ensure src is discoverable
    
    # 1. Start Prediction API
    # Assuming uvicorn src.api.main:app is the way to run it
    pred_proc = subprocess.Popen(
        ["uvicorn", "src.api.main:app", "--port", str(PREDICT_PORT)],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL
    )
    
    # 2. Start TMS
    tms_proc = subprocess.Popen(
        ["python3", "scripts/start_tms.py"],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL
    )
    
    # Wait for startup
    time.sleep(5)
    
    yield
    
    # Cleanup
    os.kill(pred_proc.pid, signal.SIGTERM)
    os.kill(tms_proc.pid, signal.SIGTERM)


def test_integration_flow(services):
    """
    Test the full flow:
    Client -> TMS -> Prediction API -> TMS -> Client
    """
    base_url = f"http://{HOST}:{TMS_PORT}"
    
    # 1. Health Checks
    try:
        tms_health = requests.get(f"{base_url}/health")
        assert tms_health.status_code == 200
        assert tms_health.json()["status"] == "ok"
    except requests.exceptions.ConnectionError:
        pytest.fail("TMS is not reachable")
        
    try:
        pred_health = requests.get(f"http://{HOST}:{PREDICT_PORT}/health")
        # Prediction API might return 'degraded' if models aren't loaded, but it should answer
        assert pred_health.status_code == 200
    except requests.exceptions.ConnectionError:
        pytest.fail("Prediction API is not reachable")

    # 2. Request Signal
    # Note: Models might not be loaded if files don't exist, which returns 503 from Prediction API usually?
    # Or prediction API returns 0/0 probs. We handle both in code but let's see.
    
    payload = {
        "pair": "EURUSD",
        "features": {
            "close": 1.1000,
            "rsi": 50.0,
            "sma_200": 1.0900
            # Add other required features if strict validation exists
            # For now hoping loose schema or minimal required
        }
    }
    
    response = requests.post(f"{base_url}/signal", json=payload)
    assert response.status_code == 200
    data = response.json()
    
    # Check structure
    assert "signal_id" in data
    assert "allowed" in data
    assert "probability" in data
    
    # Even if probability is 0.0 (because no models), flow is successful if we got a response
    print(f"\nIntegration Result: {data}")

    # 3. Open Trade
    if data["allowed"] and data["action"] is not None:
         trade_open_payload = {
             "signal_id": data["signal_id"],
             "entry_price": 1.1005,
             "lot_size": 0.05
         }
         open_resp = requests.post(f"{base_url}/trade/open", json=trade_open_payload)
         assert open_resp.status_code == 200
         assert open_resp.json()["status"] == "OPEN"
    else:
        print("\nSkipping /trade/open (No Signal Generated)")

if __name__ == "__main__":
    # Allow running directly script for debug
    pytest.main([__file__])
