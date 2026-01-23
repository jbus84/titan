from unittest.mock import patch, MagicMock

def test_health_check(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "service": "TMS"}

@patch("httpx.AsyncClient.post")
def test_signal_flow(mock_post, client, db_session):
    # Mock Prediction API response
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {"probability": 0.75} # Strong Buy
    mock_post.return_value = mock_response

    # 1. Request Signal
    payload = {
        "pair": "USDJPY",
        "features": {"close": 150.0, "rsi": 50}
    }
    response = client.post("/signal", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["action"] == "BUY"
    assert data["allowed"] is True
    signal_id = data["signal_id"]
    
    # Verify Trade created in PENDING state
    # (Cannot check DB directly easily without session, so check via API if we had one, 
    # but we can check via open_trade)
    
    # 2. Open Trade (Client confirms)
    open_payload = {
        "signal_id": signal_id,
        "entry_price": 150.05,
        "lot_size": 0.05
    }
    response = client.post("/trade/open", json=open_payload)
    assert response.status_code == 200
    trade_id = response.json()["trade_id"]
    assert response.json()["status"] == "OPEN"
    
    # 3. Verify Open Trades List
    response = client.get("/trades/open")
    assert response.status_code == 200
    trades = response.json()
    assert len(trades) == 1
    assert trades[0]["id"] == trade_id
    assert trades[0]["pair"] == "USDJPY"
    
    # 4. Close Trade
    close_payload = {
        "trade_id": trade_id,
        "exit_price": 150.20,
        "pnl_usd": 15.0  # Profit
    }
    response = client.post("/trade/close", json=close_payload)
    assert response.status_code == 200
    assert response.json()["status"] == "CLOSED"
    
    # 5. Verify Risk Updated
    status_resp = client.get("/status")
    status = status_resp.json()
    assert status["daily_pnl"] == 15.0
    assert status["trade_count"] == 1

@patch("src.tms.risk_monitor.can_trade")
def test_signal_blocked_by_risk(mock_can_trade, client):
    # Simulate Risk Block
    mock_can_trade.return_value = (False, "Too risky")
    
    payload = {
        "pair": "EURUSD",
        "features": {}
    }
    response = client.post("/signal", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["allowed"] is False
    assert data["reason"] == "Too risky"
    assert data["probability"] == 0.0
