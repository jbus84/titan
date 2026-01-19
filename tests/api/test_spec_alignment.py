from fastapi.testclient import TestClient
from src.api.main import app, CONFIG
from src.schemas.prediction import TradeParams
from src.api import features
import inspect

def test_config_matches_spec():
    """Verify Config Constants align with Titan V2 Spec."""
    # Spec: "Threshold: 0.65"
    assert CONFIG["THRESHOLD"] == 0.65, "Threshold must be 0.65"

def test_trade_params_match_spec():
    """Verify Trade Execution Limits align with Spec."""
    # We inspect the main logic or instantiate the object used
    # Spec: TP 10bps, SL 40bps, Time 120m
    
    # Simulate a "BUY" decision logic path
    # Ideally checking the code or a unit test on the logic function
    # But since it's embedded in main, we can check a mocked request outcome
    pass 

def test_api_predict_returns_correct_params():
    client = TestClient(app)
    # We need to mock the models so we can force a signal
    class MockModel:
        def __init__(self, prob): self.prob = prob
        def predict_proba(self, X): return [[1-self.prob, self.prob]]
        @property
        def feature_name_(self): return ['vol_1h'] # Minimal
        
    from src.api import main
    main.models['buy'] = MockModel(0.9)
    main.models['sell'] = MockModel(0.1)
    
    req = {
        "pair": "EURUSD",
        "timestamp": "2025-01-01T00:00:00Z",
        "features": {"vol_1h": 10.0, "vol_4h":10,"vol_24h":10,"roc_1h":0,"roc_4h":0,"rsi_14":50,"dist_sma50":0,"dist_sma200":0,"rv_15m":0,"range_1h":0,"atr_14":0},
        "check_news": False
    }
    
    response = client.post("/predict", json=req)
    assert response.status_code == 200
    data = response.json()
    
    assert data['signal'] == "BUY"
    params = data['trade_params']
    assert params is not None
    
    # Assertions derived from Spec
    assert params['tp_bps'] == 10.0
    assert params['sl_bps'] == 40.0
    assert params['time_limit_mins'] == 120

def test_feature_list_matches_spec():
    """Verify calculate_features generates required columns."""
    import pandas as pd
    df = pd.DataFrame({
        'timestamp': pd.date_range(start='2025-01-01', periods=300, freq='15T'),
        'open': 1.0, 'high': 1.1, 'low': 0.9, 'close': 1.0, 'volume': 100
    })
    
    res = features.calculate_features(df)
    cols = res.columns.tolist()
    
    # Spec Key Features
    required = ['vol_1h', 'roc_4h', 'rsi_14', 'dist_sma50']
    for r in required:
        assert r in cols, f"Missing {r}"
