from src.tms import risk_monitor

def test_daily_loss_limit(db_session):
    # 1. Start fresh
    status = risk_monitor.get_risk_status(db_session)
    assert status['daily_pnl'] == 0.0
    assert status['can_trade'] is True
    
    # 2. Incur small loss ($50)
    risk_monitor.update_daily_pnl(db_session, -50.0)
    status = risk_monitor.get_risk_status(db_session)
    assert status['daily_pnl'] == -50.0
    assert status['can_trade'] is True
    
    # 3. Approach limit ($440 loss) -> Threshold is $450
    risk_monitor.update_daily_pnl(db_session, -390.0)
    status = risk_monitor.get_risk_status(db_session)
    assert status['daily_pnl'] == -440.0
    assert status['can_trade'] is True
    
    # 4. Breach buffer ($460 loss)
    risk_monitor.update_daily_pnl(db_session, -20.0)
    status = risk_monitor.get_risk_status(db_session)
    assert status['daily_pnl'] == -460.0
    assert status['can_trade'] is False
    
    # 5. Check logic directly
    allowed, reason = risk_monitor.check_daily_limit(db_session)
    assert allowed is False
    assert "Daily loss limit approaching" in reason

def test_total_loss_limit(db_session):
    # 1. Setup: Start with $1000 prior loss (Equity=9000), Day starts fresh
    # This simulates a bad history but clean day.
    # Total Drop is $1000. Limit is $1000.
    
    # Manually create snapshot to bypass update_daily_pnl side effects
    from src.tms.models import DailyRiskSnapshot
    from datetime import date
    
    today = date.today().isoformat()
    # Scenario: account fell to 9150 previously.
    # Total loss is 850. Buffer is at 900.
    snapshot = DailyRiskSnapshot(
        date=today,
        start_equity=9150.0,
        current_equity=9150.0,
        daily_pnl=0.0,
        max_daily_drawdown=0.0
    )
    db_session.add(snapshot)
    db_session.commit()
    
    status = risk_monitor.get_risk_status(db_session)
    # Total PnL = 9150 - 10000 = -850
    assert status['total_pnl'] == -850.0
    assert status['can_trade'] is True
    
    # 2. Incur $100 daily loss.
    # New Equity = 9050. Total Loss = -950.
    # -950 is worse than -900 threshold.
    risk_monitor.update_daily_pnl(db_session, -100.0)
    
    status = risk_monitor.get_risk_status(db_session)
    assert status['total_pnl'] == -950.0
    assert status['can_trade'] is False
    
    allowed, reason = risk_monitor.check_total_limit(db_session)
    assert allowed is False
    assert "Total loss limit approaching" in reason
