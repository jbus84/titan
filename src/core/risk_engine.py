import os
import src.core.ftmo_config as cfg

class RiskEngine:
    """
    Risk Engine for calculating normalized lot sizes across different asset classes.
    Ensures that a 1-pip (or 1-point) move has a consistent dollar impact
    relative to the account balance and volatility.
    """
    
    @staticmethod
    def get_lot_size(symbol: str, target_risk_bps: float = 5.0) -> float:
        """
        Calculates the appropriate lot size for a given symbol.
        Normalizes risk such that the dollar impact is consistent.
        
        Args:
            symbol: The currency pair or commodity (e.g. 'EURUSD', 'XBRUSD')
            target_risk_bps: Target risk in basis points of the account balance.
            
        Returns:
            Lot size (floated to 2 decimal places)
        """
        if symbol not in cfg.SYMBOLS:
            print(f"RiskEngine Warning: {symbol} not in config. Defaulting to minimal risk.")
            return 0.01
            
        spec = cfg.SYMBOLS[symbol]
        contract_size = spec['contract_size']
        asset_type = spec['type']
        
        # 1. Base Dollar Risk for the trade
        # For a $10,000 account, 5 BPS = $5.00
        dollar_risk = cfg.INITIAL_BALANCE * (target_risk_bps / 10000.0)
        
        # 2. Volatility Dampening
        dampener = cfg.VOL_DAMPENER_FX
        if asset_type == 'OIL':
            dampener = cfg.VOL_DAMPENER_OIL
        elif asset_type == 'METAL':
            dampener = cfg.VOL_DAMPENER_METAL
            
        # 3. Calculate Lot Size
        # Formula: LotSize = (DollarRisk * Dampener) / (Value per Lot per 1.0 move)
        # Note: In most platforms, the profit for 1 lot is: (Price_Move * ContractSize)
        # We want to normalize so that a standard "Structural Snap" has a fixed impact.
        
        # For FX: 1.0 move = 100% price change. 
        # A 10 BPS move (0.0010) with 0.05 lots = $5.00 profit.
        # This confirms 0.05 is the "Baseline" for FX.
        
        if asset_type == 'FX':
            # Target: 0.05 lots for FX is our validated safe baseline
            lot_size = cfg.MAX_OPEN_LOTS_PER_SYMBOL * dampener
        else:
            # COMMODITIES: Use Notional Normalization
            # We want each commodity trade to have roughly the same USD notional 
            # as our FX baseline (~$5,000 exposure on a $10k account).
            
            # Anchor Prices (Fallbacks for normalization)
            anchor_prices = {
                'XAUUSD': 2500.0,
                'XAGUSD': 30.0,
                'XBRUSD': 80.0
            }
            price = anchor_prices.get(symbol, 1.0)
            
            # Target Notional (FX Baseline)
            # 0.05 lots of EURUSD @ 1.08 = $5,400 notional
            target_notional = 5400.0 
            
            # Formula: LotSize = (TargetNotional * Dampener) / (Price * ContractSize)
            lot_size = (target_notional * dampener) / (price * contract_size)
            
        # 4. Final Constraints
        lot_size = round(lot_size, 2)
        
        # Hard Cap from FTMO Config
        # Metals and FX are strictly capped by the safety limit. 
        # Oil is already marked non-tradable in service.py, but we keep logic consistent.
        if asset_type != 'OIL':
            lot_size = min(lot_size, cfg.MAX_OPEN_LOTS_PER_SYMBOL)
            
        return max(lot_size, 0.01)
            
if __name__ == "__main__":
    # Test cases
    print(f"EURUSD size: {RiskEngine.get_lot_size('EURUSD')}")
    print(f"XAUUSD size: {RiskEngine.get_lot_size('XAUUSD')}")
    print(f"XAGUSD size: {RiskEngine.get_lot_size('XAGUSD')}")
    print(f"XBRUSD size: {RiskEngine.get_lot_size('XBRUSD')}")
