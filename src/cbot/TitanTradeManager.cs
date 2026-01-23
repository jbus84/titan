using System;
using System.Linq;
using System.Net.Http;
using System.Text;
using System.Text.Json; // Use Built-in JSON
using System.Threading.Tasks;
using System.Collections.Generic;
using cAlgo.API;
using cAlgo.API.Internals;
using cAlgo.API.Indicators;

namespace cAlgo.Robots
{
    [Robot(TimeZone = TimeZones.UTC, AccessRights = AccessRights.FullAccess)]
    public class TitanTradeManager : Robot
    {
        [Parameter("Prediction API URL", DefaultValue = "http://127.0.0.1:8001")]
        public string BaseUrl { get; set; }

        [Parameter("Lot Size", DefaultValue = 0.05, MinValue = 0.01, Step = 0.01)]
        public double LotSize { get; set; }

        private HttpClient _client;
        private string _pairName;
        private Bars _m15Bars;
        private DateTime _lastProcessedBarTime = DateTime.MinValue;

        protected override void OnStart()
        {
            try 
            {
                Print("DEBUG: Entered OnStart");
                
                _client = new HttpClient();
                _client.Timeout = TimeSpan.FromSeconds(10);
                
                // Initialize 15m Bar Series (Timeframe Independent)
                _m15Bars = MarketData.GetBars(TimeFrame.Minute15);
                
                if (Symbol == null)
                    Print("DEBUG: Symbol is null!");
                else
                    Print($"DEBUG: Symbol is {Symbol.Name}");
                    
                _pairName = Symbol.Name.Replace("/", ""); 
                
                // Subscribe to Position Closed Event
                Positions.Closed += OnPositionsClosed;
                
                // Subscribe to Pending Order Filled Event (for limit orders)
                PendingOrders.Filled += OnPendingOrderFilled;

                var msg = $"TitanBot Running\n{BaseUrl}\n{_pairName}";
                Chart.DrawStaticText("debug_txt", msg, VerticalAlignment.Top, HorizontalAlignment.Left, Color.Red);
                Print($"DEBUG: TitanTradeManager Started for {_pairName}. API: {BaseUrl}");
            }
            catch (Exception ex)
            {
                Print($"ERROR in OnStart: {ex}");
                Chart.DrawStaticText("error_txt", $"Start Error: {ex.Message}", VerticalAlignment.Top, HorizontalAlignment.Left, Color.Red);
            }
        }

        private int _barsProcessed = 0;

        protected override void OnBar()
        {
            try
            {
                // Only evaluate on the COMPLETION of a 15-minute bar
                var lastCompletedBarTime = _m15Bars.OpenTimes[_m15Bars.Count - 2];
                
                if (lastCompletedBarTime <= _lastProcessedBarTime)
                {
                    // No new 15m bar completed yet
                    return;
                }

                _barsProcessed++;
                Print($"DEBUG: New 15m Bar Completed: {lastCompletedBarTime} (Total Processed: {_barsProcessed})");

                // PROACTIVE TIME LIMIT: Close positions older than 240 minutes (4 hours)
                var currentTime = Server.Time;
                foreach (var pos in Positions.Where(p => p.SymbolName == SymbolName && p.Label != null))
                {
                    var ageMinutes = (currentTime - pos.EntryTime).TotalMinutes;
                    if (ageMinutes > 240)
                    {
                        Print($"TIME LIMIT: Closing {pos.Id} ({pos.TradeType}) after {ageMinutes:F0} minutes");
                        ClosePosition(pos);
                    }
                }

                // FRIDAY MARKET CLOSE: Close all positions before weekend
                if (currentTime.DayOfWeek == DayOfWeek.Friday)
                {
                    // Force close after 21:45 UTC
                    if (currentTime.Hour >= 21 && currentTime.Minute >= 45)
                    {
                        foreach (var pos in Positions.Where(p => p.SymbolName == SymbolName))
                        {
                            Print($"FRIDAY_CLOSE: Closing {pos.Id} ({pos.TradeType}) before weekend");
                            ClosePosition(pos);
                        }
                    }
                    
                    // Skip signal request after 20:00 UTC (no point, won't open new trades)
                    if (currentTime.Hour >= 20)
                    {
                        Print("FRIDAY TRADING CUTOFF: Skipping signal request after 20:00 UTC");
                        return;
                    }
                }

                var history = GetHistory();
                
                var task = RequestSignal(history, lastCompletedBarTime.ToUniversalTime());
                if (task.Wait(TimeSpan.FromSeconds(5)))
                {
                    _lastProcessedBarTime = lastCompletedBarTime;
                    var signal = task.Result;
                    if (signal != null)
                    {
                        ProcessSignal(signal);
                    }
                }
                else
                {
                    Print("DEBUG: Network Timeout");
                }
            }
            catch (Exception ex)
            {
                Print($"ERROR in OnBar: {ex.InnerException?.Message ?? ex.Message}");
            }
        }
        
        protected override void OnStop()
        {
            _client.Dispose();
        }

        private void OnPositionsClosed(PositionClosedEventArgs args)
        {
            var pos = args.Position;
            if (pos.SymbolName == SymbolName && !string.IsNullOrEmpty(pos.Label))
            {
                 // Capture time on main thread
                 var currentTime = Server.Time.ToUniversalTime();
                 
                 // Retrieve the exact closing price from history
                 var historicalTrade = History.FindLast(pos.Label, pos.SymbolName);
                 double exitPrice = historicalTrade != null ? historicalTrade.ClosingPrice : pos.EntryPrice;

                 // Fire and forget async notification
                 _ = NotifyTradeClose(pos.Label, exitPrice, pos.NetProfit, currentTime);
            }
        }
        
        private void OnPendingOrderFilled(PendingOrderFilledEventArgs args)
        {
            var order = args.PendingOrder;
            if (order.SymbolName == SymbolName && !string.IsNullOrEmpty(order.Label))
            {
                var pos = args.Position;
                if (pos != null)
                {
                    Print($"Limit Order Filled: {pos.Id} @ {pos.EntryPrice:F5}");
                    var currentTime = Server.Time.ToUniversalTime();
                    _ = NotifyTradeOpen(order.Label, pos.EntryPrice, pos.VolumeInUnits / 100000.0, currentTime);
                }
            }
        }

        private List<object> GetHistory()
        {
            var bars = new List<object>();
            // Use the explicit 15m series for history
            int endIndex = _m15Bars.Count - 2;
            int startIndex = Math.Max(0, endIndex - 210);

            for (int i = startIndex; i <= endIndex; i++)
            {
                bars.Add(new
                {
                    timestamp = _m15Bars.OpenTimes[i].ToString("O"),
                    open = _m15Bars.OpenPrices[i],
                    high = _m15Bars.HighPrices[i],
                    low = _m15Bars.LowPrices[i],
                    close = _m15Bars.ClosePrices[i],
                    volume = _m15Bars.TickVolumes[i]
                });
            }
            return bars;
        }

        private static readonly JsonSerializerOptions _jsonOptions = new JsonSerializerOptions
        {
            PropertyNameCaseInsensitive = true
        };

        private async Task<SignalResponse> RequestSignal(List<object> history, DateTime currentTime)
        {
            try
            {
                var payload = new
                {
                    pair = _pairName,
                    history = history,
                    current_time = currentTime,
                    bid = Symbol.Bid,
                    ask = Symbol.Ask
                };

                var json = JsonSerializer.Serialize(payload);
                var content = new StringContent(json, Encoding.UTF8, "application/json");

                var response = await _client.PostAsync($"{BaseUrl}/signal", content);
                
                if (response.IsSuccessStatusCode)
                {
                    var respStr = await response.Content.ReadAsStringAsync();
                    return JsonSerializer.Deserialize<SignalResponse>(respStr, _jsonOptions);
                }
                else 
                {
                    Print($"API Error: {response.StatusCode} - {await response.Content.ReadAsStringAsync()}");
                    return null;
                }
            }
            catch (Exception ex)
            {
                Print($"Exception requesting signal: {ex.Message}");
                return null;
            }
        }

        private void ProcessSignal(SignalResponse signal)
        {
             if (signal.allowed && !string.IsNullOrEmpty(signal.action))
            {
                if (signal.action == "CLOSE")
                {
                    var pos = Positions.Find(signal.signal_id, SymbolName);
                     // Fallback: If signal_id match fails, find ANY open position for this symbol
                    if (pos == null) pos = Positions.Find(SymbolName);

                    if (pos != null)
                    {
                        Print($"Closing Trade {pos.Id} Reason: {signal.reason}");
                        pos.Close();
                    }
                    else
                    {
                        Print("DEBUG: Received CLOSE signal but no position found. Forcing TMS Sync.");
                        // Capture time on main thread
                        var currentTime = Server.Time.ToUniversalTime();
                        // Force TMS to close the ghost trade to break the loop
                        _ = NotifyTradeClose(signal.signal_id, 0, 0, currentTime);
                    }
                }
                else
                {
                    // BUY/SELL Logic
                    var existingPos = Positions.Find(SymbolName);
                    if (existingPos != null)
                    {
                        Print($"DEBUG: Position already open. Ignoring {signal.action}.");
                    }
                    else 
                    {
                        Print($"Signal Received: {signal.action} @ {signal.probability:P1}");
                        ExecuteTrade(signal);
                    }
                }
            }
            else
            {
                 if (!string.IsNullOrEmpty(signal.reason) && signal.reason != "No signal (below threshold)")
                     Print($"DEBUG: Rejected. Reason: {signal.reason} (Prob: {signal.probability:P2})");
            }
        }

        private void ExecuteTrade(SignalResponse signal)
        {
            // Already on Main Thread via ProcessSignal -> OnBar
            var tradeType = signal.action == "BUY" ? TradeType.Buy : TradeType.Sell;
            var volume = Symbol.QuantityToVolumeInUnits(signal.lot_size);
            
            // Dynamic TP/SL from API (Basis Points)
            double slPips = 40;
            double tpPips = 10;
            
            if (signal.trade_params != null)
            {
                // Use correct entry price: BUY enters at ASK, SELL enters at BID
                double price = tradeType == TradeType.Buy ? Symbol.Ask : Symbol.Bid;
                double slDist = price * (signal.trade_params.sl_bps / 10000.0);
                slPips = slDist / Symbol.PipSize;
                
                double tpDist = price * (signal.trade_params.tp_bps / 10000.0);
                tpPips = tpDist / Symbol.PipSize;
                
                Print($"DEBUG: Market Order TP/SL: Price={price:F5} SL={slPips:F1} pips, TP={tpPips:F1} pips");
            }
            
            // Use Market Order (matches broker reality)
            var result = ExecuteMarketOrder(tradeType, SymbolName, volume, signal.signal_id, slPips, tpPips);
            
            if (result.IsSuccessful)
            {
                var pos = result.Position;
                Print($"Trade Executed: {pos.Id} {pos.TradeType} @ {pos.EntryPrice}");
                var currentTime = Server.Time.ToUniversalTime();
                _ = NotifyTradeOpen(signal.signal_id, pos.EntryPrice, signal.lot_size, currentTime);
            }
            else
            {
                Print($"Execution Failed: {result.Error}");
            }
        }

        private async Task NotifyTradeOpen(string signalId, double price, double lots, DateTime openTime)
        {
             try
            {
                var payload = new
                {
                    signal_id = signalId,
                    entry_price = price,
                    lot_size = lots,
                    open_time = openTime.ToString("O") // Correctly formatted ISO8601
                };
                
                var json = JsonSerializer.Serialize(payload);
                await _client.PostAsync($"{BaseUrl}/trade/open", new StringContent(json, Encoding.UTF8, "application/json"));
            }
            catch {}
        }

        private async Task NotifyTradeClose(string signalId, double exitPrice, double pnlUsd, DateTime closeTime)
        {
             try
            {
                var payload = new
                {
                    signal_id = signalId,
                    exit_price = exitPrice,
                    pnl_usd = pnlUsd,
                    close_time = closeTime.ToString("O")
                };
                var json = JsonSerializer.Serialize(payload);
                await _client.PostAsync($"{BaseUrl}/trade/close", new StringContent(json, Encoding.UTF8, "application/json"));
            }
            catch {}
        }
    }

    public class SignalResponse
    {
        public string signal_id { get; set; }
        public string action { get; set; }
        public double probability { get; set; }
        public double lot_size { get; set; }
        public bool allowed { get; set; }
        public string reason { get; set; }
        public TradeParams trade_params { get; set; }
    }

    public class TradeParams 
    {
        public double tp_bps { get; set; }
        public double sl_bps { get; set; }
        public int time_limit_mins { get; set; }
    }
}
