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
                Print("DEBUG: Entered OnStart - VERSION: DEBUG-PATCH-1");
                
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

                var msg = $"TitanBot DEBUG-1\n{BaseUrl}\n{_pairName}";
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
                    if (ageMinutes > 120)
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
                
                var signalTime = lastCompletedBarTime.ToUniversalTime();
                var task = RequestSignal(history, signalTime, Server.Time.ToUniversalTime());
                if (task.Wait(TimeSpan.FromSeconds(5)))
                {
                    _lastProcessedBarTime = lastCompletedBarTime;
                    var response = task.Result;
                    if (response != null)
                    {
                        ProcessEnsembleResponse(response);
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
                 var currentTime = Server.Time.ToUniversalTime();
                 // Notify Close
                 _ = NotifyTradeClose(pos.Label, pos.EntryPrice, pos.NetProfit, currentTime);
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
                    Print($"Limit Order Filled: {pos.Id} [{order.Label}] @ {pos.EntryPrice:F5}");
                    var currentTime = Server.Time.ToUniversalTime();
                    _ = NotifyTradeOpen(order.Label, pos.EntryPrice, pos.VolumeInUnits / 100000.0, currentTime);
                }
            }
        }

        private List<object> GetHistory()
        {
            var bars = new List<object>();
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

        private async Task<PredictionResponse> RequestSignal(List<object> history, DateTime signalTime, DateTime currentTime)
        {
            try
            {
                Print($"DEBUG: RequestSignal STARTED for {signalTime}");
                var payload = new
                {
                    pair = _pairName,
                    timestamp = signalTime,
                    history = history,
                    current_time = currentTime,
                    check_news = true
                };

                var json = JsonSerializer.Serialize(payload);
                var content = new StringContent(json, Encoding.UTF8, "application/json");

                Print($"DEBUG: Sending POST to {"http://127.0.0.1:8001/predict"} (Payload size: {json.Length})"); // Hardcoded for debug confirmation
                var response = await _client.PostAsync($"{BaseUrl}/predict", content);
                
                Print($"DEBUG: Response Received. Status: {response.StatusCode}");
                
                if (response.IsSuccessStatusCode)
                {
                    var respStr = await response.Content.ReadAsStringAsync();
                    Print($"DEBUG: Response Body len: {respStr.Length}");
                    return JsonSerializer.Deserialize<PredictionResponse>(respStr, _jsonOptions);
                }
                else 
                {
                    Print($"API Error: {response.StatusCode} - {await response.Content.ReadAsStringAsync()}");
                    return null;
                }
            }
            catch (Exception ex)
            {
                Print($"EXCEPTION in RequestSignal: {ex.GetType().Name} - {ex.Message}");
                if (ex.InnerException != null) Print($"Inner: {ex.InnerException.Message}");
                return null;
            }
        }

        private void ProcessEnsembleResponse(PredictionResponse response)
        {
            // 1. Check News Block
            if (response.news_restricted)
            {
                Print("NEWS_BLOCK: New trades restricted.");
                return;
            }

            // 2. Process Ensemble Signals
            // If API returns list, use it. Else fall back to legacy signal?
            // V2.1.0 always returns ensemble_signals (even if empty)
            
            if (response.ensemble_signals != null && response.ensemble_signals.Count > 0)
            {
                foreach (var sig in response.ensemble_signals)
                {
                    ProcessSingleSignal(sig);
                }
            }
            else if (response.signal != "HOLD" && response.trade_params != null) 
            {
                // Fallback for Legacy API (Single Logic)
                var fallbackSig = new SignalDetail 
                { 
                    model_name = "legacy", 
                    signal = response.signal, 
                    trade_params = response.trade_params 
                };
                ProcessSingleSignal(fallbackSig);
            }
        }

        private void ProcessSingleSignal(SignalDetail sig)
        {
            if (sig.signal == "HOLD") return;

            // Unique Label per Model to allow stacking
            // Format: "Titan_ModelName"
            // We only want ONE position per model at a time.
            string label = $"Titan_{sig.model_name}";
            
            // Check if we already have an open position OR pending order for this model
            var existingPos = Positions.Find(label, SymbolName);
            var existingOrder = PendingOrders.FirstOrDefault(o => o.Label == label && o.SymbolName == SymbolName);

            if (existingPos != null)
            {
                Print($"IGNORED: Position already active for {sig.model_name}");
                return;
            }
            
            if (existingOrder != null) 
            {
                Print($"IGNORED: Pending Limit Order active for {sig.model_name}");
                return; 
            }

            // Execute
            Print($"EXECUTING {sig.model_name}: {sig.signal} @ {sig.probability:P1}");
            ExecuteLimitTrade(sig, label);
        }

        private void ExecuteLimitTrade(SignalDetail sig, string label)
        {
            var tradeType = sig.signal == "BUY" ? TradeType.Buy : TradeType.Sell;
            
            // Volume: Default 0.1 lots? Or Use parameter?
            // Parameter LotSize is global.
            // Let's use config LotSize (0.05 default).
            var volume = Symbol.QuantityToVolumeInUnits(LotSize);

            // Passive Entry: Maker Price
            double targetPrice = tradeType == TradeType.Buy ? Symbol.Bid : Symbol.Ask;

            // TP/SL in Pips
            double slPips = 100;
            double tpPips = 5;

            if (sig.trade_params != null)
            {
                // Convert BPS to Pips
                // BPS = 0.01%. 10 BPS = 0.1%.
                // Pips = (Price * BPS/10000) / PipSize
                
                 double slDist = targetPrice * (sig.trade_params.sl_bps / 10000.0);
                 slPips = slDist / Symbol.PipSize;
                 
                 double tpDist = targetPrice * (sig.trade_params.tp_bps / 10000.0);
                 tpPips = tpDist / Symbol.PipSize;
                 
                 // Minimum 1 pip safety?
                 slPips = Math.Max(1.0, slPips);
                 tpPips = Math.Max(1.0, tpPips);
            }

            // Expiry
            DateTime? expiry = Server.Time.AddMinutes(15); 

            // Place Limit
            var result = PlaceLimitOrder(tradeType, SymbolName, volume, targetPrice, label, slPips, tpPips, expiry);

            if (result.IsSuccessful)
            {
                Print($"Placed Limit for {label} (TP:{tpPips:F1}, SL:{slPips:F1})");
            }
            else
            {
                Print($"Order Failed for {label}: {result.Error}");
            }
        }

        private async Task NotifyTradeOpen(string signalId, double price, double lots, DateTime openTime)
        {
             // Stub for webhook logging
             await Task.CompletedTask;
        }

        private async Task NotifyTradeClose(string signalId, double exitPrice, double pnlUsd, DateTime closeTime)
        {
             // Stub for webhook logging
             await Task.CompletedTask;
        }
    }

    // --- JSON MOELS ---
    public class PredictionResponse
    {
        public string pair { get; set; }
        public string timestamp { get; set; }
        public string signal { get; set; } // Legacy top level
        public List<SignalDetail> ensemble_signals { get; set; }
        public TradeParams trade_params { get; set; } // Legacy top level
        public bool news_restricted { get; set; }
    }

    public class SignalDetail
    {
        public string model_name { get; set; }
        public string signal { get; set; }
        public double probability { get; set; }
        public TradeParams trade_params { get; set; }
    }

    public class TradeParams 
    {
        public double tp_bps { get; set; }
        public double sl_bps { get; set; }
        public int time_limit_mins { get; set; }
    }
}
