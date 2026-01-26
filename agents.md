# Titan Agents

This document outlines the agents and bots that interact with the Titan ecosystem.

## cBot (TitanTradeManager)

The cBot is a C# algorithm running in **cTrader Automate**. It executes trades based on signals from the Titan API.

### Synchronization
To sync the local C# code with the cTrader Robots directory:

```bash
make deploy-cbot
```

This command:
1.  Takes the source from `src/cbot/TitanTradeManager.cs`.
2.  Deploys it to `~/cAlgo/Sources/Robots/TitanTradeManager/TitanTradeManager/TitanTradeManager.cs` (Standard macOS cTrader path).
3.  **Note**: After deployment, you must open **cTrader Automate** and click **Build** to recompile the bot.

### Configuration
The Bot logic is minimal and relies on the API for:
*   **Threshold**: Logic determines BUY/SELL/HOLD from probability.
*   **Trade Params**: TP (BPS), SL (BPS), and Timeout (Minutes) are sent by the API.
*   **Hard Fallbacks**: If API is unreachable, bot has internal hard defaults (updated via `src/cbot/TitanTradeManager.cs`).
