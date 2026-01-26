
import sqlite3
import pandas as pd
import sys

conn = sqlite3.connect("data/trades.db")
df = pd.read_sql_query("SELECT pnl_usd FROM trades WHERE status='CLOSED' AND pair='USDJPY'", conn)
conn.close()

if df.empty:
    print("No trades.")
else:
    total = df['pnl_usd'].sum()
    print(f"TOTAL PNL USD: {total}")
