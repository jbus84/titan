
import nbformat

NB_PATH = "eda/03_dtw_analysis.ipynb"

with open(NB_PATH, 'r') as f:
    nb = nbformat.read(f, as_version=4)

# Find Section 8 Markdown and Code cells to enhance
for i, cell in enumerate(nb.cells):
    if cell.cell_type == 'markdown' and "# 8. Separating Temporal vs Price Dislocation" in cell.source:
        # Enhance Markdown Explanation
        cell.source = """# 8. Separating Temporal vs Price Dislocation

## How to Interpret This Analysis
We are separating two types of market anomalies to find the best trading opportunities.

### The Two Dimensions:
1.  **X-Axis: Absolute Temporal Lag (Path Deviation)**
    *   *What it means:* How far apart are the timestamps for matching price shapes?
    *   *High Value:* One asset is leading the other by a significant time (e.g., 20 seconds).
    *   *Trading Implication:* **Higher is Better.** We want a clear latency to exploit.

2.  **Y-Axis: Residual DTW Distance (Shape Mismatch)**
    *   *What it means:* After shifting time to align them, do the price shapes actually match?
    *   *Low Value:* "Perfect Match" ( The line shapes look identical).
    *   *High Value:* "Broken Correlation" (One asset spiked while the other flatlined).
    *   *Trading Implication:* **Lower is Better.** We want identical moves, just delayed.

### The "Trade Zone" (Green Quadrant)
*   **Target:** Bottom-Right Quadrant.
*   **Conditions:** High Lag (X) + Low Distance (Y).
*   **Meaning:** "Futures moved, and Spot is making the *exact same move*, just 30 seconds later." -> **High Confidence Arb.**

### The "Danger Zone" (Red Quadrant)
*   **Target:** Top-Right Quadrant.
*   **Conditions:** High Lag (X) + High Distance (Y).
*   **Meaning:** "Futures moved, but Spot is reacting chaotically or not following the shape." -> **Liquidity Break / High Risk.**
"""

    if cell.cell_type == 'code' and "# 8.2 Visualize Separation" in cell.source:
        # Enhance Plot Annotations - NOTE: Using \\n for newline in generated code string to avoid SyntaxError
        cell.source = """
# 8.2 Visualize Separation with Trading Zones
plt.figure(figsize=(12, 8))
plt.scatter(df_sep['abs_lag'], df_sep['norm_dist'], c=df_sep['duration'], cmap='viridis', s=150, alpha=0.8, edgecolors='black')
plt.colorbar(label='Duration (steps)')
plt.title("Dislocation Quality Filter: Lag vs. Shape Mismatch", fontsize=14)
plt.xlabel("Temporal Lag (Profit Potential) -->", fontsize=12)
plt.ylabel("<-- Shape Mismatch (Risk) -->", fontsize=12)
plt.grid(True, linestyle='--', alpha=0.5)

# Calculate Quadrant Thresholds (Median)
mid_x = df_sep['abs_lag'].median()
mid_y = df_sep['norm_dist'].median()

# Draw Quadrant Lines
plt.axvline(mid_x, color='gray', linestyle=':', alpha=0.5)
plt.axhline(mid_y, color='gray', linestyle=':', alpha=0.5)

# Annotate Zones
# Zone 1: High Lag, Low Distance (Ideal)
plt.text(df_sep['abs_lag'].max()*0.95, df_sep['norm_dist'].min(), "IDEAL ARB\\n(Trade This)", 
         fontsize=12, color='green', fontweight='bold', ha='right', va='bottom', bbox=dict(facecolor='white', alpha=0.7))

# Zone 2: High Lag, High Distance (Broken)
plt.text(df_sep['abs_lag'].max()*0.95, df_sep['norm_dist'].max()*0.95, "BROKEN / RISKY\\n(Avoid)", 
         fontsize=12, color='red', fontweight='bold', ha='right', va='top', bbox=dict(facecolor='white', alpha=0.7))

# Zone 3: Low Lag (Noise)
plt.text(df_sep['abs_lag'].min(), df_sep['norm_dist'].mean(), "NOISE AREA\\n(No Edge)", 
         fontsize=10, color='gray', ha='left', va='center')

plt.tight_layout()
plt.show()

# Guidance Output
print("--- PLOT GUIDANCE ---")
print("Look for points in the BOTTOM-RIGHT corner.")
print("These events have High Lag (Time to react) but Low Distance (Clean correlation).")
"""

with open(NB_PATH, 'w') as f:
    nbformat.write(nb, f)

print("Updated Section 8 with enhanced guidance and annotated plot.")
