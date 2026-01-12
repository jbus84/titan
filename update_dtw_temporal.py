
import nbformat

NB_PATH = "eda/03_dtw_analysis.ipynb"

with open(NB_PATH, 'r') as f:
    nb = nbformat.read(f, as_version=4)

cells_to_add = [
    # Section 8: Temporal vs Price Dislocation
    nbformat.v4.new_markdown_cell("# 8. Separating Temporal vs Price Dislocation\nCan we distinguish between 'Pure Lag' (latency arb) and 'Complex Dislocation' (liquidity break)?\n\n- **Path Deviation (Lag):** Measures how much time-warping was needed (Index Shift).\n- **Residual Distance (Shape):** Measures the cost *after* optimal warping. High distance means shapes don't match even with warping."),
    
    nbformat.v4.new_code_cell("""
# 8.1 Compute Lag vs Distance for Events
event_separation = []

for ev in events:
    start_idx = ev[0]
    end_idx = ev[-1]
    
    s_seg = spot_z[start_idx : end_idx+1]
    f_seg = fut_z[start_idx : end_idx+1]
    
    if len(s_seg) < 10: continue

    try:
        # Calculate Deviation (Lag)
        res = dtw.dtw(s_seg, f_seg, keep_internals=True)
        diff = res.index2 - res.index1
        avg_lag = np.mean(diff)
        
        # Calculate Normalized Distance (Shape Mismatch per step)
        norm_dist = res.distance / len(s_seg)
        
        event_separation.append({
            "avg_lag": avg_lag,
            "abs_lag": abs(avg_lag),
            "norm_dist": norm_dist,
            "duration": len(s_seg)
        })
    except:
        pass

df_sep = pd.DataFrame(event_separation)

# 8.2 Visualize Separation
plt.figure(figsize=(10, 6))
plt.scatter(df_sep['abs_lag'], df_sep['norm_dist'], c=df_sep['duration'], cmap='viridis', s=100, alpha=0.8, edgecolors='black')
plt.colorbar(label='Duration (steps)')
plt.title("Temporal Lag vs. Price Shape Mismatch")
plt.xlabel("Absolute Temporal Lag (Path Deviation)")
plt.ylabel("Residual DTW Distance (Shape Mismatch)")
plt.grid(True, linestyle='--', alpha=0.5)

# Add Quadrant Annotations
plt.axvline(df_sep['abs_lag'].median(), color='red', linestyle=':', alpha=0.5)
plt.axhline(df_sep['norm_dist'].median(), color='red', linestyle=':', alpha=0.5)

plt.text(df_sep['abs_lag'].max()*0.8, df_sep['norm_dist'].min(), "Pure Latency (Lag Arb)", fontsize=10, color='green')
plt.text(df_sep['abs_lag'].min(), df_sep['norm_dist'].max()*0.9, "Liquidity Break (Shape Mismatch)", fontsize=10, color='red')

plt.show()

# Correlation
corr = df_sep['abs_lag'].corr(df_sep['norm_dist'])
print(f"Correlation between Lag and Shape Mismatch: {corr:.2f}")

if corr < 0.5:
    print("Finding: Lag and Shape Mismatch are separable dimensions. We can filter for pure lag events.")
else:
    print("Finding: Lag and Shape Mismatch are highly correlated.")
""")
]

nb.cells.extend(cells_to_add)

with open(NB_PATH, 'w') as f:
    nbformat.write(nb, f)

print("Consolidated Section 8 (Temporal Separation) into notebook.")
