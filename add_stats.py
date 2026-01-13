import nbformat

def add_move_stats(notebook_path):
    with open(notebook_path, 'r', encoding='utf-8') as f:
        nb = nbformat.read(f, as_version=4)
    
    found = False
    for cell in nb.cells:
        if cell.cell_type == 'code' and '# --- NEW: ZOOMED VIEW' in cell.source:
            source = cell.source
            
            # Target the zoomed plot specifically
            target_marker = 'plt.title("Zoomed Directional Filter: High-Frequency Arbitrage Zone (Lags < 30 min)", fontsize=14)'
            
            if target_marker in source and '# --- NEW: MOVE DIFFERENCE STATISTICS' not in source:
                # Find the plt.show() that follows this marker
                parts = source.split(target_marker)
                if 'plt.show()' in parts[1]:
                    # The zoomed plot code is inside an 'if not df_zoom.empty:' block
                    # It has 8 spaces of indentation.
                    stats_code = "\n        # --- NEW: MOVE DIFFERENCE STATISTICS ---\n        mean_move = df_zoom['move_size'].mean()\n        sigma_move = df_zoom['move_size'].std()\n        \n        print(f\"\\n--- Move Difference Statistics (Lags <= 30 min) ---\")\n        print(f\"Mean Move Size: {mean_move:.4f}\")\n        print(f\"Sigma Move Size: {sigma_move:.4f}\")\n        print(f\"Total Events: {len(df_zoom)}\")"
                    
                    parts[1] = parts[1].replace('plt.show()', 'plt.show()' + stats_code, 1)
                    cell.source = target_marker.join(parts)
                    found = True
                    break

    if not found:
        print("Could not find the zoomed plot block to insert stats.")
        return

    with open(notebook_path, 'w', encoding='utf-8') as f:
        nbformat.write(nb, f)

if __name__ == "__main__":
    add_move_stats('eda/03_dtw_analysis.ipynb')
    print("Move difference statistics added to the notebook.")
