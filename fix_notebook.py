import nbformat
import re

def fix_notebook(notebook_path):
    with open(notebook_path, 'r', encoding='utf-8') as f:
        nb = nbformat.read(f, as_version=4)
    
    for cell in nb.cells:
        if cell.cell_type == 'code' and '# --- NEW: ZOOMED VIEW' in cell.source:
            source = cell.source
            
            # 1. Remove all existing stats blocks to start clean
            source = re.sub(r'\n\s+# --- NEW: MOVE DIFFERENCE STATISTICS ---.*?\)\n', '\n', source, flags=re.DOTALL)
            
            # 2. Re-insert the stats block ONLY after the zoomed plot plt.show()
            # The zoomed plt.show() is preceded by plt.tight_layout()
            zoomed_marker = 'plt.tight_layout()\n        plt.show()'
            
            stats_code = """
        # --- NEW: MOVE DIFFERENCE STATISTICS ---
        mean_move = df_zoom['move_size'].mean()
        sigma_move = df_zoom['move_size'].std()
        
        print(f"\\n--- Move Difference Statistics (Lags <= 30 min) ---")
        print(f"Mean Move Size: {mean_move:.4f}")
        print(f"Sigma Move Size: {sigma_move:.4f}")
        print(f"Total Events: {len(df_zoom)}")"""
            
            if zoomed_marker in source:
                new_source = source.replace(zoomed_marker, zoomed_marker + stats_code)
                cell.source = new_source
                print("Stats block inserted correctly.")
            else:
                print("Could not find the zoomed plot marker.")
            break

    with open(notebook_path, 'w', encoding='utf-8') as f:
        nbformat.write(nb, f)

if __name__ == "__main__":
    fix_notebook('eda/03_dtw_analysis.ipynb')
