import nbformat

def update_threshold(notebook_path, old_threshold, new_threshold):
    with open(notebook_path, 'r', encoding='utf-8') as f:
        nb = nbformat.read(f, as_version=4)
    
    for cell in nb.cells:
        if cell.cell_type == 'code':
            cell.source = cell.source.replace(str(old_threshold), str(new_threshold))
        elif cell.cell_type == 'markdown':
            cell.source = cell.source.replace(f"{old_threshold} Sigma", f"{new_threshold} Sigma")
            cell.source = cell.source.replace(f"Threshold: {old_threshold}", f"Threshold: {new_threshold}")

    with open(notebook_path, 'w', encoding='utf-8') as f:
        nbformat.write(nb, f)

if __name__ == "__main__":
    update_threshold('/Users/danielfisher/repositories/goldrush/eda/03_dtw_analysis.ipynb', 1.0, 0.5)
    print("Threshold updated from 1.0 to 0.5 in eda/03_dtw_analysis.ipynb")
