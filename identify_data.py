
import os
import json

root = '/Users/danielfisher/repositories/fx_graph_gnn/data_store/unzipped'
for d in os.listdir(root):
    path = os.path.join(root, d)
    meta = os.path.join(path, 'metadata.json')
    if os.path.isdir(path) and os.path.exists(meta):
        try:
            with open(meta) as f:
                data = json.load(f)
                print(f"{d}: {data.get('query', {}).get('symbols', 'Unknown')}")
        except Exception as e:
            print(f"{d}: Error {e}")
