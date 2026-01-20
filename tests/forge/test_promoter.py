import pytest
import os
import json
import shutil
from src.forge.promote import TitanPromoter

def test_promote_logic(tmp_path):
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    
    promoter = TitanPromoter(model_dir=str(model_dir))
    
    # 1. Setup Fake Prod and Candidate
    (model_dir / "prod_buy.joblib").write_text("old_buy")
    (model_dir / "prod_sell.joblib").write_text("old_sell")
    
    cand_dir = model_dir / "candidates"
    cand_dir.mkdir()
    (cand_dir / "new_buy.joblib").write_text("new_buy")
    (cand_dir / "new_sell.joblib").write_text("new_sell")
    
    meta = {
        "run_id": "test_123",
        "buy_path": str(cand_dir / "new_buy.joblib"),
        "sell_path": str(cand_dir / "new_sell.joblib")
    }
    meta_path = cand_dir / "meta.json"
    with open(meta_path, 'w') as f: json.dump(meta, f)
    
    # 2. Run Promote
    promoter.promote(str(meta_path))
    
    # 3. Verify
    # New content in prod locations
    assert (model_dir / "prod_buy.joblib").read_text() == "new_buy"
    assert (model_dir / "prod_sell.joblib").read_text() == "new_sell"
    
    # Archive created
    archive_dir = model_dir / "archive"
    assert archive_dir.exists()
    subdirs = list(archive_dir.iterdir())
    assert len(subdirs) == 1
    assert (subdirs[0] / "prod_buy.joblib").read_text() == "old_buy"
    
    # Manifest updated
    manifest = json.loads((model_dir / "manifest.json").read_text())
    assert len(manifest) == 1
    assert manifest[0]['candidate_id'] == "test_123"
