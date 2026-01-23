#!/usr/bin/env python3
"""
CLI entrypoint for Trade Management Service.
"""
import sys
import os
import uvicorn

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

if __name__ == "__main__":
    uvicorn.run(
        "src.tms.service:app",
        host="0.0.0.0",
        port=8001,
        reload=True
    )
