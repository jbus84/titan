import subprocess
import time
import sys
import os

def main():
    print("🚀 Starting Titan Services...")
    
    # 1. Start Prediction API (Port 8000)
    print("Starting Prediction API (Port 8000)...")
    api_process = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"],
        env=os.environ.copy()
    )
    
    # 2. Start TMS (Port 8001)
    print("Starting Trade Management Service (Port 8001)...")
    tms_process = subprocess.Popen(
        [sys.executable, "scripts/start_tms.py"],
        env=os.environ.copy()
    )
    
    print("\n✅ Services Running!")
    print("   - Prediction API: http://localhost:8000")
    print("   - TMS:            http://localhost:8001")
    print("\nPress Ctrl+C to stop both services.")
    
    try:
        while True:
            time.sleep(1)
            # Check if processes are alive
            if api_process.poll() is not None:
                print("❌ Prediction API died!")
                tms_process.terminate()
                break
            if tms_process.poll() is not None:
                print("❌ TMS died!")
                api_process.terminate()
                break
    except KeyboardInterrupt:
        print("\nStopping services...")
    finally:
        api_process.terminate()
        tms_process.terminate()
        api_process.wait()
        tms_process.wait()
        print("Services stopped.")

if __name__ == "__main__":
    main()
