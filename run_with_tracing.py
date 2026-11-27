"""
Script to run the SpectraGuard API with request tracing enabled.

This starts the FastAPI server with the flow visualization dashboard.
"""

import uvicorn
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

if __name__ == "__main__":
    print("=" * 60)
    print("🛡️ SpectraGuard API with Flow Visualization")
    print("=" * 60)
    print("\n📊 Dashboard: http://localhost:8000/api/v1/flow/dashboard")
    print("🔌 WebSocket: ws://localhost:8000/api/v1/flow/ws/traces")
    print("📡 API Docs: http://localhost:8000/docs")
    print("🔍 Health: http://localhost:8000/health")
    print("\n" + "=" * 60)
    print("Send requests to /api/v1/analyze to see the flow!")
    print("=" * 60 + "\n")

    uvicorn.run(
        "backend.app.main_traced:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info",
    )
