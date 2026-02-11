
import sys
import os
import time

# Add backend to path
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "backend"))

try:
    from app.observability import setup_tracing, logger
except ImportError as e:
    print(f"ImportError: {e}")
    sys.exit(1)

def main():
    print("Testing Observability Setup...")
    try:
        setup_tracing()
        print("setup_tracing() called successfully.")
        
        # Log something to verify
        logger.info("verification_script_run", status="success")
        print("Log message sent.")
        
        # Give Phoenix a moment if it launched a background process
        time.sleep(2)
        print("Observability verification complete.")
        
    except Exception as e:
        print(f"Observability setup failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
