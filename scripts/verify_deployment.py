
import requests
import time
import sys
import json

BASE_URL = "http://localhost:8000"

def log(msg, success=True):
    icon = "✅" if success else "❌"
    print(f"{icon} {msg}")

def check_health():
    try:
        response = requests.get(f"{BASE_URL}/health")
        if response.status_code == 200:
            log("Health endpoint is UP")
            return True
        else:
            log(f"Health endpoint failed: {response.status_code}", False)
            return False
    except Exception as e:
        log(f"Health endpoint connection refused: {e}", False)
        return False

def check_qdrant_connection():
    # probing via a custom endpoint if exists, or inferring from logs/health
    # specific project might not have a direct qdrant check endpoint exposed, 
    # but /health usually covers DB checks.
    # We will assume check_health covers it, or try a search if possible.
    pass

def check_inference():
    # Test a simple RAG or Reasoning query
    payload = {
        "text_query": "What are the symptoms of flu?",
        "task_types": ["general_chat"] 
    }
    try:
        # Using the process_input endpoint as seen in main.py
        response = requests.post(f"{BASE_URL}/api/process_input", json=payload)
        if response.status_code == 200:
            data = response.json()
            if "final_answer" in data:
                log("Inference (Reasoning) working")
                # Optional: check if answer is substantial
                if len(data["final_answer"]) > 10:
                    log(f"Response content valid: {data['final_answer'][:50]}...")
            else:
                log("Inference response missing 'final_answer'", False)
        else:
            log(f"Inference endpoint failed: {response.status_code} - {response.text}", False)
    except Exception as e:
        log(f"Inference failed via API: {e}", False)

def main():
    print("Starting Deep Verification...")
    if not check_health():
        sys.exit(1)
    
    check_inference()
    
    print("\nVerification Complete.")

if __name__ == "__main__":
    main()
