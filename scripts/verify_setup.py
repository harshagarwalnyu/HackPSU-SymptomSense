#!/usr/bin/env python3
import shutil
from pathlib import Path

def check_command(command, crucial=False):
    """Check if a command exists in the system PATH."""
    path = shutil.which(command)
    if path:
        print(f"[OK] Found '{command}' at {path}")
        return True
    else:
        if crucial:
            print(f"[ERROR] '{command}' is missing! It is required.")
        else:
            print(f"[WARNING] '{command}' is missing. Some features might not work.")
        return False

def check_file(path, crucial=False):
    """Check if a file exists."""
    p = Path(path)
    if p.exists():
        print(f"[OK] Found file '{path}'")
        return True
    else:
        if crucial:
            print(f"[ERROR] File '{path}' is missing! It is required.")
        else:
            print(f"[WARNING] File '{path}' is missing. Please check if it is needed.")
        return False

def check_dir(path, crucial=False):
    """Check if a directory exists."""
    p = Path(path)
    if p.exists() and p.is_dir():
        print(f"[OK] Found directory '{path}'")
        return True
    else:
        if crucial:
            print(f"[ERROR] Directory '{path}' is missing! It is required.")
        else:
            print(f"[WARNING] Directory '{path}' is missing.")
        return False

def check_env_vars():
    """Check if critical environment variables are set."""
    # Check if .env exists first
    env_file = Path(".env")
    if env_file.exists():
        print("[OK] Found .env file.")
        # Perform simple check (not parsing specifically)
        content = env_file.read_text()
        if "GEMINI_API_KEY" not in content:
             print("[WARNING] GEMINI_API_KEY might be missing in .env. LLM features may require it unless using local models.")
    else:
        print("[WARNING] .env file not found. Using defaults.")

def main():
    print("=== System Verification Tool ===\n")

    # 1. System Requirements
    print("--- System Requirements ---")
    check_command("docker", crucial=True)
    check_command("docker-compose", crucial=True)
    check_command("python", crucial=True) # or python3
    check_command("npm", crucial=False) # Frontend dependency
    check_command("piper", crucial=False) # TTS dependency

    # 2. Project Structure
    print("\n--- Project Structure ---")
    check_dir("backend", crucial=True)
    check_dir("frontend", crucial=True)
    check_dir("docker", crucial=True)
    check_file("docker-compose.yml", crucial=True)

    # 3. Frontend Check
    print("\n--- Frontend Check ---")
    # Determine which frontend is available
    angular_path = Path("angularJS")
    legacy_path = Path("frontend")
    
    if angular_path.exists():
        print(f"[OK] AngularJS frontend found at {angular_path}")
    else:
        print("[NOTE] AngularJS frontend folder ('angularJS') not found.")
    
    if legacy_path.exists():
        print(f"[OK] Legacy Vanilla JS frontend found at {legacy_path}")
        # Check if index.html exists
        check_file("frontend/public/index.html", crucial=True)
    else:
        print("[ERROR] Legacy frontend folder ('frontend') not found!")

    # 4. Environment Variables
    print("\n--- Environment Variables ---")
    check_env_vars()
    
    print("\n=== Verification Complete ===")

if __name__ == "__main__":
    main()
