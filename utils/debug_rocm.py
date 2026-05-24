import torch
import sys
import subprocess

def check_rocm():
    print(f"Python version: {sys.version}")
    print(f"PyTorch version: {torch.__version__}")
    print(f"Is CUDA (ROCm) available? {torch.cuda.is_available()}")
    
    if torch.cuda.is_available():
        print(f"Device count: {torch.cuda.device_count()}")
        print(f"Current device: {torch.cuda.current_device()}")
        print(f"Device name: {torch.cuda.get_device_name(0)}")
    else:
        print("\n--- Diagnostic Details ---")
        try:
            # Check for ROCm installation
            result = subprocess.run(['rocminfo'], capture_output=True, text=True)
            if "gfx1101" in result.stdout:
                print("[+] Hardware (gfx1101) detected by rocminfo.")
            else:
                print("[!] Hardware (gfx1101) NOT detected by rocminfo.")
                if result.stderr:
                    print(f"rocminfo error: {result.stderr}")
        except FileNotFoundError:
            print("[!] 'rocminfo' command not found. Is ROCm installed?")

        # Check for groups
        try:
            result = subprocess.run(['groups'], capture_output=True, text=True)
            groups = result.stdout.strip().split()
            for group in ['render', 'video']:
                if group in groups:
                    print(f"[+] User is in '{group}' group.")
                else:
                    print(f"[!] User is NOT in '{group}' group. Run: sudo usermod -aG {group} $USER")
        except Exception as e:
            print(f"Could not check groups: {e}")

if __name__ == "__main__":
    check_rocm()
