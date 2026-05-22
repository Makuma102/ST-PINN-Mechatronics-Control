import os
import sys
import time
import torch

# Add the root directory to the path so we can import the models folder
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.st_pinn import SmartActuatorLSTM

def run_benchmark(target_model, name, inputs, device, iterations=100):
    h = torch.zeros(1, 1, 16).to(device)
    c = torch.zeros(1, 1, 16).to(device)

    # Warmup
    for _ in range(10):
        with torch.no_grad():
            _, _ = target_model(inputs[0:1], (h, c))
            
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        
    start_time = time.time()
    
    for _ in range(iterations):
        with torch.no_grad():
            for i in range(inputs.shape[0]):
                _, _ = target_model(inputs[i:i+1], (h, c))
                
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        
    end_time = time.time()
    avg_time_ms = ((end_time - start_time) / iterations) * 1000
    print(f"⏱️ {name} Latency (200 steps): {avg_time_ms:.2f} ms")

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔧 Benchmarking on: {device}")

    model = SmartActuatorLSTM().to(device)
    model.eval()

    inputs = torch.randn(200, 1, 1).to(device)

    print("\nRunning Standard Execution...")
    run_benchmark(model, "Standard PyTorch", inputs, device)

    try:
        print("\nRunning Triton JIT Compiled Execution...")
        compiled_model = torch.compile(model)
        run_benchmark(compiled_model, "Triton Compiled", inputs, device)
    except Exception as e:
        print(f"Compilation not supported on this setup: {e}")

if __name__ == "__main__":
    main()