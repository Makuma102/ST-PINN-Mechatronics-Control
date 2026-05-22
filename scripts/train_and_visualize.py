import os
import sys
import torch
import torch.optim as optim
import matplotlib.pyplot as plt

# Add the root directory to the path so we can import the models folder
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.st_pinn import SmartActuatorLSTM, physics_informed_loss

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Initializing on: {device}")
    if torch.cuda.is_available():
        print(f"GPU Detected: {torch.cuda.get_device_name(0)}")

    # 1. Initialize Model
    model = SmartActuatorLSTM().to(device)
    
    # Optional: Compile for Blackwell/Triton acceleration if supported
    try:
        model = torch.compile(model)
    except Exception as e:
        print(f"PyTorch Compilation skipped: {e}")

    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # 2. Generate Training Data
    seq_length = 100
    inputs = torch.sin(torch.linspace(0, 10, seq_length)).view(seq_length, 1, 1).to(device)
    targets = (0.5 * inputs) + 0.1 * torch.randn_like(inputs)

    print("Generating Mechatronic Simulation Data...")
    print("Starting Physics-Informed Training...\n")

    # 3. Training Loop (with TBPTT fix)
    epochs = 5
    for epoch in range(epochs):
        h = torch.zeros(1, 1, 16).to(device)
        c = torch.zeros(1, 1, 16).to(device)
        epoch_loss = 0.0

        for i in range(seq_length):
            h, c = h.detach(), c.detach() # Sever the computational graph
            optimizer.zero_grad()
            
            pred, (h, c) = model(inputs[i:i+1], (h, c))
            loss = physics_informed_loss(pred, targets[i:i+1], inputs[i:i+1])
            
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            
        print(f"Epoch {epoch+1}/{epochs} | Average Step Loss: {(epoch_loss/seq_length):.4f}")

    # 4. Inference & Visualization
    print("\nStarting Inference on Unseen Data...")
    model.eval()
    test_seq_length = 150
    test_inputs = torch.sin(torch.linspace(10, 25, test_seq_length)).view(test_seq_length, 1, 1).to(device)
    true_targets = (0.5 * test_inputs)

    predictions = []
    with torch.no_grad():
        h = torch.zeros(1, 1, 16).to(device)
        c = torch.zeros(1, 1, 16).to(device)
        for i in range(test_seq_length):
            pred, (h, c) = model(test_inputs[i:i+1], (h, c))
            predictions.append(pred.cpu().item())

    # 5. Save the Plot
    plt.figure(figsize=(10, 5), dpi=300)
    time_axis = list(range(test_seq_length))
    plt.plot(time_axis, test_inputs.cpu().squeeze().numpy(), label='Input Control Signal (V)', color='gray', linestyle='--')
    plt.plot(time_axis, true_targets.cpu().squeeze().numpy(), label='Ideal Physical State', color='blue', linewidth=2)
    plt.plot(time_axis, predictions, label='PINN Prediction', color='red', linestyle='-.', linewidth=2)
    plt.title('Spatiotemporal PINN Tracking Performance on Smart Actuator', fontsize=14)
    plt.xlabel('Time Steps', fontsize=12)
    plt.ylabel('Amplitude', fontsize=12)
    plt.legend(loc='upper right')
    plt.grid(True, alpha=0.3)
    
    # Save to the assets folder
    os.makedirs('assets', exist_ok=True)
    plt.savefig('assets/MDPI_Figure_PINN_Results.png', bbox_inches='tight')
    print("Success! Graph saved to assets/MDPI_Figure_PINN_Results.png")

if __name__ == "__main__":
    main()