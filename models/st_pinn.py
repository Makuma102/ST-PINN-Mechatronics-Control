import torch
import torch.nn as nn

class SmartActuatorLSTM(nn.Module):
    """
    A Spatiotemporal Physics-Informed Neural Network (ST-PINN) utilizing LSTM 
    to model history-dependent dynamics (hysteresis) in smart actuators.
    """
    def __init__(self, input_size=1, hidden_size=16, output_size=1):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x, hidden):
        """
        Forward pass preserving hidden states for sequential data.
        x shape expected: (batch, seq_len, features)
        """
        out, (h, c) = self.lstm(x, hidden)
        pred = self.fc(out)
        return pred, (h, c)

def physics_informed_loss(pred, target, voltage_input, physics_weight=0.1):
    """
    Calculates the combined data-driven MSE and physics constraint violation.
    
    Args:
        pred: The network's spatial/state prediction
        target: The true physical state
        voltage_input: The control signal driving the system
        physics_weight: Hyperparameter balancing data vs. physics loss
    """
    mse_loss = nn.MSELoss()(pred, target)
    
    # Physics Constraint: Simplified baseline assuming state proportional to voltage
    physics_violation = torch.mean(torch.abs(pred - (0.5 * voltage_input)))
    
    return mse_loss + (physics_weight * physics_violation)