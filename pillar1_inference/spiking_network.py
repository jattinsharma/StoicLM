"""
StoicLM — Spiking Neural Emulation (SNN) ⚡
============================================
Traditional Neural Networks process static matrices of floating-point numbers.
Biological brains process temporal, asynchronous electrical "spikes".

This module implements a Leaky Integrate-and-Fire (LIF) Spiking Neural Network.
Instead of a continuous output (like 0.85), a neuron outputs a 1 (spike) only 
when its membrane potential crosses a threshold. The timing of the spike carries 
the information.

This gives the AI a native perception of temporal causality, rhythm, and flow.
"""

from typing import Any


class SpikingNetwork:
    def __init__(self, input_size: int = 64, hidden_size: int = 128):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.is_initialized = False

        try:
            import torch
            import torch.nn as nn
            self.torch = torch
            self.nn = nn

            class LIFNeuron(nn.Module):
                """Leaky Integrate-and-Fire Neuron Layer."""
                def __init__(self, size: int, threshold: float = 1.0, decay: float = 0.9):
                    super().__init__()
                    self.size = size
                    self.threshold = threshold
                    self.decay = decay
                    # Membrane potential
                    self.v = torch.zeros(1, size)

                def forward(self, x):
                    # 1. Integrate: Add incoming current to membrane potential
                    self.v = (self.v * self.decay) + x
                    
                    # 2. Fire: Check if potential crossed threshold
                    spike = (self.v >= self.threshold).float()
                    
                    # 3. Reset: If fired, reset membrane potential (soft reset)
                    self.v = self.v - (spike * self.threshold)
                    
                    return spike

                def reset_state(self):
                    self.v = torch.zeros(1, self.size)

            class SimpleSNN(nn.Module):
                def __init__(self, input_size, hidden_size):
                    super().__init__()
                    self.fc1 = nn.Linear(input_size, hidden_size)
                    self.lif1 = LIFNeuron(hidden_size)
                    self.fc2 = nn.Linear(hidden_size, input_size)
                    self.lif2 = LIFNeuron(input_size)

                def forward(self, x_seq):
                    # x_seq shape: (time_steps, batch, features)
                    spikes_out = []
                    
                    for t in range(x_seq.size(0)):
                        x_t = x_seq[t]
                        
                        # Forward pass through layers
                        current1 = self.fc1(x_t)
                        spike1 = self.lif1(current1)
                        
                        current2 = self.fc2(spike1)
                        spike2 = self.lif2(current2)
                        
                        spikes_out.append(spike2)
                        
                    return torch.stack(spikes_out)

                def reset_state(self):
                    self.lif1.reset_state()
                    self.lif2.reset_state()

            self.snn = SimpleSNN(input_size, hidden_size)
            self.is_initialized = True
            print(f"[SpikingNet] SNN initialized with {hidden_size} LIF neurons.")

        except ImportError:
            print("[SpikingNet] PyTorch is required. Run: pip install torch")

    def emulate_brain_waves(self, time_steps: int = 100) -> Any:
        """
        Runs the SNN over a sequence of time steps to observe emergent spike patterns.
        """
        if not self.is_initialized:
            print("[SpikingNet] Emulation failed: PyTorch not available.")
            return None

        print(f"\n[SpikingNet] Emulating biological temporal dynamics over {time_steps}ms...")
        
        # Reset neuron states
        self.snn.reset_state()
        
        # Generate a random sensory input stream (e.g. audio wave or temporal event stream)
        input_stream = self.torch.randn(time_steps, 1, self.input_size)
        
        # Run through the SNN
        with self.torch.no_grad():
            output_spikes = self.snn(input_stream)
            
        # Analyze spike train
        total_spikes = output_spikes.sum().item()
        spike_rate = total_spikes / (time_steps * self.input_size)
        
        print(f"[SpikingNet] Emulation complete.")
        print(f"  - Total Spikes Fired: {total_spikes}")
        print(f"  - Network Activity Rate: {spike_rate * 100:.2f}%")
        
        if spike_rate > 0.5:
            print("  - State: Hyperexcited (Seizure-like activity)")
        elif spike_rate > 0.1:
            print("  - State: Active processing (Beta/Gamma waves)")
        else:
            print("  - State: Resting / sparse coding (Alpha/Theta waves)")
            
        return output_spikes
