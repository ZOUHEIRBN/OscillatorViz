import torch

from trainable.oscillator import TrainableOscillator
from trainable.system import TrainableSystem
from system import System
from simulator import Simulator

if __name__ == '__main__':

    system = TrainableSystem([
        TrainableOscillator(m=1, L=1,  c=.1, omega=-.1, color="red"),
        TrainableOscillator(m=1, L=.8, c=1,  omega=.1,  color="green"),
        TrainableOscillator(m=1, L=.4, c=1,  omega=-2.1, color="purple"),
        TrainableOscillator(m=2, L=3,  c=2,  omega=3.1, color="magenta"),
    ], K=.1, C=.1)

    N = 1000
    dt = .02

    t = torch.arange(N, dtype=torch.float64) * dt

    # Forward pass
    x, y = system(t)

    # Dummy objective for testing
    loss = x.var() + y.var()

    # Backpropagation
    loss.backward()

    print(f"X shape: {x.shape}, Y shape: {y.shape}, Loss: {loss}")

    # # Inspect parameters and gradients
    # for name, p in system.named_parameters():
    #     print(f"{name:25} Value: {p.item():9.4f}  Grad: {p.grad}")

    # Convert back to a standard system for visualization
    simulator = Simulator(
        System.load(system.export()),
        N=N, dt=dt
    )

    simulator.run()