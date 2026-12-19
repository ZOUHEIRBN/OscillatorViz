import torch

from trainable.embedded import EmbeddingOscillator
from simulator import Simulator

if __name__ == '__main__':

    N = 1000
    dt = .02

    model = EmbeddingOscillator(vocab_size=8000)

    ids = torch.tensor([12, 45, 78, 12])

    t = torch.arange(N, dtype=torch.float64) * dt

    # Forward pass
    theta = model(ids, t)

    print("Output shape:", theta.shape)

    # Test backpropagation
    loss = theta.var()
    loss.backward()

    # Inspect gradients
    for i in [12, 45, 78, 999]:
        print(f"Oscillator {i}: {model.L.weight.grad[i]}")

    # Retrieve the system for visualization
    system = model.get_system(ids, palette="tab10")


    deltas = system.deltas(t)
    angles = system.angles(t)

    torch.testing.assert_close(deltas[0], deltas[3])

    torch.testing.assert_close(
        angles,
        torch.cumsum(deltas, dim=0)
    )

    print("Relative oscillator tests passed!")

    simulator = Simulator(system, N=N, dt=dt)
    simulator.run()