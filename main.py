from oscillator import Oscillator
from system import System
from simulator import Simulator

if __name__ == '__main__':
    system = System([
        Oscillator(m=1, L=1,  c=.1, omega=-.1, color="red"),
        Oscillator(m=1, L=.8, c=1,  omega=.1,  color="green"),
        Oscillator(m=1, L=.4, c=1,  omega=-2.1, color="purple"),
        Oscillator(m=10, L=1, c=2,  omega=3.1, color="magenta"),
    ], K=.1, C=.1)

    simulator = Simulator(system, N=1000, dt=.02)
    simulator.run()