# test_env.py
from environment import ORANAerialEnv
import config as cfg

env = ORANAerialEnv()
initial_drones = env.reset()

# Evaluate baseline state performance
_, _, initial_capacity, _ = env.step(initial_drones)

print("--- Multi-File Architecture Test Passed! ---")
print(f"Initial Random Network Throughput: {initial_capacity / 1e6:.2f} Mbps")
print(f"Current Environment Set to Parameters: {cfg.ENV_PARAMS}")