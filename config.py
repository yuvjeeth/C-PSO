# config.py
import numpy as np

# ==============================================================================
# 1. PHYSICAL ENVIROMENT BOUNDARIES (Continuous Meters)
# ==============================================================================
X_MAX = 1000.0
Y_MAX = 1000.0
Z_MIN = 50.0    # Minimum safe flight altitude
Z_MAX = 150.0   # Maximum legal flight altitude

# ==============================================================================
# 2. SYSTEM ARCHITECTURE & SCALE
# ==============================================================================
NUM_DRONES = 4
NUM_USERS = 30

# External O-RAN Ground Station Hub Position (Outside search bounds)
GROUND_STATION = np.array([-200.0, 500.0, 0.0]) 

# Hard Operational Constraints
D_MAX = 1500.0   # Max midhaul range back to Ground Hub (meters)
D_SAFE = 15.0    # Collision avoidance buffer between drones (meters)

# ==============================================================================
# 3. SDR & TRANSMITTER HARDWARE PARAMETERS (Tunable Variables)
# ==============================================================================
F_C = 2.5e9      # Carrier Frequency (2.5 GHz Sub-6 Cellular Band)
B = 20e6         # Channel Bandwidth allocated per drone (20 MHz)
P_TX_DBM = 43.0  # Transmit Power of Drone payload (43 dBm = 20 Watts)
NOISE_FLOOR_DBM = -174.0 # Thermal noise density (dBm/Hz)

# Calculate total noise power background in Watts (sigma^2)
NOISE_POWER_WATTS = 10**(((NOISE_FLOOR_DBM + 10 * np.log10(B)) - 30) / 10)

# ==============================================================================
# 4. 3GPP AIR-TO-GROUND PROPAGATION PARAMETERS (Comment/Uncomment to change)
# ==============================================================================
# Environment Configuration: [a, b, eta_LoS, eta_NLoS]
# a, b: Sigmoid curvature parameters for LoS probability
# eta_LoS, eta_NLoS: Additional environmental loss factors (dB) for LoS/NLoS paths

# --- OPTION A: DENSE URBAN (Skyscrapers, heavy blocking) ---
#ENV_PARAMS = {'a': 12.08, 'b': 0.11, 'eta_LoS': 1.6, 'eta_NLoS': 23.0}

# --- OPTION B: URBAN / SUBURBAN (Low-rise buildings, open air) ---
ENV_PARAMS = {'a': 9.61, 'b': 0.16, 'eta_LoS': 1.0, 'eta_NLoS': 20.0}