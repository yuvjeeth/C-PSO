# physics_engine.py
import numpy as np
import config as cfg

def get_distance_matrix(matrix_p, user_positions):
    """Computes Euclidean 3D distance matrix between Drones and Users."""
    diff = matrix_p[:, np.newaxis, :] - user_positions
    return np.sqrt(np.sum(diff**2, axis=2))

def compute_shannon_capacity(matrix_p, user_positions):
    """
    Applies 3GPP A2G channel model and calculates the real-time capacity.
    Follows our exact mathematical formulation.
    """
    num_drones = matrix_p.shape[0]
    num_users = user_positions.shape[0]
    
    # 1. Calculate horizontal and vertical distances
    d_3d = get_distance_matrix(matrix_p, user_positions)
    # Extract horizontal vectors (X and Y only)
    diff_2d = matrix_p[:, np.newaxis, :2] - user_positions[:, :2]
    d_2d = np.sqrt(np.sum(diff_2d**2, axis=2))
    
    # Avoid division by zero if drone is directly over user head
    d_2d = np.where(d_2d == 0, 1e-5, d_2d) 
    
    # 2. Calculate Elevation Angles (theta) in degrees
    # theta = arctan(z / d_2d)
    drone_heights = matrix_p[:, 2].reshape(-1, 1) # Extract Z coordinates
    theta = np.degrees(np.arctan(drone_heights / d_2d))
    
    # 3. Calculate Probabilities of Line-of-Sight (P_LoS) using 3GPP Sigmoid curve
    a = cfg.ENV_PARAMS['a']
    b = cfg.ENV_PARAMS['b']
    p_los = 1.0 / (1.0 + a * np.exp(-b * (theta - a)))
    p_nlos = 1.0 - p_los
    
    # 4. Calculate Free Space Path Loss (FSPL) in dB
    # FSPL = 20*log10(d_3d) + 20*log10(4*pi*f/c)
    c_light = 3e8
    fspl = 20 * np.log10(d_3d) + 20 * np.log10((4 * np.pi * cfg.F_C) / c_light)
    
    # 5. Total Path Loss Matrix (PL_m_k)
    pl_los = fspl + cfg.ENV_PARAMS['eta_LoS']
    pl_nlos = fspl + cfg.ENV_PARAMS['eta_NLoS']
    pl_matrix = p_los * pl_los + p_nlos * pl_nlos
    
    # 6. Received Power (RSRP) in dBm and convert back to linear Watts
    rsrp_dbm = cfg.P_TX_DBM - pl_matrix
    rsrp_watts = 10**((rsrp_dbm - 30) / 10)
    
    # 7. User Association Matrix (alpha_m_k) - Hard Switching Rule
    # Find which drone gives the maximum RSRP for each user
    best_drone_indices = np.argmax(rsrp_watts, axis=0)
    
    alpha = np.zeros((num_drones, num_users))
    for k in range(num_users):
        alpha[best_drone_indices[k], k] = 1.0
        
    # 8. Calculate Signal-to-Noise Ratio (SNR) and Shannon Capacity
    snr = rsrp_watts / cfg.NOISE_POWER_WATTS
    capacity_matrix = cfg.B * np.log2(1.0 + snr)
    
    # Apply the binary association filter (Wipes out unassociated links to 0)
    associated_capacity = alpha * capacity_matrix
    
    # Sum up all columns to get total capacity achieved across the user field
    total_network_capacity = np.sum(associated_capacity)
    
    return total_network_capacity, alpha, rsrp_dbm