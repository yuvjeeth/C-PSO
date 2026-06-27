# environment.py
import numpy as np
import config as cfg
import physics_engine as eng

class ORANAerialEnv:
    def __init__(self, randomize_users=True):
        """
        Initializes the Digital Twin Environment.
        If randomize_users is True, every instantiation generates a new disaster layout.
        """
        if not randomize_users:
            np.random.seed(42) # Keeps it fixed for debugging if needed
            
        # Generate continuous random positions for the 30 emergency users
        user_x = np.random.uniform(100.0, 900.0, cfg.NUM_USERS)
        user_y = np.random.uniform(100.0, 900.0, cfg.NUM_USERS)
        user_z = np.zeros(cfg.NUM_USERS)
        self.user_positions = np.stack((user_x, user_y, user_z), axis=1)
        
        # Reset drones to random starting coordinates
        self.reset()
        
    def reset(self):
        """Resets the drone positions to baseline conditions."""
        drone_x = np.random.uniform(200.0, 800.0, cfg.NUM_DRONES)
        drone_y = np.random.uniform(200.0, 800.0, cfg.NUM_DRONES)
        drone_z = np.random.uniform(cfg.Z_MIN, cfg.Z_MAX, cfg.NUM_DRONES)
        self.drone_positions = np.stack((drone_x, drone_y, drone_z), axis=1)
        return self.drone_positions

    def get_constraints_penalty(self, positions):
        """Calculates architectural penalty constraints for the PI-DDPG agent."""
        penalty = 0.0
        
        # Penalty 1: Altitude boundaries violation
        for m in range(cfg.NUM_DRONES):
            z = positions[m, 2]
            if z < cfg.Z_MIN: penalty += (cfg.Z_MIN - z) * 100
            if z > cfg.Z_MAX: penalty += (z - cfg.Z_MAX) * 100
            
        # Penalty 2: Distance to External Ground Station Hub (Midhaul constraint)
        diff_hub = positions - cfg.GROUND_STATION
        dist_to_hub = np.sqrt(np.sum(diff_hub**2, axis=1))
        for d in dist_to_hub:
            if d > cfg.D_MAX:
                penalty += (d - cfg.D_MAX) * 50  # Heavy structural penalty
                
        # Penalty 3: Inter-UAV Collision Avoidance Check
        # Generate distance matrix among drones themselves
        diff_drones = positions[:, np.newaxis, :] - positions
        dist_drones = np.sqrt(np.sum(diff_drones**2, axis=2))
        # Loop over upper triangle of matrix to avoid self-comparison
        for i in range(cfg.NUM_DRONES):
            for j in range(i + 1, cfg.NUM_DRONES):
                if dist_drones[i, j] < cfg.D_SAFE:
                    penalty += (cfg.D_SAFE - dist_drones[i, j]) * 200
                    
        return penalty

    def step(self, new_positions):
        """
        Moves the drones to new continuous positions, updates the state,
        and returns performance rewards.
        """
        # Enforce hard physics bounds clipping for safety in simulation environment
        self.drone_positions = np.clip(new_positions, [0, 0, cfg.Z_MIN], [cfg.X_MAX, cfg.Y_MAX, cfg.Z_MAX])
        
        # Compute wireless performance metrics
        capacity, alpha, rsrp = eng.compute_shannon_capacity(self.drone_positions, self.user_positions)
        
        # Compute structural physics-informed penalties
        penalty = self.get_constraints_penalty(self.drone_positions)
        
        # Package the specialized Physics-Informed Reward for our PI-DDPG baby!
        # Scaling capacity down to clean manageable ranges for stable AI gradients
        reward = (capacity / 1e6) - penalty 
        
        return self.drone_positions, reward, capacity, alpha