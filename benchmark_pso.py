# benchmark_pso.py
import numpy as np
import matplotlib.pyplot as plt
import config as cfg
import physics_engine as eng
from environment import ORANAerialEnv

# ==============================================================================
# 1. PSO HYPERPARAMETERS (Easily Adjustable)
# ==============================================================================
SWARM_SIZE = 50        # Number of virtual candidate drone fleets
MAX_ITERATIONS = 100    # Number of optimization evolutionary steps

# PSO Inertia and Acceleration Coefficients
W = 0.5    # Inertia weight (controls exploration vs. exploitation momentum)
C1 = 1.5   # Cognitive coefficient (pull toward personal best)
C2 = 1.5   # Social coefficient (pull toward global swarm best)

# ==============================================================================
# 2. INITIALIZE DIGITAL TWIN & SWARM STATE
# ==============================================================================
# Instantiate our environment with fresh randomization enabled
env = ORANAerialEnv(randomize_users=True)
user_positions = env.user_positions

# Evaluate the initial random baseline throughput for THIS specific user layout
initial_drones = env.reset()
_, _, initial_capacity, _ = env.step(initial_drones)

# Particle Swarm Matrices
# Each particle represents a full 3D layout of ALL 4 drones simultaneously (Shape: 4 x 3)
X = np.zeros((SWARM_SIZE, cfg.NUM_DRONES, 3))  # Positions
V = np.random.uniform(-10.0, 10.0, (SWARM_SIZE, cfg.NUM_DRONES, 3)) # Velocities

# Initialize particle positions randomly within safe operational boundaries
for i in range(SWARM_SIZE):
    X[i, :, 0] = np.random.uniform(0.0, cfg.X_MAX, cfg.NUM_DRONES)      # X coordinates
    X[i, :, 1] = np.random.uniform(0.0, cfg.Y_MAX, cfg.NUM_DRONES)      # Y coordinates
    X[i, :, 2] = np.random.uniform(cfg.Z_MIN, cfg.Z_MAX, cfg.NUM_DRONES) # Z coordinates

# Tracking Personal and Swarm Bests
pbest = np.copy(X)
pbest_scores = np.zeros(SWARM_SIZE) - np.inf

gbest = np.zeros((cfg.NUM_DRONES, 3))
gbest_score = -np.inf
gbest_alpha = np.zeros((cfg.NUM_DRONES, cfg.NUM_USERS))

# Array to log convergence curve over time for your paper
convergence_history = []

# ==============================================================================
# 3. SET UP REAL-TIME VISUALIZATION WINDOW
# ==============================================================================
plt.ion() # Turn on interactive plotting mode
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 7))

print("--- Starting C-PSO Optimization Baseline Loop ---")

# ==============================================================================
# 4. OPTIMIZATION LOOP
# ==============================================================================
for it in range(MAX_ITERATIONS):
    
    # Step A: Evaluate Fitness for each particle
    for i in range(SWARM_SIZE):
        # Calculate pure capacity and association matrices
        capacity, alpha, _ = eng.compute_shannon_capacity(X[i], user_positions)
        
        # Pull structural penalties from our environment to keep PSO solutions legal
        penalty = env.get_constraints_penalty(X[i])
        
        # Fitness Function = Capacity minus structural violation penalties
        fitness = capacity - (penalty * 1e6) 
        
        # Update Personal Best
        if fitness > pbest_scores[i]:
            pbest_scores[i] = fitness
            pbest[i] = np.copy(X[i])
            
        # Update Global Swarm Best
        if fitness > gbest_score:
            gbest_score = fitness
            gbest = np.copy(X[i])
            gbest_alpha = np.copy(alpha)
            
    # Track raw achievable capacity for our performance logging
    current_best_capacity, _, _ = eng.compute_shannon_capacity(gbest, user_positions)
    convergence_history.append(current_best_capacity / 1e6) # Log in Mbps
    
    # Step B: Update Swarm Velocities and Positions
    r1 = np.random.rand(SWARM_SIZE, cfg.NUM_DRONES, 1)
    r2 = np.random.rand(SWARM_SIZE, cfg.NUM_DRONES, 1)
    
    V = W * V + C1 * r1 * (pbest - X) + C2 * r2 * (gbest - X)
    X = X + V
    
    # Step C: Enforce Physical Boundaries (Hard Boundary Clipping)
    X[:, :, 0] = np.clip(X[:, :, 0], 0.0, cfg.X_MAX)
    X[:, :, 1] = np.clip(X[:, :, 1], 0.0, cfg.Y_MAX)
    X[:, :, 2] = np.clip(X[:, :, 2], cfg.Z_MIN, cfg.Z_MAX)
    
    # ==========================================================================
    # VISUALIZATION UPDATE (Top-Down 2D View + Convergence Chart)
    # ==========================================================================
    ax1.clear()
    ax2.clear()
    
    # Plot Subplot 1: The Tactical Digital Twin Layout
    # 1. Draw Ground Station Hub (Outside search bounds)
    ax1.scatter(cfg.GROUND_STATION[0], cfg.GROUND_STATION[1], color='red', marker='^', s=200, label='External Hub')
    # 2. Draw Emergency Ground Users
    ax1.scatter(user_positions[:, 0], user_positions[:, 1], color='deepskyblue', edgecolors='black', s=50, label='Disaster Victims')
    # 3. Draw Drones at their Global Best Positions
    ax1.scatter(gbest[:, 0], gbest[:, 1], color='limegreen', marker='s', s=120, edgecolors='black', label='O-RAN UAVs')
    
    # Annotate Drones with their current flight altitude (Z coordinate)
    for m in range(cfg.NUM_DRONES):
        ax1.text(gbest[m, 0] + 15, gbest[m, 1] + 15, f"Alt: {gbest[m, 2]:.1f}m", color='darkgreen', fontweight='bold')
        # Optional: Draw faint line to Ground Station to visualize midhaul
        ax1.plot([gbest[m, 0], cfg.GROUND_STATION[0]], [gbest[m, 1], cfg.GROUND_STATION[1]], 'r--', alpha=0.15)

    # 4. Draw wireless links based on alpha hard switching decisions
    for m in range(cfg.NUM_DRONES):
        for k in range(cfg.NUM_USERS):
            if gbest_alpha[m, k] == 1.0:
                ax1.plot([gbest[m, 0], user_positions[k, 0]], [gbest[m, 1], user_positions[k, 1]], color='gray', linestyle=':', alpha=0.6)
                
    ax1.set_xlim(-300, cfg.X_MAX + 100)
    ax1.set_ylim(-50, cfg.Y_MAX + 50)
    ax1.set_title(f"Emergency Deployment State (Iteration {it+1}/{MAX_ITERATIONS})", fontsize=12, fontweight='bold')
    ax1.set_xlabel("X Distance (meters)")
    ax1.set_ylabel("Y Distance (meters)")
    ax1.grid(True, linestyle='--', alpha=0.5)
    ax1.legend(loc='upper right')
    
    # Plot Subplot 2: The Non-Convex Convergence Curve
    ax2.plot(range(1, len(convergence_history) + 1), convergence_history, color='magenta', linewidth=2.5)
    ax2.set_xlim(1, MAX_ITERATIONS)
    ax2.set_title("C-PSO Optimization Convergence Curve", fontsize=12, fontweight='bold')
    ax2.set_xlabel("Swarm Iteration Count")
    ax2.set_ylabel("Total Network Throughput (Mbps)")
    ax2.grid(True, linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    plt.pause(0.01) # Short pause to render animation frames smoothly

# ==============================================================================
# 5. FINAL REPORTING
# ==============================================================================
plt.ioff() 
print("\n--- Optimization Complete! ---")
print(f"Initial Baseline Throughput for this Layout: {initial_capacity / 1e6:.2f} Mbps")
print(f"C-PSO Final Optimized Throughput: {convergence_history[-1]:.2f} Mbps")

plt.show() # Keeps execution window frozen open until manually closed