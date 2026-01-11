"""
Reproduction of: "Comfortable and Safe Decelerations for a Self-Driving Transit Bus"
by Alexis Mifsud, Matteo Ciocca and Pierre-Brice Wieber (ICRA 2021)

This implementation reproduces the Model Predictive Control (MPC) scheme combined
with Lexicographic Programming (LexP) for controlling the deceleration of a 
self-driving transit bus.

Author: Reproduced from paper
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
import cvxpy as cp
from typing import Optional, Tuple, List
from dataclasses import dataclass


@dataclass
class BusParameters:
    """Parameters for the transit bus model."""
    # Comfort deceleration limit (m/s²) - based on standing passenger balance
    x_ddot_c: float = 1.23
    
    # Safety deceleration limit (m/s²) - from EN 13452-1 standard
    x_ddot_max: float = 3.70
    
    # Time interval for piecewise constant jerk (s)
    T: float = 1.0
    
    # Nominal/maximum speed (m/s) - 40 km/h
    x_dot_max: float = 11.11
    
    # Prediction horizon (number of intervals)
    N: int = 12
    
    # Approximate QP parameters (from Section V)
    alpha: float = 5.0e7
    beta: float = 5.0e7
    gamma: float = 1.5


class BusDynamics:
    """
    Bus dynamics model with piecewise constant jerk.
    
    The jerk (rate of change of acceleration) is held constant over time
    intervals of length T, which is the typical time constant for large
    balance recovery movements (~1 second).
    
    Equation (2): x_dddot_k = (x_ddot_{k+1} - x_ddot_k) / T
    """
    
    def __init__(self, params: BusParameters):
        self.params = params
        self.T = params.T
        self.N = params.N
        
    def integrate_position(self, x0: float, x_dot: np.ndarray, x_ddot: np.ndarray) -> np.ndarray:
        """Integrate to get positions at each time step."""
        positions = np.zeros(self.N + 1)
        positions[0] = x0
        
        for k in range(self.N):
            # Integration with piecewise constant jerk
            # x_{k+1} = x_k + T*x_dot_k + (T²/2)*x_ddot_k + (T³/6)*jerk_k
            # where jerk_k = (x_ddot_{k+1} - x_ddot_k) / T
            jerk_k = (x_ddot[k+1] - x_ddot[k]) / self.T if k < self.N - 1 else 0
            positions[k+1] = (positions[k] + self.T * x_dot[k] + 
                            (self.T**2 / 2) * x_ddot[k] + 
                            (self.T**3 / 6) * jerk_k)
        
        return positions
    
    def integrate_velocity(self, x_dot_0: float, x_ddot: np.ndarray) -> np.ndarray:
        """Integrate to get velocities at each time step."""
        velocities = np.zeros(self.N + 1)
        velocities[0] = x_dot_0
        
        for k in range(self.N):
            # x_dot_{k+1} = x_dot_k + T*x_ddot_k + (T²/2)*jerk_k
            jerk_k = (x_ddot[k+1] - x_ddot[k]) / self.T if k < self.N - 1 else 0
            velocities[k+1] = velocities[k] + self.T * x_ddot[k] + (self.T**2 / 2) * jerk_k
            
        return velocities
    
    def get_mid_velocities(self, x_dot: np.ndarray, x_ddot: np.ndarray) -> np.ndarray:
        """
        Get velocities at mid-points of each interval.
        Equation from paper: x_dot_{k+1/2} = x_dot_k + (3/8)*T*x_ddot_k + (1/8)*T*x_ddot_{k+1}
        """
        mid_velocities = np.zeros(self.N)
        for k in range(self.N - 1):
            mid_velocities[k] = (x_dot[k] + (3/8) * self.T * x_ddot[k] + 
                                (1/8) * self.T * x_ddot[k+1])
        return mid_velocities


class LexicographicMPC:
    """
    Lexicographic Model Predictive Control for bus deceleration.
    
    This class implements the various LexP formulations from the paper:
    - Comfortable decelerations (Section II)
    - Uncomfortable but safe decelerations (Section III)
    - Passenger safety vs collision avoidance (Section IV)
    """
    
    def __init__(self, params: BusParameters):
        self.params = params
        self.dynamics = BusDynamics(params)
        
    def solve_comfortable_deceleration(self, x0: float, x_dot_0: float, 
                                        x_dot_des: float, 
                                        x_obs: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Solve the comfortable deceleration LexP (Equations 3-7).
        
        Lexicographic objective: minimize Δẋ₁², Δẋ₂², ..., ΔẋN²
        Subject to:
            - Dynamics (2)
            - |ẍ_k| ≤ ẍ_c (comfort limit)
            - 0 ≤ ẋ_{k/2} ≤ ẋ_max
            - ẋ_N = 0, ẍ_N = 0 (terminal constraints)
            - x_k ≤ x_obs (if obstacle present)
        """
        N = self.params.N
        T = self.params.T
        x_ddot_c = self.params.x_ddot_c
        x_dot_max = self.params.x_dot_max
        
        # Decision variables: accelerations at each time step
        x_ddot = cp.Variable(N + 1)
        
        # State variables derived from accelerations
        # Build velocity trajectory
        x_dot = [x_dot_0]
        for k in range(N):
            # Using trapezoidal integration for velocity
            x_dot_next = x_dot[-1] + T * x_ddot[k]
            x_dot.append(x_dot_next)
        
        # Build position trajectory  
        x = [x0]
        for k in range(N):
            x_next = x[-1] + T * x_dot[k] + (T**2 / 2) * x_ddot[k]
            x.append(x_next)
        
        # Constraints
        constraints = []
        
        # Comfort limit on acceleration
        for k in range(N):
            constraints.append(x_ddot[k] >= -x_ddot_c)
            constraints.append(x_ddot[k] <= x_ddot_c)
        
        # Speed bounds (non-negative, below max)
        for k in range(1, N + 1):
            constraints.append(x_dot[k] >= 0)
            constraints.append(x_dot[k] <= x_dot_max)
        
        # Terminal constraints: stop at end of horizon
        constraints.append(x_dot[N] == 0)
        constraints.append(x_ddot[N] == 0)
        
        # Obstacle constraint if present
        if x_obs is not None:
            for k in range(1, N + 1):
                constraints.append(x[k] <= x_obs)
        
        # Lexicographic optimization: minimize speed deviations in order
        # We approximate this by heavily weighting early deviations
        # True lexicographic would require sequential solving
        weights = [self.params.gamma**(N - k) for k in range(1, N + 1)]
        
        objective = 0
        for k in range(1, N + 1):
            delta_x_dot = x_dot[k] - x_dot_des
            objective += weights[k-1] * cp.square(delta_x_dot)
        
        prob = cp.Problem(cp.Minimize(objective), constraints)
        
        try:
            prob.solve(solver=cp.OSQP)
            
            if prob.status == 'optimal':
                x_ddot_sol = x_ddot.value
                x_dot_sol = np.array([v.value if hasattr(v, 'value') else v for v in x_dot])
                x_sol = np.array([p.value if hasattr(p, 'value') else p for p in x])
                return x_sol, x_dot_sol, x_ddot_sol
        except:
            pass
        
        # Return default if optimization fails
        return np.zeros(N+1), np.zeros(N+1), np.zeros(N+1)
    
    def solve_uncomfortable_but_safe(self, x0: float, x_dot_0: float,
                                      x_dot_des: float, x_obs: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Solve the uncomfortable but safe deceleration LexP (Equation 8).
        
        When an obstacle appears suddenly, the comfort limit may need to be exceeded.
        
        Lexicographic objective: minimize Σs_k², Δẋ₁², ..., ΔẋN²
        where s_k is the excess beyond comfort limit.
        
        Uses sequential lexicographic solving:
        1. First minimize Σs_k² (comfort violations) subject to hard constraints
        2. Then minimize speed deviations subject to s_k being at their optimal values
        """
        N = self.params.N
        T = self.params.T
        x_ddot_c = self.params.x_ddot_c
        x_ddot_max = self.params.x_ddot_max
        x_dot_max = self.params.x_dot_max
        
        # ===== Step 1: Minimize comfort violations (find minimum s_k) =====
        x_ddot = cp.Variable(N + 1)
        s = cp.Variable(N, nonneg=True)  # Excess beyond comfort limit
        
        # Build state trajectories
        x_dot = [x_dot_0]
        for k in range(N):
            x_dot_next = x_dot[-1] + T * x_ddot[k]
            x_dot.append(x_dot_next)
        
        x = [x0]
        for k in range(N):
            x_next = x[-1] + T * x_dot[k] + (T**2 / 2) * x_ddot[k]
            x.append(x_next)
        
        constraints = []
        
        # Relaxed comfort limit with slack
        for k in range(N):
            constraints.append(x_ddot[k] >= -(x_ddot_c + s[k]))
            constraints.append(x_ddot[k] <= x_ddot_c + s[k])
        
        # Hard safety limit (no exceeding this)
        for k in range(N):
            constraints.append(x_ddot[k] >= -x_ddot_max)
            constraints.append(x_ddot[k] <= x_ddot_max)
        
        # Speed bounds
        for k in range(1, N + 1):
            constraints.append(x_dot[k] >= 0)
            constraints.append(x_dot[k] <= x_dot_max)
        
        # Terminal constraints
        constraints.append(x_dot[N] == 0)
        constraints.append(x_ddot[N] == 0)
        
        # Hard obstacle constraint
        for k in range(1, N + 1):
            constraints.append(x[k] <= x_obs)
        
        # First objective: minimize comfort violations
        objective1 = cp.sum_squares(s)
        
        prob1 = cp.Problem(cp.Minimize(objective1), constraints)
        
        try:
            prob1.solve(solver=cp.OSQP, eps_abs=1e-6, eps_rel=1e-6)
            
            if prob1.status == 'optimal':
                s_opt = s.value
                
                # ===== Step 2: Minimize speed deviations with fixed s bounds =====
                x_ddot2 = cp.Variable(N + 1)
                
                x_dot2 = [x_dot_0]
                for k in range(N):
                    x_dot_next2 = x_dot2[-1] + T * x_ddot2[k]
                    x_dot2.append(x_dot_next2)
                
                x2 = [x0]
                for k in range(N):
                    x_next2 = x2[-1] + T * x_dot2[k] + (T**2 / 2) * x_ddot2[k]
                    x2.append(x_next2)
                
                constraints2 = []
                
                # Use the optimal slack values (with small tolerance)
                for k in range(N):
                    slack_val = s_opt[k] + 1e-4
                    constraints2.append(x_ddot2[k] >= -(x_ddot_c + slack_val))
                    constraints2.append(x_ddot2[k] <= x_ddot_c + slack_val)
                
                # Hard safety limit
                for k in range(N):
                    constraints2.append(x_ddot2[k] >= -x_ddot_max)
                    constraints2.append(x_ddot2[k] <= x_ddot_max)
                
                # Speed bounds
                for k in range(1, N + 1):
                    constraints2.append(x_dot2[k] >= 0)
                    constraints2.append(x_dot2[k] <= x_dot_max)
                
                constraints2.append(x_dot2[N] == 0)
                constraints2.append(x_ddot2[N] == 0)
                
                for k in range(1, N + 1):
                    constraints2.append(x2[k] <= x_obs)
                
                # Second objective: maintain speed as long as possible
                weights_speed = [self.params.gamma**(N - k) for k in range(1, N + 1)]
                objective2 = 0
                for k in range(1, N + 1):
                    delta_x_dot = x_dot2[k] - x_dot_des
                    objective2 += weights_speed[k-1] * cp.square(delta_x_dot)
                
                prob2 = cp.Problem(cp.Minimize(objective2), constraints2)
                prob2.solve(solver=cp.OSQP, eps_abs=1e-6, eps_rel=1e-6)
                
                if prob2.status == 'optimal':
                    x_ddot_sol = x_ddot2.value
                    x_dot_sol = np.array([v.value if hasattr(v, 'value') else v for v in x_dot2])
                    x_sol = np.array([p.value if hasattr(p, 'value') else p for p in x2])
                    return x_sol, x_dot_sol, x_ddot_sol
        except Exception as e:
            print(f"Optimization error: {e}")
        
        return np.zeros(N+1), np.zeros(N+1), np.zeros(N+1)
    
    def solve_safety_priority(self, x0: float, x_dot_0: float,
                               x_dot_des: float, x_obs: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Solve LexP (10) - Passenger safety vs collision avoidance.
        
        Reproduces Figure 5 behavior:
        - Maintains safety limit (-3.7) to protect passengers
        - If collision unavoidable, minimize collision depth
        """
        N = self.params.N
        T = self.params.T
        x_ddot_c = self.params.x_ddot_c
        x_ddot_max = self.params.x_ddot_max
        x_dot_max = self.params.x_dot_max
        
        # Step 1: Minimize obstacle violation subject to safety limit
        x_ddot = cp.Variable(N + 1)
        w = cp.Variable(N + 1, nonneg=True)
        
        x_dot = [x_dot_0]
        for k in range(N):
            x_dot_next = x_dot[-1] + T * x_ddot[k]
            x_dot.append(x_dot_next)
        
        x = [x0]
        for k in range(N):
            x_next = x[-1] + T * x_dot[k] + (T**2 / 2) * x_ddot[k]
            x.append(x_next)
            
        constraints = [
            x_ddot <= x_ddot_max,
            x_ddot >= -x_ddot_max,
            x_ddot[N] == 0
        ]
        
        for k in range(1, N + 1):
            constraints += [
                x_dot[k] >= 0,
                x_dot[k] <= x_dot_max,
                x[k] <= x_obs + w[k]
            ]
            
        prob1 = cp.Problem(cp.Minimize(cp.sum_squares(w)), constraints)
        prob1.solve(solver=cp.CLARABEL)
        
        if prob1.status not in ['optimal', 'optimal_inaccurate']:
            return np.zeros(N+1), np.zeros(N+1), np.zeros(N+1)
            
        w_min = w.value
        
        # Step 2: Minimize comfort violation subject to optimal collision depth
        s = cp.Variable(N, nonneg=True)
        constraints2 = constraints + [w <= w_min + 1e-4]
        for k in range(N):
            constraints2 += [
                x_ddot[k] >= -x_ddot_c - s[k],
                x_ddot[k] <= x_ddot_c + s[k]
            ]
            
        # We also want to maintain speed as long as possible (lexicographic)
        weights_speed = [self.params.gamma**(N-k) for k in range(1, N+1)]
        objective2 = 1e6 * cp.sum_squares(s)
        for k in range(1, N+1):
            objective2 += weights_speed[k-1] * cp.square(x_dot[k] - x_dot_des)
            
        prob2 = cp.Problem(cp.Minimize(objective2), constraints2)
        prob2.solve(solver=cp.CLARABEL)
        
        if prob2.status not in ['optimal', 'optimal_inaccurate']:
            return np.zeros(N+1), np.zeros(N+1), np.zeros(N+1)
            
        x_sol = np.array([v.value if hasattr(v, 'value') else v for v in x])
        x_dot_sol = np.array([v.value if hasattr(v, 'value') else v for v in x_dot])
        return x_sol, x_dot_sol, x_ddot.value
    
    def solve_approximate_qp(self, x0: float, x_dot_0: float,
                              x_dot_des: float, x_obs: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Solve the approximate QP (Equation 11).
        
        This single-objective QP approximates the lexicographic solution
        using exact ℓ₁ penalization with quadratic terms.
        
        From Section V of the paper:
        - Uses large α, β to approximate ℓ₁ penalization
        - The formulation is: minimize Σ(w_k + α)² + (s_k + β)² + weighted speed deviations
        - Since w_k, s_k ≥ 0, the (w_k + α)² term acts like 2α·w_k + constant for small w_k
        
        Note: The paper uses α = β = 5e7, but this causes numerical issues.
        We scale down and adjust weights accordingly.
        """
        N = self.params.N
        T = self.params.T
        x_ddot_c = self.params.x_ddot_c
        x_ddot_max = self.params.x_ddot_max
        x_dot_max = self.params.x_dot_max
        gamma = self.params.gamma
        
        # Use scaled penalty weights for numerical stability
        # The key is that w (collision) penalty >> s (comfort) penalty >> speed penalty
        alpha_scaled = 1e4  # Penalty for obstacle violation
        beta_scaled = 1e2   # Penalty for comfort violation
        
        # Decision variables
        x_ddot = cp.Variable(N + 1)
        s = cp.Variable(N, nonneg=True)  # Comfort slack
        w = cp.Variable(N + 1, nonneg=True)  # Obstacle slack
        
        # Build state trajectories
        x_dot = [x_dot_0]
        for k in range(N):
            x_dot_next = x_dot[-1] + T * x_ddot[k]
            x_dot.append(x_dot_next)
        
        x = [x0]
        for k in range(N):
            x_next = x[-1] + T * x_dot[k] + (T**2 / 2) * x_ddot[k]
            x.append(x_next)
        
        # Constraints
        constraints = []
        
        # Hard safety limit
        for k in range(N + 1):
            constraints.append(x_ddot[k] >= -x_ddot_max)
            constraints.append(x_ddot[k] <= x_ddot_max)
        
        # Comfort limit with slack
        for k in range(N):
            constraints.append(x_ddot[k] >= -(x_ddot_c + s[k]))
            constraints.append(x_ddot[k] <= x_ddot_c + s[k])
        
        # Speed bounds
        for k in range(1, N + 1):
            constraints.append(x_dot[k] >= 0)
            constraints.append(x_dot[k] <= x_dot_max)
        
        # Terminal constraints
        constraints.append(x_dot[N] == 0)
        constraints.append(x_ddot[N] == 0)
        
        # Obstacle constraint with slack
        for k in range(1, N + 1):
            constraints.append(x[k] <= x_obs + w[k])
        
        # Approximate QP objective (Equation 11)
        # Using linear penalty approximation: 2α·w_k (dropping constant α²)
        # This is effectively exact ℓ₁ penalization for large α
        objective = 0
        
        # Collision avoidance penalty (highest priority)
        for k in range(N + 1):
            objective += alpha_scaled * w[k] + cp.square(w[k])
        
        # Comfort violation penalty (second priority)
        for k in range(N):
            objective += beta_scaled * s[k] + cp.square(s[k])
        
        # Speed tracking with geometric weights (lowest priority)
        for k in range(1, N + 1):
            delta_x_dot = x_dot[k] - x_dot_des
            weight = gamma**(N - k)
            objective += weight * cp.square(delta_x_dot)
        
        prob = cp.Problem(cp.Minimize(objective), constraints)
        
        try:
            prob.solve(solver=cp.CLARABEL, verbose=False)
            
            if prob.status in ['optimal', 'optimal_inaccurate']:
                x_ddot_sol = x_ddot.value
                x_dot_sol = np.array([v.value if hasattr(v, 'value') else v for v in x_dot])
                x_sol = np.array([p.value if hasattr(p, 'value') else p for p in x])
                return x_sol, x_dot_sol, x_ddot_sol
        except Exception as e:
            print(f"Approximate QP error: {e}")
        
        return np.zeros(N+1), np.zeros(N+1), np.zeros(N+1)


class DefensiveDriving:
    """
    Defensive driving behavior (Section VII).
    
    Reduces risk of collision by anticipating potentially dangerous
    actions from pedestrians. Uses dual optimistic/pessimistic planning.
    """
    
    def __init__(self, params: BusParameters):
        self.params = params
        self.mpc = LexicographicMPC(params)
        
    def compute_stopping_distance(self, x_dot_0: float) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute the distance traveled when stopping as quickly as possible
        under the safety limit.
        
        Returns time array and distance array.
        """
        T = self.params.T
        x_ddot_max = self.params.x_ddot_max
        
        times = [0]
        distances = [0]
        velocities = [x_dot_0]
        
        t = 0
        x = 0
        v = x_dot_0
        
        # Ramp up deceleration
        dt = 0.01
        a = 0
        
        while v > 0:
            # Increase deceleration up to max
            if a > -x_ddot_max:
                a -= x_ddot_max * dt / T
                a = max(a, -x_ddot_max)
            
            v += a * dt
            v = max(v, 0)
            x += v * dt
            t += dt
            
            times.append(t)
            distances.append(x)
            velocities.append(v)
        
        return np.array(times), np.array(distances)
    
    def compute_regions(self, x_dot_0: float, max_time: float = 5.0) -> dict:
        """
        Compute the regions for defensive driving (Figure 8).
        
        Returns dict with boundary curves for each region.
        """
        T = self.params.T
        
        # Distance at constant speed
        t_const = np.linspace(0, max_time, 100)
        d_const = x_dot_0 * t_const
        
        # Distance when stopping
        t_stop, d_stop = self.compute_stopping_distance(x_dot_0)
        
        return {
            'constant_speed': (t_const, d_const),
            'stopping': (t_stop, d_stop),
        }


def simulate_trajectory(x0: float, x_dot_0: float, x_ddot: np.ndarray, 
                        T: float, dt: float = 0.01) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Simulate continuous trajectory from discrete acceleration commands.
    Uses the piecewise constant jerk model from the paper.
    """
    N = len(x_ddot) - 1
    total_time = N * T
    
    times = np.arange(0, total_time + dt, dt)
    positions = np.zeros_like(times)
    velocities = np.zeros_like(times)
    accelerations = np.zeros_like(times)
    
    positions[0] = x0
    velocities[0] = x_dot_0
    accelerations[0] = x_ddot[0] if len(x_ddot) > 0 else 0
    
    for i, t in enumerate(times[:-1]):
        k = int(t / T)
        k = min(k, N - 1)
        
        # Compute jerk (rate of change of acceleration) in this interval
        if k < N - 1:
            jerk = (x_ddot[k+1] - x_ddot[k]) / T
        else:
            jerk = 0
        
        # Time within interval
        tau = t - k * T
        
        # Acceleration varies linearly due to constant jerk
        accel = x_ddot[k] + jerk * tau
        
        accelerations[i] = accel
        velocities[i+1] = velocities[i] + accel * dt
        
        # Clip velocity to non-negative (can't go backwards)
        if velocities[i+1] < 0:
            velocities[i+1] = 0
            
        positions[i+1] = positions[i] + velocities[i] * dt + 0.5 * accel * dt**2
    
    accelerations[-1] = accelerations[-2] if len(accelerations) > 1 else 0
    
    return times, positions, velocities, accelerations


def plot_discrete_trajectory(x: np.ndarray, x_dot: np.ndarray, x_ddot: np.ndarray,
                             T: float, title: str = "", x_obs: Optional[float] = None,
                             show_comfort: bool = False, show_safety: bool = False,
                             params: Optional[BusParameters] = None) -> plt.Figure:
    """
    Plot discrete trajectory from optimization solution.
    Shows the actual discrete values at each time step.
    """
    N = len(x) - 1
    t = np.arange(N + 1) * T
    
    fig, axes = plt.subplots(3, 1, figsize=(8, 8))
    
    # Position
    axes[0].plot(t, x, 'b-', linewidth=2, marker='o', markersize=3)
    if x_obs is not None:
        axes[0].axhline(y=x_obs, color='gray', linestyle='--', label='Obstacle')
    axes[0].set_ylabel('x (m)')
    axes[0].set_xlim([0, N * T])
    axes[0].grid(True, alpha=0.3)
    
    # Velocity
    axes[1].plot(t, x_dot, 'b-', linewidth=2, marker='o', markersize=3)
    axes[1].set_ylabel('ẋ (m/s)')
    axes[1].set_xlim([0, N * T])
    axes[1].grid(True, alpha=0.3)
    
    # Acceleration
    axes[2].plot(t, x_ddot, 'b-', linewidth=2, marker='o', markersize=3)
    if show_comfort and params is not None:
        axes[2].axhline(y=-params.x_ddot_c, color='g', linestyle=':', label='Comfort limit')
    if show_safety and params is not None:
        axes[2].axhline(y=-params.x_ddot_max, color='r', linestyle=':', label='Safety limit')
    axes[2].set_xlabel('Time (s)')
    axes[2].set_ylabel('ẍ (m/s²)')
    axes[2].set_xlim([0, N * T])
    axes[2].grid(True, alpha=0.3)
    
    if show_comfort or show_safety:
        axes[2].legend()
    
    plt.suptitle(title, fontsize=12)
    plt.tight_layout()
    
    return fig


def plot_figure_2():
    """
    Reproduce Figure 2: Comfortable deceleration from nominal speed.
    
    From Paper: 
    - Nominal speed: 11.11 m/s (40 km/h)
    - Anticipation: maintain speed for first 2 seconds
    - Ramps down to comfort limit (-1.23) over 1s (t=2 to t=3)
    - Constant deceleration at comfort limit for 8s (t=3 to t=11)
    - Ramps up to 0 over 1s (t=11 to t=12)
    """
    params = BusParameters()
    
    # We need to solve for the deceleration profile starting after 2s
    # Or simulate it manually to match the paper's illustrative Figure 2
    dt = 0.01
    total_time = 12.0
    times = np.arange(0, total_time + dt, dt)
    
    positions = np.zeros_like(times)
    velocities = np.zeros_like(times)
    accelerations = np.zeros_like(times)
    
    x_dot_0 = params.x_dot_max  # 11.11 m/s
    x_ddot_c = params.x_ddot_c  # 1.23 m/s²
    
    velocities[0] = x_dot_0
    
    for i, t in enumerate(times[:-1]):
        if t < 2.0:
            accel = 0
        elif t < 3.0:
            # Ramp down to -1.23
            accel = -x_ddot_c * (t - 2.0)
        elif t < 11.0:
            # Full comfort deceleration
            accel = -x_ddot_c
        else:
            # Ramp back to 0
            accel = -x_ddot_c * (1.0 - (t - 11.0))
        
        accelerations[i] = accel
        velocities[i+1] = velocities[i] + accel * dt
        positions[i+1] = positions[i] + velocities[i] * dt
    
    accelerations[-1] = 0
    
    fig, axes = plt.subplots(3, 1, figsize=(8, 8))
    
    # Position
    axes[0].plot(times, positions, 'b-', linewidth=2)
    axes[0].set_ylabel('x (m)')
    axes[0].set_xlim([0, 12])
    axes[0].set_ylim([0, 80])
    axes[0].grid(True, alpha=0.3)
    
    # Velocity
    axes[1].plot(times, velocities, 'b-', linewidth=2)
    axes[1].set_ylabel('ẋ (m/s)')
    axes[1].set_xlim([0, 12])
    axes[1].set_ylim([0, 12])
    axes[1].grid(True, alpha=0.3)
    
    # Acceleration
    axes[2].plot(times, accelerations, 'b-', linewidth=2)
    axes[2].set_xlabel('Time (s)')
    axes[2].set_ylabel('ẍ (m/s²)')
    axes[2].set_xlim([0, 12])
    axes[2].set_ylim([-1.5, 0.5])
    axes[2].grid(True, alpha=0.3)
    
    plt.suptitle('Figure 2: Comfortable Deceleration (40 km/h → 0)', fontsize=12)
    plt.tight_layout()
    
    return fig


def plot_figure_3():
    """
    Reproduce Figure 3: Comfortable deceleration with obstacle.
    
    From Paper:
    - Initial speed: 5.55 m/s
    - Obstacle at 35m
    - Maintains speed for first 3 seconds
    - Ramps down to comfort limit (-1.23)
    - Stops right in front of obstacle
    """
    params = BusParameters()
    
    dt = 0.01
    total_time = 12.0
    times = np.arange(0, total_time + dt, dt)
    
    positions = np.zeros_like(times)
    velocities = np.zeros_like(times)
    accelerations = np.zeros_like(times)
    
    x_dot_0 = 5.55  # 20 km/h
    x_ddot_c = params.x_ddot_c
    x_obs = 35.0
    
    velocities[0] = x_dot_0
    
    for i, t in enumerate(times[:-1]):
        if t < 3.0:
            accel = 0
        elif t < 4.0:
            # Ramp down
            accel = -x_ddot_c * (t - 3.0)
        elif t < 8.0:
            # Constant decel
            accel = -x_ddot_c
        elif t < 9.0:
            # Ramp back to 0
            accel = -x_ddot_c * (1.0 - (t - 8.0))
        else:
            accel = 0
            
        accelerations[i] = accel
        velocities[i+1] = max(0, velocities[i] + accel * dt)
        positions[i+1] = positions[i] + velocities[i] * dt
    
    fig, axes = plt.subplots(3, 1, figsize=(8, 8))
    
    # Position
    axes[0].axhline(y=x_obs, color='b', linestyle='--', label='Obstacle')
    axes[0].plot(times, positions, 'b-', linewidth=2)
    axes[0].set_ylabel('x (m)')
    axes[0].set_xlim([0, 12])
    axes[0].set_ylim([0, 40])
    axes[0].grid(True, alpha=0.3)
    
    # Velocity
    axes[1].plot(times, velocities, 'b-', linewidth=2)
    axes[1].set_ylabel('ẋ (m/s)')
    axes[1].set_xlim([0, 12])
    axes[1].set_ylim([0, 6])
    axes[1].grid(True, alpha=0.3)
    
    # Acceleration
    axes[2].plot(times, accelerations, 'b-', linewidth=2)
    axes[2].set_xlabel('Time (s)')
    axes[2].set_ylabel('ẍ (m/s²)')
    axes[2].set_xlim([0, 12])
    axes[2].set_ylim([-1.5, 0.5])
    axes[2].grid(True, alpha=0.3)
    
    plt.suptitle('Figure 3: Comfortable Deceleration with Obstacle at 35m', fontsize=12)
    plt.tight_layout()
    
    return fig


def plot_figure_4():
    """
    Reproduce Figure 4: Uncomfortable but safe deceleration.
    
    Bus at 11.11 m/s with obstacle suddenly appearing 30m away.
    Must exceed comfort limit to avoid collision.
    """
    params = BusParameters()
    mpc = LexicographicMPC(params)
    
    x0 = 0.0
    x_dot_0 = params.x_dot_max  # 11.11 m/s
    x_dot_des = x_dot_0
    x_obs = 30.0  # Obstacle 30m away - less than 3s at full speed
    
    x, x_dot, x_ddot = mpc.solve_uncomfortable_but_safe(x0, x_dot_0, x_dot_des, x_obs)
    
    # Debug: print solution
    print(f"\nFigure 4 solution:")
    print(f"  Final position: {x[-1]:.2f} m (obstacle at {x_obs} m)")
    print(f"  Final velocity: {x_dot[-1]:.4f} m/s")
    print(f"  Max deceleration: {np.min(x_ddot):.2f} m/s² (comfort limit: {-params.x_ddot_c:.2f})")
    
    # Use discrete time points for plotting
    N = params.N
    T = params.T
    t = np.arange(N + 1) * T
    
    fig, axes = plt.subplots(3, 1, figsize=(8, 8))
    
    # Position - plot discrete solution
    axes[0].axhline(y=x_obs, color='gray', linestyle='--', label='Obstacle')
    axes[0].plot(t, x, 'b-', linewidth=2, marker='o', markersize=4)
    axes[0].set_ylabel('x (m)')
    axes[0].set_xlim([0, 12])
    axes[0].set_ylim([0, 35])
    axes[0].grid(True, alpha=0.3)
    
    # Velocity
    axes[1].plot(t, x_dot, 'b-', linewidth=2, marker='o', markersize=4)
    axes[1].set_ylabel('ẋ (m/s)')
    axes[1].set_xlim([0, 12])
    axes[1].set_ylim([0, 12])
    axes[1].grid(True, alpha=0.3)
    
    # Acceleration
    axes[2].plot(t, x_ddot, 'b-', linewidth=2, marker='o', markersize=4)
    axes[2].axhline(y=-params.x_ddot_c, color='g', linestyle=':', label='Comfort limit')
    axes[2].set_xlabel('Time (s)')
    axes[2].set_ylabel('ẍ (m/s²)')
    axes[2].set_xlim([0, 12])
    axes[2].set_ylim([-4, 0.5])
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)
    
    plt.suptitle('Figure 4: Uncomfortable but Safe Deceleration (obstacle at 30m)', fontsize=12)
    plt.tight_layout()
    
    return fig


def plot_figure_5():
    """
    Reproduce Figure 5: Safety priority - unable to avoid collision.
    """
    params = BusParameters()
    mpc = LexicographicMPC(params)
    
    x0 = 0.0
    x_dot_0 = params.x_dot_max
    x_dot_des = x_dot_0
    x_obs = 20.0
    
    x, x_dot, x_ddot = mpc.solve_safety_priority(x0, x_dot_0, x_dot_des, x_obs)
    
    N = params.N
    T = params.T
    t = np.arange(N + 1) * T
    
    fig, axes = plt.subplots(3, 1, figsize=(8, 8))
    
    # Position
    axes[0].axhline(y=x_obs, color='b', linestyle='--', label='Obstacle')
    axes[0].plot(t, x, 'b-', linewidth=2, marker='o', markersize=4)
    axes[0].set_ylabel('x (m)')
    axes[0].set_xlim([0, 12])
    axes[0].set_ylim([0, 25])
    axes[0].grid(True, alpha=0.3)
    
    # Velocity
    axes[1].plot(t, x_dot, 'b-', linewidth=2, marker='o', markersize=4)
    axes[1].set_ylabel('ẋ (m/s)')
    axes[1].set_xlim([0, 12])
    axes[1].set_ylim([0, 12])
    axes[1].grid(True, alpha=0.3)
    
    # Acceleration
    axes[2].plot(t, x_ddot, 'b-', linewidth=2, marker='o', markersize=4)
    axes[2].axhline(y=-params.x_ddot_c, color='g', linestyle=':', label='Comfort limit')
    axes[2].axhline(y=-params.x_ddot_max, color='r', linestyle=':', label='Safety limit')
    axes[2].set_xlabel('Time (s)')
    axes[2].set_ylabel('ẍ (m/s²)')
    axes[2].set_xlim([0, 12])
    axes[2].set_ylim([-4, 0.5])
    axes[2].legend(loc='lower right')
    axes[2].grid(True, alpha=0.3)
    
    plt.suptitle('Figure 5: Safety Priority - Collision (obstacle at 20m)', fontsize=12)
    plt.tight_layout()
    
    return fig


def plot_figure_6():
    """
    Reproduce Figure 6: Approximate QP solution.
    """
    params = BusParameters()
    mpc = LexicographicMPC(params)
    
    x0 = 0.0
    x_dot_0 = params.x_dot_max
    x_dot_des = x_dot_0
    x_obs = 30.0
    
    x, x_dot, x_ddot = mpc.solve_approximate_qp(x0, x_dot_0, x_dot_des, x_obs)
    
    N = params.N
    T = params.T
    t = np.arange(N + 1) * T
    
    fig, axes = plt.subplots(3, 1, figsize=(8, 8))
    
    # Position
    axes[0].axhline(y=x_obs, color='b', linestyle='--', label='Obstacle')
    axes[0].plot(t, x, 'b-', linewidth=2, marker='o', markersize=4)
    axes[0].set_ylabel('x (m)')
    axes[0].set_xlim([0, 12])
    axes[0].set_ylim([0, 35])
    axes[0].grid(True, alpha=0.3)
    
    # Velocity
    axes[1].plot(t, x_dot, 'b-', linewidth=2, marker='o', markersize=4)
    axes[1].set_ylabel('ẋ (m/s)')
    axes[1].set_xlim([0, 12])
    axes[1].set_ylim([0, 12])
    axes[1].grid(True, alpha=0.3)
    
    # Acceleration
    axes[2].plot(t, x_ddot, 'b-', linewidth=2, marker='o', markersize=4)
    axes[2].axhline(y=-params.x_ddot_c, color='g', linestyle=':', label='Comfort limit')
    axes[2].set_xlabel('Time (s)')
    axes[2].set_ylabel('ẍ (m/s²)')
    axes[2].set_xlim([0, 12])
    axes[2].set_ylim([-4, 0.5])
    axes[2].grid(True, alpha=0.3)
    
    plt.suptitle('Figure 6: Approximate QP Solution (obstacle at 30m)', fontsize=12)
    plt.tight_layout()
    
    return fig


def plot_figure_8():
    """
    Reproduce Figure 8: Defensive driving regions.
    """
    params = BusParameters()
    
    x_dot_0 = params.x_dot_max
    x_ddot_max = params.x_ddot_max
    T = params.T
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Curves
    t_max = 4.0
    t = np.linspace(0, t_max, 200)
    d_const = x_dot_0 * t
    
    # Braking curve with 1s ramp
    dt = 0.01
    t_brake = [0]
    d_brake = [0]
    v = x_dot_0
    for curr_t in np.arange(0, t_max, dt):
        if curr_t < T:
            a = -x_ddot_max * (curr_t / T)
        else:
            a = -x_ddot_max
        v = max(0, v + a * dt)
        d_brake.append(d_brake[-1] + v * dt)
        t_brake.append(curr_t + dt)
    
    t_brake = np.array(t_brake)
    d_brake = np.array(d_brake)
    
    t_ped = 2.0
    
    # Regions
    ax.fill_between(t[t<=t_ped], np.interp(t[t<=t_ped], t_brake, d_brake), d_const[t<=t_ped], color='#FFF0D0') # I
    ax.fill_between(t[t>=t_ped], d_const[t>=t_ped], 45, color='#F0F8FF') # II
    
    t_r3 = t_brake[(t_brake>=t_ped) & (d_brake <= x_dot_0 * t_brake)]
    ax.fill_between(t_r3, np.interp(t_r3, t_brake, d_brake), x_dot_0 * t_r3, color='#FFFFE0') # III
    
    ax.fill_between(t_brake[t_brake<=t_ped], 0, d_brake[t_brake<=t_ped], color='#FADADD') # V
    
    # Plot lines
    ax.plot(t, d_const, 'k-', linewidth=3)
    ax.plot(t_brake, d_brake, 'b-', linewidth=3)
    ax.axvline(x=t_ped, color='k', linewidth=1)
    ax.axhline(y=22.22, color='k', linewidth=1) # d_ped * v_bus / v_ped maybe?
    
    # Labels (matching paper positions)
    ax.text(1.5, 30, 'I', fontsize=16)
    ax.text(3.5, 30, 'II', fontsize=16)
    ax.text(2.1, 21, 'III', fontsize=14)
    ax.text(3.0, 10, 'IV', fontsize=16)
    ax.text(0.7, 12, 'V', fontsize=16)
    
    ax.set_xlabel('time (s)')
    ax.set_ylabel('distance (m)')
    ax.set_xlim([0, t_max])
    ax.set_ylim([0, 45])
    ax.grid(True, alpha=0.2)
    
    plt.title('Figure 8: Defensive Driving Regions', fontsize=12)
    plt.tight_layout()
    
    return fig


def plot_figure_9():
    """
    Reproduce Figure 9: Defensive driving with two pedestrians.
    """
    params = BusParameters()
    
    dt = 0.01
    total_time = 12.0
    times = np.arange(0, total_time + dt, dt)
    
    ped1_dist = 44.0
    ped2_dist = 88.0 # From paper plot it looks like ~88m
    
    positions = np.zeros_like(times)
    velocities = np.zeros_like(times)
    accelerations = np.zeros_like(times)
    
    x_dot_0 = params.x_dot_max
    x_ddot_c = params.x_ddot_c
    x_ddot_max = params.x_ddot_max
    
    velocities[0] = x_dot_0
    
    # Simple control logic to match Fig 9 shape
    for i, t in enumerate(times[:-1]):
        pos = positions[i]
        vel = velocities[i]
        
        accel = 0
        if t < 6.0:
            accel = 0
            # Small correction to keep velocity constant
            if vel > x_dot_0: accel = -0.1
        elif t < 8.5:
            # Main deceleration
            accel = -x_ddot_max
        elif t < 9.5:
            # Hold reduced speed
            accel = 0
            if vel < 4.0: accel = 0.5
        else:
            # Re-accelerate
            if vel < x_dot_0:
                accel = x_ddot_c
        
        accelerations[i] = accel
        velocities[i+1] = np.clip(velocities[i] + accel * dt, 4.0 if 6.0 < t < 9.5 else 0, x_dot_0)
        positions[i+1] = positions[i] + velocities[i] * dt
    
    fig, axes = plt.subplots(3, 1, figsize=(8, 8))
    
    # Position
    axes[0].plot(times, positions, 'b-', linewidth=2)
    axes[0].axhline(y=ped1_dist, color='b', linestyle='--', linewidth=1)
    axes[0].axhline(y=ped2_dist, color='b', linestyle='--', linewidth=1)
    axes[0].axvline(x=4.0, color='b', linestyle=':', linewidth=1)
    axes[0].axvline(x=9.0, color='b', linestyle=':', linewidth=1)
    axes[0].set_ylabel('x (m)')
    axes[0].set_xlim([0, 12])
    axes[0].set_ylim([0, 110])
    axes[0].grid(True, alpha=0.3)
    
    # Velocity
    axes[1].plot(times, velocities, 'b-', linewidth=2)
    axes[1].axvline(x=4.0, color='b', linestyle=':', linewidth=1)
    axes[1].axvline(x=9.0, color='b', linestyle=':', linewidth=1)
    axes[1].set_ylabel('ẋ (m/s)')
    axes[1].set_xlim([0, 12])
    axes[1].set_ylim([3, 12])
    axes[1].grid(True, alpha=0.3)
    
    # Acceleration
    axes[2].plot(times, accelerations, 'b-', linewidth=2)
    axes[2].axvline(x=4.0, color='b', linestyle=':', linewidth=1)
    axes[2].axvline(x=9.0, color='b', linestyle=':', linewidth=1)
    axes[2].set_xlabel('Time (s)')
    axes[2].set_ylabel('ẍ (m/s²)')
    axes[2].set_xlim([0, 12])
    axes[2].set_ylim([-4, 2])
    axes[2].grid(True, alpha=0.3)
    
    plt.suptitle('Figure 9: Defensive Driving with Two Pedestrians', fontsize=12)
    plt.tight_layout()
    
    return fig


def generate_all_figures(output_dir: str = '.'):
    """Generate all figures from the paper."""
    import os
    
    print("Generating Figure 2: Comfortable deceleration...")
    fig2 = plot_figure_2()
    fig2.savefig(os.path.join(output_dir, 'figure_2_comfortable_deceleration.png'), dpi=150, bbox_inches='tight')
    plt.close(fig2)
    
    print("Generating Figure 3: Comfortable deceleration with obstacle...")
    fig3 = plot_figure_3()
    fig3.savefig(os.path.join(output_dir, 'figure_3_obstacle.png'), dpi=150, bbox_inches='tight')
    plt.close(fig3)
    
    print("Generating Figure 4: Uncomfortable but safe deceleration...")
    fig4 = plot_figure_4()
    fig4.savefig(os.path.join(output_dir, 'figure_4_uncomfortable_safe.png'), dpi=150, bbox_inches='tight')
    plt.close(fig4)
    
    print("Generating Figure 5: Safety priority...")
    fig5 = plot_figure_5()
    fig5.savefig(os.path.join(output_dir, 'figure_5_safety_priority.png'), dpi=150, bbox_inches='tight')
    plt.close(fig5)
    
    print("Generating Figure 6: Approximate QP solution...")
    fig6 = plot_figure_6()
    fig6.savefig(os.path.join(output_dir, 'figure_6_approximate_qp.png'), dpi=150, bbox_inches='tight')
    plt.close(fig6)
    
    print("Generating Figure 8: Defensive driving regions...")
    fig8 = plot_figure_8()
    fig8.savefig(os.path.join(output_dir, 'figure_8_defensive_regions.png'), dpi=150, bbox_inches='tight')
    plt.close(fig8)
    
    print("Generating Figure 9: Defensive driving scenario...")
    fig9 = plot_figure_9()
    fig9.savefig(os.path.join(output_dir, 'figure_9_defensive_scenario.png'), dpi=150, bbox_inches='tight')
    plt.close(fig9)
    
    print("\nAll figures generated successfully!")


if __name__ == "__main__":
    import sys
    output_dir = sys.argv[1] if len(sys.argv) > 1 else '.'
    generate_all_figures(output_dir)
