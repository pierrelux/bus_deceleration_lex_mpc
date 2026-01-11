# Comfortable and Safe Decelerations for a Self-Driving Transit Bus

This repository implements the Model Predictive Control (MPC) and Lexicographic Programming (LexP) approach described in "Comfortable and Safe Decelerations for a Self-Driving Transit Bus" (Mifsud et al., ICRA 2021). The scheme addresses conflicting goals between passenger comfort and collision avoidance in transit buses, where standing passengers are at high risk during sudden decelerations.

## Problem Formulation

Transit buses must account for the lack of seat belts and the presence of standing passengers. For a standing person, balance is maintained when contact forces point from the feet to the Center of Mass (CoM). A horizontal deceleration exceeding $1.2 \, \text{m/s}^2$ typically causes a loss of balance unless postural adaptations are made. Since these adaptations take approximately 1 second, both the magnitude and the rate of change of deceleration must be limited.

### Dynamics and Constraints

The motion is planned using a receding horizon scheme with a 12-second prediction horizon and a sampling period $T = 1 \, \text{s}$. The model assumes piecewise constant jerk $\dddot{x}$:

$$\dddot{x}_k = \frac{\ddot{x}_{k+1} - \ddot{x}_k}{T}$$

Integration provides the velocity $\dot{x}$ and position $x$ at each step $k$. The system respects two primary deceleration limits:
- Comfort limit: $\ddot{x}_c = 1.23 \, \text{m/s}^2$
- Safety limit: $\ddot{x}_{max} = 3.70 \, \text{m/s}^2$ (derived from EN 13452-1)

### Lexicographic Optimization

Conflicting objectives are resolved through a lexicographic order. The primary priority is minimizing collision depth $w_k$. The second priority is minimizing the violation $s_k$ of the comfort limit. The final priority is maintaining the nominal speed $\dot{x}_{des} = 11.11 \, \text{m/s}$ (40 km/h) as long as possible.

The implementation includes the sequential solving of these priorities and an approximate single-objective Quadratic Program (QP) using exact $\ell_1$ penalization.

## Results

The following figures reproduce the scenarios discussed in the paper.

### Comfortable Deceleration
Stopping from nominal speed requires approximately 10 seconds to maintain comfort: 1s to ramp to the comfort limit, 8s of constant deceleration, and 1s to ramp back to zero.

![Figure 2](figure_2_comfortable_deceleration.png)

### Obstacle Avoidance
The bus maintains its speed as long as possible before initiating a comfortable deceleration to stop precisely in front of an obstacle.

![Figure 3](figure_3_obstacle.png)

### Safety Priority
When an obstacle appears too close, the bus prioritizes passenger safety by not exceeding the safety deceleration limit, even if a collision is unavoidable.

![Figure 5](figure_5_safety_priority.png)

### Defensive Driving
The system evaluates regions in time-distance space to ensure there is always at least one safe option (either stopping or passing) given potential pedestrian movements.

![Figure 8](figure_8_defensive_regions.png)
![Figure 9](figure_9_defensive_scenario.png)

## Citation

Alexis Mifsud, Matteo Ciocca and Pierre-Brice Wieber, "Comfortable and Safe Decelerations for a Self-Driving Transit Bus", 2021 IEEE International Conference on Robotics and Automation (ICRA).
