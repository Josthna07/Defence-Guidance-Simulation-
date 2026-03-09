
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# -----------------------------
# Simulation parameters
# -----------------------------
np.random.seed(1)
dt = 0.1
T = 120.0
steps = int(T / dt)
time = np.linspace(0, T, steps)

max_acc = 10.0
pos_meas_std = 15.0

target = np.array([800.0, 1200.0])  # Stationary target

x0 = np.array([0.0, 0.0, 0.0, 0.0])  # [x,y,vx,vy]

def saturate_acc(a_vec, max_acc=max_acc):
    mag = np.linalg.norm(a_vec)
    if mag > max_acc:
        return a_vec / mag * max_acc
    return a_vec

# -----------------------------
# Kalman Filter
# -----------------------------
class SimpleKalman:
    def __init__(self, dt, pos_var=pos_meas_std**2, process_var=1.0):
        self.dt = dt
        self.F = np.array([[1, 0, dt, 0],
                           [0, 1, 0, dt],
                           [0, 0, 1, 0],
                           [0, 0, 0, 1]])
        self.B = np.array([[0.5*dt*dt, 0],
                           [0, 0.5*dt*dt],
                           [dt, 0],
                           [0, dt]])
        self.H = np.array([[1, 0, 0, 0],
                           [0, 1, 0, 0]])
        self.Q = process_var * np.eye(4)
        self.R = pos_var * np.eye(2)
        self.x = np.zeros(4)
        self.P = np.eye(4) * 1000.0

    def predict(self, u=np.zeros(2)):
        self.x = self.F @ self.x + self.B @ u
        self.P = self.F @ self.P @ self.F.T + self.Q

    def update(self, z):
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        y = z - self.H @ self.x
        self.x = self.x + K @ y
        I = np.eye(len(self.P))
        self.P = (I - K @ self.H) @ self.P

    def step(self, z, u=np.zeros(2)):
        self.predict(u)
        self.update(z)
        return self.x.copy()

# -----------------------------
# Guidance Laws
# -----------------------------
def pn_guidance(state, target, N=3.0):
    pos = state[:2]
    vel = state[2:]
    rel = target - pos
    rel_dist = np.linalg.norm(rel) + 1e-9

    los = rel / rel_dist
    closing_velocity = -np.dot(vel, los)
    los_rate = (rel[0]*vel[1] - rel[1]*vel[0]) / (rel_dist**2 + 1e-9)
    a_lat = N * closing_velocity * los_rate
    perp = np.array([-los[1], los[0]])
    a_cmd = a_lat * perp
    a_cmd += 0.01 * rel
    return saturate_acc(a_cmd)

def dlqr(A, B, Q, R, max_iter=500, tol=1e-9):
    X = Q.copy()
    for _ in range(max_iter):
        Xn = A.T @ X @ A - A.T @ X @ B @ \
            np.linalg.inv(R + B.T @ X @ B) @ B.T @ X @ A + Q
        if np.allclose(X, Xn, atol=tol):
            X = Xn
            break
        X = Xn
    K = np.linalg.inv(R + B.T @ X @ B) @ (B.T @ X @ A)
    return K

Ad = np.array([[1, 0, dt, 0],
               [0, 1, 0, dt],
               [0, 0, 1, 0],
               [0, 0, 0, 1]])
Bd = np.array([[0.5*dt*dt, 0],
               [0, 0.5*dt*dt],
               [dt, 0],
               [0, dt]])
Q = np.diag([2000.0, 2000.0, 50.0, 50.0])
R = np.diag([1.0, 1.0])
K_lqr = dlqr(Ad, Bd, Q, R)

def lqr_guidance(est_state, target):
    pos = est_state[:2]
    vel = est_state[2:]
    err = np.array([pos[0]-target[0], pos[1]-target[1], vel[0], vel[1]])
    u = -K_lqr @ err
    return saturate_acc(u)

# -----------------------------
# Simulation Engine with Aerospace Metrics
# -----------------------------
def simulate_guidance(guidance_func, name="Guidance", use_kalman=False):
    state = x0.copy()
    states, est_states, measurements, controls = [], [], [], []

    ranges, flight_angles, los_angles = [], [], []  
    closing_speeds = []     
    tca_list = []           
    threat_levels = []  

    kf = SimpleKalman(dt) if use_kalman else None

    for t in time:
        pos = state[:2].copy()
        meas = pos + np.random.randn(2) * pos_meas_std
        measurements.append(meas.copy())

        if use_kalman:
            est = kf.step(meas)
            est_states.append(est.copy())
            ctrl = guidance_func(est, target)
        else:
            est_states.append(state.copy())
            ctrl = guidance_func(state, target)

        a_cmd = ctrl.copy()
        ax, ay = a_cmd

        # Integrate dynamics
        state[0] += state[2]*dt + 0.5*ax*dt**2
        state[1] += state[3]*dt + 0.5*ay*dt**2
        state[2] += ax*dt
        state[3] += ay*dt

        states.append(state.copy())
        controls.append(a_cmd)

        # ---------------- Aerospace Metrics ----------------
        rel = target - pos
        r = np.linalg.norm(rel) + 1e-9
        ranges.append(r)

        # FPA and LOS
        vx, vy = state[2], state[3]
        flight_angles.append(np.degrees(np.arctan2(vy, vx + 1e-9)))
        los_angles.append(np.degrees(np.arctan2(rel[1], rel[0])))

        # ---- NEW: Relative velocity (uses est KF state if available) ----
        if use_kalman:
            rel_vel = est[2:] - state[2:]
        else:
            rel_vel = -state[2:]     # target is stationary

        # Closing speed (+ means closing in)
        closing = -np.dot(rel_vel, rel / r)
        closing_speeds.append(closing)

        # Linear Time-to-Closest Approach
        rv2 = np.dot(rel_vel, rel_vel) + 1e-9
        tca = -np.dot(rel, rel_vel) / rv2
        tca_list.append(tca)

        # ---- NEW: Threat Level ----
        if tca > 0 and r < 150 and closing > 5:
            threat = 2  # HIGH
        elif tca > 0 and r < 300:
            threat = 1  # MED
        else:
            threat = 0  # LOW
        threat_levels.append(threat)

        if np.linalg.norm(state[:2] - target) < 5.0:
            break

    return {
        "name": name,
        "states": np.array(states),
        "est_states": np.array(est_states),
        "measurements": np.array(measurements),
        "controls": np.array(controls),
        "ranges": np.array(ranges),
        "flight_angles": np.array(flight_angles),
        "los_angles": np.array(los_angles),
        "closing_speeds": np.array(closing_speeds),
        "tca": np.array(tca_list),
        "threat": np.array(threat_levels)
    }

# -----------------------------
# Run Simulations
# -----------------------------
sim_pn = simulate_guidance(lambda s, t: pn_guidance(s, t, N=4.0),
                           "Proportional Navigation",
                           use_kalman=True)

sim_lqr = simulate_guidance(lqr_guidance,
                            "LQR Optimal Guidance",
                            use_kalman=True)

# -----------------------------
# Plots
# -----------------------------
plt.figure(figsize=(9,7))
plt.plot(sim_pn['states'][:,0], sim_pn['states'][:,1], label='PN')
plt.plot(sim_lqr['states'][:,0], sim_lqr['states'][:,1], label='LQR')
plt.scatter([target[0]], [target[1]], marker='x', s=100, label='Target')
plt.title("Trajectories to Target")
plt.xlabel("X (m)")
plt.ylabel("Y (m)")
plt.legend()
plt.grid(True)
plt.axis('equal')
plt.savefig("trajectories.png", dpi=200)
plt.show()

# Position Error
pn_err = sim_pn['ranges']
lqr_err = sim_lqr['ranges']

plt.figure(figsize=(10,4))
plt.plot(np.arange(len(pn_err))*dt, pn_err, label='PN')
plt.plot(np.arange(len(lqr_err))*dt, lqr_err, label='LQR')
plt.xlabel("Time (s)")
plt.ylabel("Distance to Target (m)")
plt.title("Position Error (Range) vs Time")
plt.grid(True)
plt.legend()
plt.savefig("position_error.png", dpi=200)
plt.show()

# Range Plot
plt.figure(figsize=(10,4))
plt.plot(np.arange(len(sim_pn['ranges']))*dt, sim_pn['ranges'], label='PN')
plt.plot(np.arange(len(sim_lqr['ranges']))*dt, sim_lqr['ranges'], label='LQR')
plt.title("Range to Target")
plt.xlabel("Time (s)")
plt.ylabel("Range (m)")
plt.grid(True)
plt.legend()
plt.savefig("range_plot.png", dpi=200)
plt.show()

# Flight Path Angle vs LOS
plt.figure(figsize=(10,5))
plt.plot(np.arange(len(sim_pn['flight_angles']))*dt, sim_pn['flight_angles'], label='FPA (PN)')
plt.plot(np.arange(len(sim_pn['los_angles']))*dt, sim_pn['los_angles'], '--', label='LOS (PN)')
plt.title("Flight Path Angle vs LOS Angle (PN)")
plt.xlabel("Time (s)")
plt.ylabel("Angle (deg)")
plt.grid(True)
plt.legend()
plt.savefig("angles_plot.png", dpi=200)
plt.show()

#closing speed vs time
plt.figure(figsize=(10,4))
plt.plot(np.arange(len(sim_pn['closing_speeds']))*dt, sim_pn['closing_speeds'], label='PN')
plt.plot(np.arange(len(sim_lqr['closing_speeds']))*dt, sim_lqr['closing_speeds'], label='LQR')
plt.title("Closing Speed vs Time")
plt.xlabel("Time (s)")
plt.ylabel("Closing Speed (m/s)")
plt.grid(True)
plt.legend()
plt.savefig("closing_speed_plot.png", dpi=200)
plt.show()

#tca vs time
plt.figure(figsize=(10,4))
plt.plot(np.arange(len(sim_pn['tca']))*dt, sim_pn['tca'], label='PN')
plt.plot(np.arange(len(sim_lqr['tca']))*dt, sim_lqr['tca'], label='LQR')
plt.title("Time-to-Closest-Approach vs Time")
plt.xlabel("Time (s)")
plt.ylabel("TCA (seconds)")
plt.grid(True)
plt.legend()
plt.savefig("tca_plot.png", dpi=200)
plt.show()

#threatlevel vs time
plt.figure(figsize=(10,3))
plt.step(np.arange(len(sim_pn['threat']))*dt, sim_pn['threat'], where='post', label='PN')
plt.step(np.arange(len(sim_lqr['threat']))*dt, sim_lqr['threat'], where='post', label='LQR')
plt.title("Threat Level vs Time")
plt.xlabel("Time (s)")
plt.ylabel("Threat Level (0=Low,1=Med,2=High)")
plt.grid(True)
plt.legend()
plt.savefig("threat_plot.png", dpi=200)
plt.show()

# -----------------------------
# Final Summary
# -----------------------------
df = pd.DataFrame({
    "time": np.arange(len(sim_pn['ranges'])) * dt,
    "range": sim_pn['ranges'],
    "flight_angle": sim_pn['flight_angles'],
    "los_angle": sim_pn['los_angles'],
    "closing_speed": sim_pn['closing_speeds'],
    "tca": sim_pn['tca'],
    "threat": sim_pn['threat']
})

df.to_csv("simulation_log_pn.csv", index=False)
print("Saved PN detailed log to simulation_log_pn.csv")

df_lqr = pd.DataFrame({
    "time": np.arange(len(sim_lqr['ranges'])) * dt,
    "range": sim_lqr['ranges'],
    "flight_angle": sim_lqr['flight_angles'],
    "los_angle": sim_lqr['los_angles'],
    "closing_speed": sim_lqr['closing_speeds'],
    "tca": sim_lqr['tca'],
    "threat": sim_lqr['threat']
})
df_lqr.to_csv("simulation_log_lqr.csv", index=False)
print("Saved LQR detailed log to simulation_log_lqr.csv")

print("\nSimulation Completed ✅")
print("Plots saved:\n"
      " - trajectories.png\n"
      " - position_error.png\n"
      " - range_plot.png\n"
      " - angles_plot.png\n")
