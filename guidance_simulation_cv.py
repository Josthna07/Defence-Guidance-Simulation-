
import argparse
import time
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import cv2
import sys

# -----------------------------
# CLI args
# -----------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--video", type=str, default=None, help="Path to video file (optional). If omitted, webcam is used.")
parser.add_argument("--use_pn", action="store_true", help="Use PN guidance for demo. Default uses LQR.")
args = parser.parse_args()

# -----------------------------
# Simulation parameters (default; may be overridden by video FPS)
# -----------------------------
np.random.seed(1)
dt = 0.1         # will be updated to match camera FPS when using video/webcam
max_acc = 10.0
pos_meas_std = 15.0

# Pixel->meter scale (tweak to match your scene)
meters_per_pixel = 2.0   # 1 pixel == 2 meters in simulation world

# -----------------------------
# Helper: tracker creation (CSRT preferred)
# -----------------------------
def create_tracker():
    # tries multiple names depending on OpenCV build
    for name in ("TrackerCSRT_create", "legacy.TrackerCSRT_create",
                 "TrackerKCF_create", "legacy.TrackerKCF_create"):
        try:
            parts = name.split(".")
            if len(parts) == 1:
                tracker = getattr(cv2, parts[0])()
            else:
                mod = getattr(cv2, parts[0])
                tracker = getattr(mod, parts[1])()
            return tracker
        except Exception:
            continue
    raise RuntimeError("No supported OpenCV tracker found. Install opencv-contrib-python.")

# -----------------------------
# Saturate acceleration
# -----------------------------
def saturate_acc(a_vec, max_acc=max_acc):
    mag = np.linalg.norm(a_vec)
    if mag > max_acc:
        return a_vec / mag * max_acc
    return a_vec

# -----------------------------
# Simple Kalman Filter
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
# Guidance laws (PN & LQR)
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

# -----------------------------
# Main: capture + simulation loop with controls
# -----------------------------
def main():
    cap = cv2.VideoCapture(0 if args.video is None else args.video)
    if not cap.isOpened():
        print("Failed to open video source.")
        return

    # get first frame to init tracker and get image size
    ret, frame = cap.read()
    if not ret:
        print("Failed to read from source.")
        cap.release()
        return

    frame_h, frame_w = frame.shape[:2]
    world_width_m = frame_w * meters_per_pixel
    world_height_m = frame_h * meters_per_pixel

    # set dt to camera frame time to keep sim synced with video
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0 or np.isnan(fps):
        fps = 30.0
    global dt
    dt = 1.0 / fps
    print(f"Using FPS={fps:.2f}, dt={dt:.4f} s")

    # Build LQR matrices for this dt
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

    # initial vehicle state (world coords, meters)
    state = np.array([50.0, 50.0, 0.0, 0.0])  # [x(m), y(m), vx, vy]
    kf = SimpleKalman(dt)

    # create tracker and select ROI helper
    tracker = None

    def select_roi_and_init(fr):
        nonlocal tracker
        try:
            cv2.namedWindow("Select ROI", cv2.WINDOW_NORMAL)
            box = cv2.selectROI("Select ROI", fr, fromCenter=False, showCrosshair=True)
        finally:
            # make sure the selectROI window is destroyed
            try:
                cv2.destroyWindow("Select ROI")
            except Exception:
                pass

        if box == (0,0,0,0):
            return None
        # recreate tracker and init
        tracker = create_tracker()
        # convert box to tuple of ints
        bx = tuple(map(int, box))
        try:
            tracker.init(fr, bx)
        except Exception:
            # some tracker impls want float boxes
            tracker.init(fr, tuple(map(float, bx)))
        return bx

    print("Select ROI for target tracking and press ENTER or SPACE (press 'c' to cancel).")
    init_box = select_roi_and_init(frame)
    if init_box is None:
        print("No ROI selected. Exiting.")
        cap.release()
        return

    # storage for plotting later
    states = []
    est_states = []
    measurements = []
    controls = []
    ranges = []
    flight_angles = []
    los_angles = []
    closing_speeds = []   
    tca_list = []         
    threat_levels = [] 

    # conversions
    def pixel_to_world(cx, cy):
        wx = cx * meters_per_pixel
        wy = world_height_m - (cy * meters_per_pixel)
        return np.array([wx, wy])

    def world_to_pixel(wx, wy):
        px = int(wx / meters_per_pixel)
        py = int((world_height_m - wy) / meters_per_pixel)
        return int(px), int(py)

    frame_idx = 0
    paused = False
    start_time = time.time()

    try:
        while True:
            if not paused:
                ret, frame = cap.read()
                if not ret:
                    print("End of stream or failed frame read.")
                    break

            # update tracker if present
            ok = False
            box = None
            if tracker is not None:
                try:
                    ok, box = tracker.update(frame)
                except Exception:
                    ok = False

            if ok:
                x, y, w, h = box
                cx = int(x + w/2)
                cy = int(y + h/2)
                meas_world = pixel_to_world(cx, cy)
                meas = meas_world + np.random.randn(2) * (pos_meas_std * meters_per_pixel * 0.01)
                measurements.append(meas.copy())
                est = kf.step(meas)
                est_states.append(est.copy())
                if args.use_pn:
                    ctrl = pn_guidance(est, meas)
                else:
                    ctrl = lqr_guidance(est, meas)
            else:
                cv2.putText(frame, "TRACKING LOST", (20,30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,0,255), 2)
                if len(measurements) > 0:
                    meas = measurements[-1]
                else:
                    meas = np.array([world_width_m/2, world_height_m/2])
                est = kf.step(meas)
                est_states.append(est.copy())
                if args.use_pn:
                    ctrl = pn_guidance(est, meas)
                else:
                    ctrl = lqr_guidance(est, meas)

            # integrate dynamics if not paused (we still update visuals while paused)
            if not paused:
                a_cmd = ctrl.copy()
                ax, ay = a_cmd
                state[0] += state[2]*dt + 0.5*ax*dt**2
                state[1] += state[3]*dt + 0.5*ay*dt**2
                state[2] += ax*dt
                state[3] += ay*dt

                states.append(state.copy())
                controls.append(a_cmd.copy())

                rel = meas - state[:2]
                r = np.linalg.norm(rel) + 1e-9
                ranges.append(r)

                # flight path & LOS angles
                vx, vy = state[2], state[3]
                flight_angles.append(np.degrees(np.arctan2(vy, vx + 1e-9)))
                los_angles.append(np.degrees(np.arctan2(rel[1], rel[0])))

                # --- NEW: relative kinematics ---
                # relative velocity (target estimate minus vehicle)
                rel_vel = est[2:] - state[2:]
                # closing speed (positive if closing)
                closing = -np.dot(rel_vel, rel / r)
                closing_speeds.append(closing)

                # time to closest approach (linear motion approx.)
                rv2 = np.dot(rel_vel, rel_vel) + 1e-9
                tca = -np.dot(rel, rel_vel) / rv2
                tca_list.append(tca)

                # simple threat index (tweak thresholds as you like)
                if tca > 0 and r < 150 and closing > 5:
                    threat = 2  # HIGH
                elif tca > 0 and r < 300:
                    threat = 1  # MED
                else:
                    threat = 0  # LOW
                threat_levels.append(threat)
            else:
                # when paused, repeat last metrics or set placeholders
                if len(ranges) == 0:
                    ranges.append(np.linalg.norm(meas - state[:2]))
                    flight_angles.append(0.0)
                    los_angles.append(0.0)

            # ------- draw overlays -------
            vis = frame.copy()
            if ok and box is not None:
                p1 = (int(box[0]), int(box[1]))
                p2 = (int(box[0] + box[2]), int(box[1] + box[3]))
                cv2.rectangle(vis, p1, p2, (0,255,0), 2)
                cv2.circle(vis, (cx, cy), 4, (0,0,255), -1)

            vx_pix, vy_pix = world_to_pixel(state[0], state[1])
            cv2.circle(vis, (vx_pix, vy_pix), 6, (255,0,0), -1)
            cv2.line(vis, (vx_pix, vy_pix),
                     (int(vx_pix + state[2]*0.5), int(vy_pix - state[3]*0.5)),
                     (255,0,0), 2)
            tx_pix, ty_pix = world_to_pixel(meas[0], meas[1])
            cv2.line(vis, (vx_pix, vy_pix), (tx_pix, ty_pix), (0,255,255), 1)

            latest_range = ranges[-1] if len(ranges) > 0 else np.linalg.norm(meas - state[:2])
            latest_fpa = flight_angles[-1] if len(flight_angles) > 0 else 0.0
            latest_los = los_angles[-1] if len(los_angles) > 0 else 0.0
            cv2.putText(vis, f"Range: {latest_range:.1f} m", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
            cv2.putText(vis, f"FPA: {latest_fpa:.1f} deg", (10,60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
            cv2.putText(vis, f"LOS: {latest_los:.1f} deg", (10,90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
            latest_closing = closing_speeds[-1] if len(closing_speeds)>0 else 0.0
            latest_tca = tca_list[-1] if len(tca_list)>0 else 0.0
            latest_threat = threat_levels[-1] if len(threat_levels)>0 else 0

            cv2.putText(vis, f"Closing: {latest_closing:.1f} m/s", (10,120),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
            cv2.putText(vis, f"TCA: {latest_tca:.1f} s", (10,150),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

            threat_str = ["LOW","MED","HIGH"][latest_threat]
            threat_color = [(0,255,0),(0,255,255),(0,0,255)][latest_threat]
            cv2.putText(vis, f"Threat: {threat_str}", (10,180),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, threat_color, 2)
            cv2.putText(vis, f"Frame: {frame_idx}", (10, frame.shape[0]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1)
            if paused:
                cv2.putText(vis, "PAUSED - press P to resume", (10, frame.shape[0]//2), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)

            cv2.imshow("Tracking + Guidance (P pause, T reselect ROI, Q quit)", vis)
            frame_idx += 1

            # key handling
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), 27):  # q or ESC
                print("Quit requested.")
                break
            elif key == ord('p'):
                paused = not paused
                if paused:
                    print("Paused. Press P to resume, T to reselect ROI, or Q to quit.")
                else:
                    print("Resumed.")
            elif key == ord('t'):
                # reselect ROI using the most recent frame
                paused = True
                print("Re-select ROI: draw box and press ENTER/SPACE. Press 'c' to cancel.")
                new_box = select_roi_and_init(frame)
                if new_box is None:
                    print("ROI reselect canceled. Keeping previous tracker (if any).")
                else:
                    print(f"New ROI selected: {new_box}")
                paused = False

            # stop if vehicle close to target
            if len(ranges) > 0 and ranges[-1] < 5.0:
                print("Intercept achieved (within 5 m).")
                break

            # if using a video file, optionally respect its natural framerate (already dt set)
            # and allow window responsiveness. loop continues

    finally:
        # guaranteed cleanup
        try:
            cap.release()
        except Exception:
            pass
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass

    # -----------------------------
    # Post-run plotting & summary (same as before)
    # -----------------------------
    states_a = np.array(states) if len(states)>0 else np.zeros((0,4))
    est_a = np.array(est_states) if len(est_states)>0 else np.zeros((0,4))
    measurements_a = np.array(measurements) if len(measurements)>0 else np.zeros((0,2))
    controls_a = np.array(controls) if len(controls)>0 else np.zeros((0,2))
    ranges_a = np.array(ranges) if len(ranges)>0 else np.zeros((0,))
    fp_a = np.array(flight_angles) if len(flight_angles)>0 else np.zeros((0,))
    los_a = np.array(los_angles) if len(los_angles)>0 else np.zeros((0,))
    times = np.arange(len(states_a)) * dt
    closing_a = np.array(closing_speeds) if len(closing_speeds)>0 else np.zeros((0,))
    tca_a = np.array(tca_list) if len(tca_list)>0 else np.zeros((0,))
    threat_a = np.array(threat_levels) if len(threat_levels)>0 else np.zeros((0,), dtype=int)

    # Trajectories (world coords)
    plt.figure(figsize=(8,6))
    if states_a.shape[0] > 0:
        plt.plot(states_a[:,0], states_a[:,1], label="Vehicle")
    if measurements_a.shape[0] > 0:
        plt.scatter(measurements_a[:,0], measurements_a[:,1], s=8, label="Measured Target")
    plt.xlabel("X (m)")
    plt.ylabel("Y (m)")
    plt.title("Trajectories (world coords)")
    plt.legend()
    plt.grid(True)
    if states_a.shape[0] > 0 or measurements_a.shape[0] > 0:
        plt.axis('equal')
    plt.savefig("trajectories_cv_gui.png", dpi=200)
    plt.show()

    # Range (distance to measured target)
    plt.figure(figsize=(10,4))
    if ranges_a.size > 0:
        plt.plot(times[:len(ranges_a)], ranges_a, label="Range (m)")
    plt.xlabel("Time (s)")
    plt.ylabel("Range (m)")
    plt.title("Range vs Time")
    plt.grid(True)
    plt.savefig("range_cv_gui.png", dpi=200)
    plt.show()

    # Kalman filter performance: measured vs estimated target position
    if measurements_a.shape[0] > 0 and est_a.shape[0] > 0:
        plt.figure(figsize=(10,4))
        plt.plot(times[:len(measurements_a)], measurements_a[:,0], label="meas x", alpha=0.6)
        plt.plot(times[:len(est_a)],          est_a[:,0],          label="KF x",   alpha=0.9)
        plt.xlabel("Time (s)")
        plt.ylabel("X position (m)")
        plt.title("Measured vs Kalman-estimated X")
        plt.legend()
        plt.grid(True)
        plt.savefig("kf_x_performance.png", dpi=200)
        plt.show()

        # position error magnitude
        n = min(len(measurements_a), len(est_a))
        pos_err = np.linalg.norm(measurements_a[:n] - est_a[:n,:2], axis=1)
        plt.figure(figsize=(10,4))
        plt.plot(times[:n], pos_err)
        plt.xlabel("Time (s)")
        plt.ylabel("Position error (m)")
        plt.title("Kalman Filter Position Error")
        plt.grid(True)
        plt.savefig("kf_error_cv_gui.png", dpi=200)
        plt.show()

    # Angles
    plt.figure(figsize=(10,5))
    if fp_a.size > 0:
        plt.plot(times[:len(fp_a)], fp_a, label="Flight Path Angle (deg)")
    if los_a.size > 0:
        plt.plot(times[:len(los_a)], los_a, '--', label="LOS Angle (deg)")
    plt.xlabel("Time (s)")
    plt.ylabel("Angle (deg)")
    plt.title("FPA vs LOS")
    plt.legend()
    plt.grid(True)
    plt.savefig("angles_cv_gui.png", dpi=200)
    plt.show()

    #speed vs time
    plt.figure(figsize=(10,4))
    if closing_a.size > 0:
        plt.plot(times[:len(closing_a)], closing_a)
    plt.xlabel("Time (s)")
    plt.ylabel("Closing speed (m/s)")
    plt.title("Closing Speed vs Time")
    plt.grid(True)
    plt.savefig("closing_speed_cv_gui.png", dpi=200)
    plt.show()

    #tca vs time
    plt.figure(figsize=(10,4))
    if tca_a.size > 0:
        plt.plot(times[:len(tca_a)], tca_a)
    plt.xlabel("Time (s)")
    plt.ylabel("Time to Closest Approach (s)")
    plt.title("TCA vs Time")
    plt.grid(True)
    plt.savefig("tca_cv_gui.png", dpi=200)
    plt.show()

    # Final summary
    min_range = float(np.min(ranges_a)) if ranges_a.size>0 else np.nan
    intercept_time = frame_idx * dt
    mean_closing = float(np.mean(closing_a)) if closing_a.size>0 else np.nan

    final_summary = {
        "final_x": float(states_a[-1,0]) if states_a.shape[0]>0 else 0.0,
        "final_y": float(states_a[-1,1]) if states_a.shape[0]>0 else 0.0,
        "final_range_m": float(ranges_a[-1]) if ranges_a.shape[0]>0 else np.nan,
        "min_range_m": min_range,
        "intercept_time_s": intercept_time,
        "mean_closing_mps": mean_closing,
        "frames": int(frame_idx)
    }
    df = pd.DataFrame([final_summary])
    print("\nSimulation+CV Summary:")
    print(df.to_string(index=False))
    print("\nSaved plots: trajectories_cv_gui.png, range_cv_gui.png, angles_cv_gui.png")
    df.to_csv("run_summary.csv", index=False)
    print("Saved run summary to run_summary.csv")

if __name__ == "__main__":
    main()
