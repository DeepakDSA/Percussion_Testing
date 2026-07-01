#!/usr/bin/env python3
"""
Advanced Post-Processing & Analytics Framework
For 6-DOF Motion and Structural Dynamics Analysis

This script implements an advanced analytics layer that processes CSV pose files,
computes kinematic quantities (velocity, acceleration), extracts vibration properties
(FFT, damping, amplitude), evaluates stability/uncertainty, detects anomalies,
and outputs publication-grade engineering visualizations.
"""

import os
import json
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, welch
from scipy.spatial.transform import Rotation as R

def parse_arguments():
    parser = argparse.ArgumentParser(description="Advanced Motion & Vibration Analytics Engine")
    parser.add_argument(
        "--csv", 
        type=str, 
        default="data/output/mirror_charuco_pose.csv", 
        help="Path to input pose CSV file"
    )
    parser.add_argument(
        "--outdir", 
        type=str, 
        default="data/output", 
        help="Directory to save plots and reports"
    )
    parser.add_argument(
        "--cutoff-freq", 
        type=float, 
        default=10.0, 
        help="Cutoff frequency for kinematic low-pass filtering (Hz)"
    )
    parser.add_argument(
        "--source",
        type=str,
        default="fused",
        choices=["fused", "real", "mirror"],
        help="Pose source to analyze: 'fused' (mirror-stereo), 'real' (single-camera), or 'mirror'"
    )
    return parser.parse_args()

def load_and_preprocess_data(csv_path, source="fused"):
    print(f"[*] Loading dataset: {csv_path}")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV file not found: {csv_path}")
        
    df = pd.read_csv(csv_path)
    
    # Identify format and map columns
    cols = df.columns
    if "time" in cols and "fused_x" in cols:
        if source == "real":
            print("[+] Pose Source: Single Camera (REAL VIEW)")
            df = df.rename(columns={"time": "t", "real_tx": "x", "real_ty": "y", "real_tz": "z",
                                    "real_valid": "valid"})
            # Convert rotation vector to euler angles
            rvecs = df[["real_rx", "real_ry", "real_rz"]].to_numpy()
            eulers = []
            for rvec in rvecs:
                if np.linalg.norm(rvec) == 0:
                    eulers.append([0.0, 0.0, 0.0])
                else:
                    R_mat = R.from_rotvec(rvec).as_matrix()
                    euler = R.from_matrix(R_mat).as_euler('xyz', degrees=True)
                    eulers.append(euler)
            eulers = np.array(eulers)
            df["roll"] = eulers[:, 0]
            df["pitch"] = eulers[:, 1]
            df["yaw"] = eulers[:, 2]
        elif source == "mirror":
            print("[+] Pose Source: Mirror Reflection (MIRROR VIEW)")
            df = df.rename(columns={"time": "t", "mirror_tx": "x", "mirror_ty": "y", "mirror_tz": "z",
                                    "mirror_valid": "valid"})
            # Convert rotation vector to euler angles
            rvecs = df[["mirror_rx", "mirror_ry", "mirror_rz"]].to_numpy()
            eulers = []
            for rvec in rvecs:
                if np.linalg.norm(rvec) == 0:
                    eulers.append([0.0, 0.0, 0.0])
                else:
                    R_mat = R.from_rotvec(rvec).as_matrix()
                    euler = R.from_matrix(R_mat).as_euler('xyz', degrees=True)
                    eulers.append(euler)
            eulers = np.array(eulers)
            df["roll"] = eulers[:, 0]
            df["pitch"] = eulers[:, 1]
            df["yaw"] = eulers[:, 2]
        else:
            print("[+] Pose Source: Fused Triangulated Stereo Pose")
            df = df.rename(columns={"time": "t", "fused_x": "x", "fused_y": "y", "fused_z": "z",
                                    "fused_roll": "roll", "fused_pitch": "pitch", "fused_yaw": "yaw",
                                    "fused_valid": "valid"})
        # Keep raw camera coordinates if present for baseline calculation
        has_stereo_cameras = all(c in cols for c in ["real_tx", "real_ty", "real_tz", "mirror_tx", "mirror_ty", "mirror_tz"])
    elif "timestamp" in cols and "board_x" in cols:
        print("[+] Format identified: Motion System (Board + Hammer Tip)")
        df = df.rename(columns={"timestamp": "t", "board_x": "x", "board_y": "y", "board_z": "z",
                                "board_roll": "roll", "board_pitch": "pitch", "board_yaw": "yaw"})
        df["valid"] = (df["x"] != 0.0).astype(int)
        has_stereo_cameras = False
    else:
        # Generic CSV format
        print("[!] Format unidentified. Attempting fallback mapping.")
        time_col = [c for c in cols if "time" in c.lower()][0]
        x_col = [c for c in cols if c.endswith("_x") or c == "x"][0]
        y_col = [c for c in cols if c.endswith("_y") or c == "y"][0]
        z_col = [c for c in cols if c.endswith("_z") or c == "z"][0]
        roll_col = [c for c in cols if "roll" in c.lower() or "rx" in c.lower()][0]
        pitch_col = [c for c in cols if "pitch" in c.lower() or "ry" in c.lower()][0]
        yaw_col = [c for c in cols if "yaw" in c.lower() or "rz" in c.lower()][0]
        
        df = df.rename(columns={time_col: "t", x_col: "x", y_col: "y", z_col: "z",
                                roll_col: "roll", pitch_col: "pitch", yaw_col: "yaw"})
        df["valid"] = 1
        has_stereo_cameras = False

    # Filter invalid frames
    initial_len = len(df)
    df = df[df["valid"] == 1].copy()
    
    # Handle zero coordinates
    df = df[(df["x"] != 0) | (df["y"] != 0) | (df["z"] != 0)].copy()
    
    # Check if timestamps are low precision (i.e. high duplicate rate due to scientific notation rounding)
    unique_t = df["t"].nunique()
    if unique_t < 0.1 * len(df):
        print("[!] Low precision timestamps detected (high duplicate rate). Reconstructing uniform time vector assuming 30 FPS.")
        df = df.sort_index() # Keep frame order
        df["t"] = np.arange(len(df)) * (1.0 / 30.0)
    else:
        # Drop actual duplicates and sort by timestamp
        df = df.drop_duplicates(subset=["t"]).copy()
        df = df.sort_values(by="t").copy()
    filtered_len = len(df)
    
    print(f"[+] Loaded {filtered_len} valid frames (dropped {initial_len - filtered_len} invalid/duplicate frames)")
    if filtered_len < 10:
        raise ValueError("Insufficient valid frames in CSV for analytics processing.")
        
    # Standardize time to start at 0
    df["t_raw"] = df["t"]
    df["t"] = df["t"] - df["t"].iloc[0]
    
    return df, has_stereo_cameras

def butter_lowpass_filter(data, cutoff, fs, order=4):
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    if normal_cutoff >= 0.99:
        # Cutoff too high relative to Nyquist, skip filtering
        return data
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    # Handle small data length
    padlen = min(3 * max(len(b), len(a)), len(data) - 1)
    if padlen < 5:
        return data
    return filtfilt(b, a, data, padlen=padlen)

def compute_kinematics(df, cutoff_freq=10.0):
    """
    Compute velocity and acceleration using central difference formulas and Butterworth filtering.
    """
    t = df["t"].to_numpy()
    pos = df[["x", "y", "z"]].to_numpy()
    
    n_samples = len(df)
    dt = np.diff(t)
    mean_dt = np.mean(dt)
    fs = 1.0 / mean_dt
    print(f"[*] Sampling frequency estimated at {fs:.2f} Hz (mean dt: {mean_dt*1000:.1f} ms)")
    
    # Central difference for velocity
    vel = np.zeros_like(pos)
    # Boundaries (forward/backward)
    vel[0] = (pos[1] - pos[0]) / dt[0]
    vel[-1] = (pos[-1] - pos[-2]) / dt[-1]
    # Interior (central difference)
    for i in range(1, n_samples - 1):
        vel[i] = (pos[i+1] - pos[i-1]) / (t[i+1] - t[i-1])
        
    # Central difference for acceleration
    acc = np.zeros_like(vel)
    acc[0] = (vel[1] - vel[0]) / dt[0]
    acc[-1] = (vel[-1] - vel[-2]) / dt[-1]
    for i in range(1, n_samples - 1):
        acc[i] = (vel[i+1] - vel[i-1]) / (t[i+1] - t[i-1])
        
    # Apply Butterworth filter to remove high-frequency differentiator noise
    vel_filtered = np.zeros_like(vel)
    acc_filtered = np.zeros_like(acc)
    
    for axis in range(3):
        vel_filtered[:, axis] = butter_lowpass_filter(vel[:, axis], cutoff_freq, fs)
        acc_filtered[:, axis] = butter_lowpass_filter(acc[:, axis], cutoff_freq, fs)
        
    df["vx_est"] = vel_filtered[:, 0]
    df["vy_est"] = vel_filtered[:, 1]
    df["vz_est"] = vel_filtered[:, 2]
    
    df["ax_est"] = acc_filtered[:, 0]
    df["ay_est"] = acc_filtered[:, 1]
    df["az_est"] = acc_filtered[:, 2]
    
    return df, fs

def analyze_vibrations(df, fs):
    """
    Perform FFT frequency analysis and estimate structural damping using the Half-Power Bandwidth.
    """
    t = df["t"].to_numpy()
    # Detrend position to isolate vibration from steady state or drift
    xyz = df[["x", "y", "z"]].to_numpy()
    mean_xyz = np.mean(xyz, axis=0)
    detrended = xyz - mean_xyz
    
    # Also detrend using a high-pass filter if necessary, but linear detrend is robust for short sequences
    for i in range(3):
        detrended[:, i] = detrended[:, i] - np.polyval(np.polyfit(t, detrended[:, i], 1), t)
        
    df["x_vib"] = detrended[:, 0]
    df["y_vib"] = detrended[:, 1]
    df["z_vib"] = detrended[:, 2]
    
    n_fft = len(df)
    freqs = np.fft.rfftfreq(n_fft, d=1.0/fs)
    
    fft_results = {}
    damping_ratios = {}
    dominant_frequencies = {}
    amplitude_peak_to_peak = {}
    amplitude_rms = {}
    
    axes = ["x", "y", "z"]
    for i, ax_name in enumerate(axes):
        sig = detrended[:, i]
        
        # Calculate amplitude statistics
        amp_p2p = np.max(sig) - np.min(sig)
        amp_rms = np.sqrt(np.mean(sig**2))
        amplitude_peak_to_peak[ax_name] = amp_p2p
        amplitude_rms[ax_name] = amp_rms
        
        # FFT computation
        fft_vals = np.fft.rfft(sig)
        psd = (np.abs(fft_vals)**2) / (fs * n_fft)
        
        # Find dominant frequency
        # Ignore extremely low frequencies (<0.5 Hz) to avoid DC residuals
        valid_idx = freqs >= 0.5
        if not np.any(valid_idx):
            dominant_freq = 0.0
            damping_ratio = 0.0
        else:
            sub_freqs = freqs[valid_idx]
            sub_psd = psd[valid_idx]
            max_idx = np.argmax(sub_psd)
            dominant_freq = sub_freqs[max_idx]
            
            # Half-power Bandwidth estimation for damping
            # Find frequencies where power drops to half of peak power (PSD_peak / 2)
            peak_val = sub_psd[max_idx]
            half_power = peak_val / 2.0
            
            # Find frequency left (f1) and right (f2) of the peak
            # Interpolate for precision
            left_idx = np.where((sub_freqs < dominant_freq) & (sub_psd < half_power))[0]
            right_idx = np.where((sub_freqs > dominant_freq) & (sub_psd < half_power))[0]
            
            if len(left_idx) > 0 and len(right_idx) > 0:
                f1_idx = left_idx[-1]
                # interpolate f1
                f1 = sub_freqs[f1_idx] + (half_power - sub_psd[f1_idx]) * (sub_freqs[f1_idx+1] - sub_freqs[f1_idx]) / (sub_psd[f1_idx+1] - sub_psd[f1_idx] + 1e-12)
                
                f2_idx = right_idx[0]
                # interpolate f2
                f2 = sub_freqs[f2_idx-1] + (half_power - sub_psd[f2_idx-1]) * (sub_freqs[f2_idx] - sub_freqs[f2_idx-1]) / (sub_psd[f2_idx] - sub_psd[f2_idx-1] + 1e-12) if f2_idx < len(sub_freqs) else sub_freqs[-1]
                
                damping_ratio = (f2 - f1) / (2.0 * dominant_freq + 1e-12)
            else:
                damping_ratio = 0.0
                
        fft_results[ax_name] = {"freqs": freqs.tolist(), "psd": psd.tolist()}
        damping_ratios[ax_name] = float(damping_ratio)
        dominant_frequencies[ax_name] = float(dominant_freq)
        
    return df, fft_results, dominant_frequencies, damping_ratios, amplitude_peak_to_peak, amplitude_rms

def analyze_stability_and_uncertainty(df, raw_df, has_stereo_cameras):
    """
    Perform 3D pose stability analysis using covariance ellipsoids.
    Propagate geometric uncertainty if virtual-stereo poses are available.
    """
    xyz = df[["x", "y", "z"]].to_numpy()
    cov_pos = np.cov(xyz.T) # 3x3 covariance matrix
    
    # Calculate eigenvalues and eigenvectors of covariance matrix for uncertainty ellipsoid
    eigenvals, eigenvecs = np.linalg.eigh(cov_pos)
    
    # Spherical error probable (SEP) and circular error probable (CEP) for horizontal stability
    std_devs = np.std(xyz, axis=0)
    cep_2d = 0.589 * (std_devs[0] + std_devs[1]) # horizontal plane error radius
    sep_3d = 0.83 * (std_devs[0] + std_devs[1] + std_devs[2]) # 3D spherical error radius
    
    stability_metrics = {
        "covariance_matrix": cov_pos.tolist(),
        "std_x": float(std_devs[0]),
        "std_y": float(std_devs[1]),
        "std_z": float(std_devs[2]),
        "cep_2d_horizontal": float(cep_2d),
        "sep_3d_spherical": float(sep_3d),
        "ellipsoid_semi_axes": np.sqrt(np.abs(eigenvals)).tolist(),
        "ellipsoid_eigenvectors": eigenvecs.tolist()
    }
    
    # Geometric baseline calculation if virtual mirror setup is active
    stereo_info = {}
    if has_stereo_cameras and "real_tx" in raw_df.columns:
        # Extract real and mirror translations
        r_t = raw_df[["real_tx", "real_ty", "real_tz"]].to_numpy()
        m_t = raw_df[["mirror_tx", "mirror_ty", "mirror_tz"]].to_numpy()
        
        # Filter valid rows where both are non-zero
        valid_idx = (np.linalg.norm(r_t, axis=1) > 0) & (np.linalg.norm(m_t, axis=1) > 0)
        if np.any(valid_idx):
            mean_real_t = np.mean(r_t[valid_idx], axis=0)
            mean_mirror_t = np.mean(m_t[valid_idx], axis=0)
            
            # Baseline is distance between camera centers.
            # For virtual camera in mirror setup:
            # Center of real camera is (0,0,0) in camera frame.
            # The relative translation tvec is the position of marker.
            # In our setup, the physical camera is at (0,0,0) and the virtual camera is reflected.
            # The baseline is the distance between the real and reflected camera centers.
            # In the mirror geometry, R_mirror = I - 2nn^T, t_mirror = R_mirror * (t_real - p0) + p0.
            # The virtual camera center in the real camera frame is:
            # C_virtual = 2 * (dot(p0 - C_real, n)) * n = 2 * (dot(p0, n)) * n
            # Let's check mirror plane in C++ config or estimate from data.
            # As a proxy, the distance between raw detected marker translations represents baseline.
            base_dist = np.linalg.norm(mean_real_t - mean_mirror_t)
            stereo_info = {
                "estimated_marker_separation_in_views": float(base_dist),
                "triangulation_dilution_of_precision": float(std_devs[2] / (np.sqrt(std_devs[0]**2 + std_devs[1]**2) + 1e-6))
            }
            print(f"[+] Estimated average marker separation between real & mirror views: {base_dist:.4f} m")
            
    return stability_metrics, stereo_info

def detect_anomalies(df, fs):
    """
    Detect vibration anomalies (shaking anomalies, impacts, or frame drops) 
    using rolling acceleration Z-score.
    """
    acc_mag = np.linalg.norm(df[["ax_est", "ay_est", "az_est"]].to_numpy(), axis=1)
    
    # Compute rolling Z-score
    window = int(0.5 * fs) # 0.5s window
    if window < 3:
        window = 3
        
    rolling_mean = pd.Series(acc_mag).rolling(window, center=True, min_periods=1).mean().to_numpy()
    rolling_std = pd.Series(acc_mag).rolling(window, center=True, min_periods=1).std().fillna(1e-6).to_numpy()
    
    z_scores = (acc_mag - rolling_mean) / (rolling_std + 1e-6)
    
    anomaly_indices = np.where(np.abs(z_scores) > 3.0)[0]
    anomaly_times = df["t"].iloc[anomaly_indices].to_list()
    anomaly_magnitudes = acc_mag[anomaly_indices].tolist()
    
    anomalies = []
    # Cluster contiguous anomalies for clean logging
    if len(anomaly_times) > 0:
        cluster_start = anomaly_times[0]
        prev_time = anomaly_times[0]
        max_mag = anomaly_magnitudes[0]
        
        for t_val, mag in zip(anomaly_times[1:], anomaly_magnitudes[1:]):
            if t_val - prev_time > 0.5: # 0.5 seconds separation threshold
                anomalies.append({
                    "start_time_s": float(cluster_start),
                    "end_time_s": float(prev_time),
                    "peak_acceleration_m_s2": float(max_mag)
                })
                cluster_start = t_val
                max_mag = mag
            else:
                max_mag = max(max_mag, mag)
            prev_time = t_val
            
        anomalies.append({
            "start_time_s": float(cluster_start),
            "end_time_s": float(prev_time),
            "peak_acceleration_m_s2": float(max_mag)
        })
        
    print(f"[+] Anomaly Detection: Found {len(anomalies)} structural vibration anomaly events.")
    return anomalies


def generate_visualizations(df, fft_results, stability_metrics, outdir):
    """
    Generate and save publication-grade matplotlib figures.
    """
    print("[*] Rendering plots...")
    os.makedirs(outdir, exist_ok=True)
    
    t = df["t"].to_numpy()
    
    # 1. 6-DOF Trajectory (Position & Orientation)
    fig, axes_2 = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    axes_2[0].plot(t, df["x"]*100, label="X (cm)", color="#e74c3c", linewidth=1.5)
    axes_2[0].plot(t, df["y"]*100, label="Y (cm)", color="#2ecc71", linewidth=1.5)
    axes_2[0].plot(t, df["z"]*100, label="Z (cm)", color="#3498db", linewidth=1.5)
    axes_2[0].set_ylabel("Translation (cm)", fontsize=11)
    axes_2[0].grid(True, linestyle="--", alpha=0.5)
    axes_2[0].legend(loc="upper right")
    axes_2[0].set_title("6-DOF Trajectory Over Time", fontsize=13, fontweight="bold")
    
    axes_2[1].plot(t, df["roll"], label="Roll (°)", color="#f1c40f", linewidth=1.5)
    axes_2[1].plot(t, df["pitch"], label="Pitch (°)", color="#9b59b6", linewidth=1.5)
    axes_2[1].plot(t, df["yaw"], label="Yaw (°)", color="#34495e", linewidth=1.5)
    axes_2[1].set_ylabel("Rotation (Degrees)", fontsize=11)
    axes_2[1].set_xlabel("Time (s)", fontsize=11)
    axes_2[1].grid(True, linestyle="--", alpha=0.5)
    axes_2[1].legend(loc="upper right")
    
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "plot_1_6dof_trajectory.png"), dpi=300)
    plt.close()
    
    # 2. 3D Trajectory Reconstruction
    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(111, projection='3d')
    sc = ax.scatter(df["x"]*100, df["y"]*100, df["z"]*100, c=t, cmap="viridis", s=10, alpha=0.8)
    ax.plot(df["x"]*100, df["y"]*100, df["z"]*100, color="gray", alpha=0.4, linestyle="-")
    ax.set_xlabel("X (cm)", fontsize=10)
    ax.set_ylabel("Y (cm)", fontsize=10)
    ax.set_zlabel("Z (cm)", fontsize=10)
    ax.set_title("3D Marker Trajectory Reconstruction", fontsize=12, fontweight="bold")
    cbar = fig.colorbar(sc, ax=ax, shrink=0.6, aspect=10)
    cbar.set_label("Time (s)", fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "plot_2_3d_trajectory.png"), dpi=300)
    plt.close()
    
    # 3. Vibration Amplitude & Detrended Motion
    fig, axes_3 = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    axes_3[0].plot(t, df["x_vib"]*1000, color="#e74c3c", label="Detrended X")
    axes_3[0].set_ylabel("X Amplitude (mm)")
    axes_3[0].grid(True, linestyle="--", alpha=0.5)
    axes_3[0].legend(loc="upper right")
    axes_3[0].set_title("Detrended Vibration Signatures", fontsize=13, fontweight="bold")
    
    axes_3[1].plot(t, df["y_vib"]*1000, color="#2ecc71", label="Detrended Y")
    axes_3[1].set_ylabel("Y Amplitude (mm)")
    axes_3[1].grid(True, linestyle="--", alpha=0.5)
    axes_3[1].legend(loc="upper right")
    
    axes_3[2].plot(t, df["z_vib"]*1000, color="#3498db", label="Detrended Z")
    axes_3[2].set_ylabel("Z Amplitude (mm)")
    axes_3[2].set_xlabel("Time (s)")
    axes_3[2].grid(True, linestyle="--", alpha=0.5)
    axes_3[2].legend(loc="upper right")
    
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "plot_3_vibration_amplitude.png"), dpi=300)
    plt.close()
    
    # 4. FFT Power Spectral Density (PSD)
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = {"x": "#e74c3c", "y": "#2ecc71", "z": "#3498db"}
    for name in ["x", "y", "z"]:
        freqs = fft_results[name]["freqs"]
        psd = fft_results[name]["psd"]
        ax.plot(freqs, psd, label=f"{name.upper()} Axis PSD", color=colors[name], alpha=0.8, linewidth=1.5)
        
    ax.set_yscale("log")
    ax.set_xlabel("Frequency (Hz)", fontsize=11)
    ax.set_ylabel("Power Spectral Density (V²/Hz)", fontsize=11)
    ax.set_title("Frequency Domain Spectrum (FFT)", fontsize=13, fontweight="bold")
    ax.set_xlim(0, max(15.0, freqs[-1]))
    ax.grid(True, which="both", linestyle="--", alpha=0.5)
    ax.legend(loc="upper right")
    
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "plot_4_fft_psd.png"), dpi=300)
    plt.close()
    
    # 5. Phase Portrait (X vibration vs X velocity)
    fig, axes_5 = plt.subplots(1, 3, figsize=(15, 5))
    labels = ["X Axis", "Y Axis", "Z Axis"]
    vib_names = ["x_vib", "y_vib", "z_vib"]
    vel_names = ["vx_est", "vy_est", "vz_est"]
    colors_5 = ["#e74c3c", "#2ecc71", "#3498db"]
    
    for i in range(3):
        axes_5[i].plot(df[vib_names[i]]*1000, df[vel_names[i]]*1000, color=colors_5[i], alpha=0.7)
        axes_5[i].set_xlabel("Displacement (mm)", fontsize=10)
        axes_5[i].set_ylabel("Velocity (mm/s)", fontsize=10)
        axes_5[i].set_title(f"Phase Portrait - {labels[i]}", fontsize=11, fontweight="bold")
        axes_5[i].grid(True, linestyle="--", alpha=0.5)
        
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "plot_5_phase_portraits.png"), dpi=300)
    plt.close()
    
    # 6. Pose Stability (Horizontal Plane Error Scatter with 2D Confidence Ellipse)
    fig, ax = plt.subplots(figsize=(7, 6))
    x_mm = df["x_vib"].to_numpy() * 1000
    y_mm = df["y_vib"].to_numpy() * 1000
    
    ax.scatter(x_mm, y_mm, color="#8e44ad", alpha=0.5, s=15, label="Pose Measurement")
    
    # Draw Confidence Ellipse
    cov = np.cov(x_mm, y_mm)
    eigenvals, eigenvecs = np.linalg.eigh(cov)
    order = eigenvals.argsort()[::-1]
    eigenvals, eigenvecs = eigenvals[order], eigenvecs[:, order]
    theta = np.degrees(np.arctan2(*eigenvecs[:, 0][::-1]))
    
    # 95% Confidence Ellipse (2 standard deviations)
    width, height = 2 * 2 * np.sqrt(np.abs(eigenvals))
    
    from matplotlib.patches import Ellipse
    ell = Ellipse(xy=(0, 0), width=width, height=height, angle=theta,
                  edgecolor='#2c3e50', fc='none', lw=2, linestyle='--',
                  label='95% Confidence Boundary')
    ax.add_patch(ell)
    
    # Center markers
    ax.axhline(0, color='gray', linestyle=':', alpha=0.5)
    ax.axvline(0, color='gray', linestyle=':', alpha=0.5)
    
    # Limits and labels
    max_range = max(np.max(np.abs(x_mm)), np.max(np.abs(y_mm)), 1.0) * 1.3
    ax.set_xlim(-max_range, max_range)
    ax.set_ylim(-max_range, max_range)
    ax.set_xlabel("X Vibration Displacement (mm)", fontsize=11)
    ax.set_ylabel("Y Vibration Displacement (mm)", fontsize=11)
    ax.set_title("Pose Measurement Spatial Stability (Detrended)", fontsize=12, fontweight="bold")
    ax.legend(loc="upper right")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.set_aspect("equal")
    
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "plot_6_stability_ellipse.png"), dpi=300)
    plt.close()
    
    print(f"[+] All plots successfully saved in: {outdir}")

def run_analytics(csv_path, outdir, cutoff_freq, source="fused"):
    # Load and preprocess
    raw_df = pd.read_csv(csv_path)
    df, has_stereo = load_and_preprocess_data(csv_path, source)
    
    # Compute kinematics
    df, fs = compute_kinematics(df, cutoff_freq)
    
    # Perform vibration analysis
    df, fft_res, dom_freqs, damping, amp_p2p, amp_rms = analyze_vibrations(df, fs)
    
    # Perform stability and uncertainty
    stability, stereo_info = analyze_stability_and_uncertainty(df, raw_df, has_stereo)
    
    # Detect anomalies
    anomalies = detect_anomalies(df, fs)
    
    
    # Render visualizations
    generate_visualizations(df, fft_res, stability, outdir)
    
    # Save parameters to report
    summary = {
        "dataset": csv_path,
        "sampling_rate_hz": float(fs),
        "total_samples": int(len(df)),
        "amplitude_peak_to_peak_m": amp_p2p,
        "amplitude_rms_m": amp_rms,
        "dominant_frequencies_hz": dom_freqs,
        "estimated_damping_ratios": damping,
        "stability_metrics": {
            "std_x_m": stability["std_x"],
            "std_y_m": stability["std_y"],
            "std_z_m": stability["std_z"],
            "cep_2d_horizontal_m": stability["cep_2d_horizontal"],
            "sep_3d_spherical_m": stability["sep_3d_spherical"],
        },
        "stereo_geometric_info": stereo_info,
        "vibration_anomalies": anomalies
    }
    
    report_path = os.path.join(outdir, "analytics_summary.json")
    with open(report_path, "w") as f:
        json.dump(summary, f, indent=4)
        
    print(f"[+] Analytics summary written to: {report_path}")
    print("[*] Analytics execution finished successfully.")

def main():
    args = parse_arguments()
    run_analytics(args.csv, args.outdir, args.cutoff_freq, args.source)

if __name__ == "__main__":
    main()
