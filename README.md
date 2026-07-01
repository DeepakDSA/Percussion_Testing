# 6DOF Percussion Testing Project

This is a standalone repository designed for **real-time 6DOF percussion testing** using ChArUco / ArUco markers. By tracking a vibration-inducing hammer and a target board, the system detects strike impacts, captures the target's 3D motion response, and runs spectral (FFT) analysis to find dominant vibration frequencies and settling times.

It supports both single physical webcam tracking and mirror-based virtual stereo tracking.

---

## Key Features

- **Real-Time 6DOF Pose Estimation**: Fuses ChArUco-based targets and ArUco-labeled tracking tools.
- **Strike Impact Detection**: Employs velocity thresholding and proximity heuristics to detect precise strike events.
- **High-Rate Displacement Profiling**: Captures raw displacement data from the target board over a user-defined response window (e.g., 3 seconds) post-impact.
- **Vibration & Frequency Analysis**: Performs real-time FFT on the Z-displacement component to extract the dominant frequency and calculates the settling time.
- **Interactive Dashboard**: Plots real-time velocity of the hammer, Z-displacement of the board, and live experiment status.

---

## Directory Structure

```
Percussion_Testing/
├── apps/
│   └── percussion_tracker.cpp              # Main application entry point
├── include/
│   ├── analysis/ExperimentPipeline.hpp     # Percussion analytics and dashboard logic
│   ├── aruco/                              # ArUco marker pose detection
│   ├── camera/                             # Camera interfaces
│   ├── mirror/                             # Mirror virtual stereo geometry
│   ├── processing/                         # Filtering, smoothing, and FFT tools
│   └── utils/                              # File IO and logging utilities
├── src/                                    # Source implementations corresponding to headers
├── data/
│   ├── calibration/                        # Storage for camera matrices (.yml)
│   └── results/                            # CSV summaries and FFT plot PNGs
├── CMakeLists.txt                          # CMake configuration
└── README.md                               # This guide
```

---

## Prerequisites

Ensure you have the following installed on your system:
- **C++ Compiler** supporting C++17
- **CMake** (v3.10 or higher)
- **OpenCV** (v4.0 or higher, with highgui, imgproc, calib3d, and videoio modules)

---

## Build Instructions

1. Navigate to the project root:
   ```bash
   cd /Users/deepak/Downloads/Deepak_DSA/ExtendedWork/ExtendedWork/Percussion_Testing
   ```

2. Create a build directory and configure CMake:
   ```bash
   mkdir -p build && cd build
   cmake ..
   ```

3. Build the percussion testing executable:
   ```bash
   make -j4
   ```

This compiles the `percussion_tracker` executable inside the `build/` directory.

---

## Running Percussion Tests

### 1. Simple Single-Camera Mode (Part 1)

In this mode, you use one camera directly looking at the target and the percussion hammer.

```bash
./build/percussion_tracker \
    --part 1 \
    --mode track \
    --cam 0 \
    --hammer-id 5 \
    --stick-length 0.21 \
    --response-window 3.0 \
    --impact-threshold 0.3
```

- `--cam 0`: Specifies the live camera index (typically `0` for the default webcam).
- `--hammer-id 5`: The ID of the ArUco marker attached to the percussion hammer.
- `--stick-length 0.21`: The physical distance (in meters) from the marker center to the tip of the hammer.
- `--response-window 3.0`: The duration in seconds to record target vibration after an impact is detected.
- `--impact-threshold 0.3`: The sudden deceleration threshold (m/s) indicating a physical impact has occurred.

### 2. Mirror Virtual Stereo Mode (Part 2)

If you have a mirror setup allowing a split view (left side is physical camera, right side is mirror reflection), run:

```bash
./build/percussion_tracker \
    --part 2 \
    --mode track \
    --cam 0
```
*Tip: During tracking in Part 2, press `c` to capture poses for estimating the mirror plane, and `e` to compute the plane extrinsics.*

---

## Key Runtime Controls

- **ESC**: Exit the application.
- **Dashboard Window**: Displays:
  - Active experiment state (`IDLE`, `RECORDING RESPONSE`, `ANALYZING`).
  - Total strike count.
  - Dominant frequency (Hz) and Z-displacement (mm) of the last strike.
  - Real-time plots for **Hammer Tip Velocity** and **Board Displacement**.

---

## Output Data

All experiment results are exported to the `data/results/` folder:
- **`strikes_summary.csv`**: A global summary containing `strike_id`, `impact_time`, `impact_speed`, peak displacements, peak rotation angles, dominant frequency (Hz), and settling time.
- **`strike_<N>.csv`**: Time-series log containing detailed 3D trajectory data of the target during the response window of strike `<N>`.
- **`strike_<N>_fft.png`**: Plot of the frequency spectrum showing the peak amplitude (dominant frequency) for strike `<N>`.
