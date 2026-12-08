# BeagleY-AI (J722S) + Sony IMX219: Low-Latency Hardware WebRTC Streaming with Real-Time TIDL Inference

Autonomous embedded edge-AI vision pipelines running on the **BeagleY-AI (TI J722S / AM67A SoC, `aarch64`)** with a **Sony IMX219** CSI camera. 

All video capture, ISP processing, multi-branch scaling, color conversion, and H.264 encoding execute in TI hardware accelerators (`tiovx` / V4L2), while neural network inference runs on the **TI TIDL accelerator (`TIDLExecutionProvider`)**. To maintain sub-200 ms Wi-Fi streaming latency, the hardware-encoded H.264 stream (WebRTC via MediaMTX) and lightweight AI metadata (WebSocket JSON) are transmitted separately and fused on the client browser `<canvas>`.

---
## Live Demo


https://github.com/user-attachments/assets/fe607617-6df8-49ff-9284-49178b4ba735


---
## Included Applications

This repository provides two complete, ready-to-run examples demonstrating both `float32` keypoint models and `uint8` object/face detection models on TI TIDL:

| Script | AI Task | TI Model Zoo Package | Input Tensor | Output Format |
| :--- | :--- | :--- | :--- | :--- |
| **`webrtc_pose_stream.py`** | Multi-Person 2D Human Pose (17 COCO keypoints) | `ONR-KD-7060-human-pose-yolox-s-640x640` | `[1, 3, 640, 640]` (`float32`) | `[200, 57]` (boxes + 17 keypoints) |
| **`webrtc_ai_stream.py`** | Real-Time Face Detection (bounding boxes) | `ONR-OD-8420-yolox-s-lite-mmdet-widerface-640x640` | `[1, 3, 640, 640]` (`uint8`) | `[N, 5]` (`x1, y1, x2, y2, score`) |

---

## System Architecture

```text
IMX219 (1920x1080 Bayer RGGB @ 30fps)
  │
  ▼
tiovxisp (Hardware ISP -> 1920x1080 NV12)
  │
  ▼
tiovxmultiscaler (Zero-copy hardware splitter & resizer)
  │
  ├──► Branch 1: 1280x720 NV12 -> v4l2h264enc -> h264parse -> mpegtsmux
  │              -> udpsink (127.0.0.1:5000) -> MediaMTX -> WebRTC (UDP) -> Browser <video>
  │
  └──► Branch 2: 640x360 NV12 -> tiovxdlcolorconvert (RGB) -> appsink
                 -> Python ONNX Runtime (TIDLExecutionProvider YOLOX, 640x640 padded)
                 -> WebSocket JSON (/ws/dets) -> Browser <canvas> overlay
```

### Key Architectural Advantages
* **Zero-Copy Hardware Video Path:** Eliminates CPU-heavy `videoconvert` and OpenCV frame copying/drawing on 1080p frames.
* **Aspect-Ratio-Preserving AI Preprocessing:** `tiovxmultiscaler` downscales `1920x1080` (16:9) directly to `640x360` (16:9) in hardware, avoiding image distortion before padding to `640x640` (`pad_color = 114`).
* **Low-Latency UDP Transport:** MediaMTX delivers H.264 over UDP (WHEP), avoiding TCP head-of-line blocking and browser MSE buffering delays over Wi-Fi.
* **Client-Side Overlay Rendering:** Normalized bounding boxes and COCO skeleton coordinates are streamed via WebSocket and rendered onto a transparent HTML5 `<canvas>` aligned over the `<video>` element.

---

## Hardware & Software Prerequisites

* **Board:** BeagleY-AI (TI AM67A / J722S) running TI Edge AI Linux SDK image
* **Camera:** Raspberry Pi Camera Module v2 (Sony IMX219) connected to CSI port
* **Pre-compiled TI Model Zoo Packages** (in `/opt/model_zoo/`):
  * `ONR-KD-7060-human-pose-yolox-s-640x640` (for Human Pose)
  * `ONR-OD-8420-yolox-s-lite-mmdet-widerface-640x640` (for Face Detection)

---

## Quick Start

### 1. Install and Configure MediaMTX
Download the `linux_arm64v8` (`aarch64`) release of [MediaMTX](https://github.com) into `/opt/mediamtx`:

```bash
mkdir -p /opt/mediamtx && cd /opt/mediamtx
wget https://github.com
tar -xzf mediamtx_v1.11.3_linux_arm64v8.tar.gz
```

Configure `/opt/mediamtx/mediamtx.yml` (or copy the provided `mediamtx.yml`):

```yaml
webrtc: yes
webrtcAddress: :8889
webrtcLocalUDPAddress: :8189
webrtcAllowOrigin: '*'

paths:
  cam:
    source: udp://127.0.0.1:5000
  all_others:
```

### 2. Install Python Dependencies
`gi` (GStreamer 1.0), `numpy`, and TI's `onnxruntime` (`TIDLExecutionProvider`) are pre-installed on the Edge AI image. Install FastAPI and Uvicorn if needed:

```bash
pip3 install fastapi "uvicorn[standard]"
```

### 3. Network Ports
Ensure the following ports are open if a firewall is active:
* `8000/tcp` – FastAPI web interface & WebSocket endpoint (`/ws/dets`)
* `8889/tcp` – MediaMTX WebRTC WHEP HTTP signaling
* `8189/udp` – MediaMTX WebRTC ICE/UDP media transport
* `5000/udp` – Localhost GStreamer MPEG-TS feed into MediaMTX

### 4. Run the Applications

**Terminal 1 (Start MediaMTX):**
```bash
cd /opt/mediamtx
./mediamtx
```

**Terminal 2 (Choose one of the AI pipelines):**
```bash
# Option A: Multi-Person 2D Human Pose Estimation (17 COCO keypoints)
python3 webrtc_pose_stream.py

# Option B: Real-Time Face Detection (bounding boxes)
python3 webrtc_ai_stream.py
```

Open `http://<BeagleY-AI-IP>:8000` in any modern web browser to view the live 720p30 WebRTC video stream with real-time AI overlays.

---

## Documentation
For full diagnostic commands (`v4l2-ctl`, `gst-inspect-1.0`), V4L2 encoder control explanations, tensor format details, and complete source code walkthroughs, refer to the included PDF technical guides in this repository.

## License
Provided as-is under the **MIT License**.
