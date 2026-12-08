# BeagleY-AI (J722S) + Sony IMX219: Real-Time Multi-Person 2D Human Pose Estimation over WebRTC

Autonomous embedded 2D human pose estimation pipeline running on the **BeagleY-AI (TI J722S / AM67A SoC, `aarch64`)** with a **Sony IMX219** CSI camera. 

All video capture, ISP processing, multi-branch scaling, color conversion, and H.264 encoding execute in TI hardware accelerators (`tiovx` / V4L2), while neural network inference runs on the **TI TIDL accelerator (`TIDLExecutionProvider`)**. To maintain sub-200 ms Wi-Fi streaming latency, the hardware-encoded H.264 stream (WebRTC via MediaMTX) and lightweight AI keypoint coordinates (WebSocket JSON) are transmitted separately and fused on the client browser `<canvas>`.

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
                 -> Python ONNX Runtime (TIDL YOLOX-Pose, 640x640 padded float32)
                 -> WebSocket JSON (/ws/dets) -> Browser <canvas> skeleton overlay
```

### Key Features
* **Zero-Copy Hardware Video Path:** No CPU `videoconvert` or OpenCV frame copying/drawing on video frames.
* **Aspect-Ratio-Preserving AI Preprocessing:** `tiovxmultiscaler` downscales `1920x1080` (16:9) directly to `640x360` (16:9) in hardware, avoiding image distortion before padding to `640x640` (`pad_color = 114`).
* **Low-Latency WebRTC Delivery:** MediaMTX serves H.264 over UDP (WHEP), avoiding TCP head-of-line blocking and browser MSE buffering delays.
* **Client-Side Skeleton Rendering:** Normalized bounding boxes and 17 COCO keypoints are streamed via WebSocket and rendered smoothly over the video element.

---

## Hardware & Model Requirements

* **Board:** BeagleY-AI (TI AM67A / J722S) running TI EdgeAI Linux image
* **Camera:** Raspberry Pi Camera Module v2 (Sony IMX219) connected to CSI port
* **Pre-compiled TI Model Zoo Package:** `ONR-KD-7060-human-pose-yolox-s-640x640` (located in `/opt/model_zoo/`)

---

## Quick Start

### 1. Install and Configure MediaMTX
Download the `linux_arm64v8` release of [MediaMTX](https://github.com) into `/opt/mediamtx`:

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
`gi` (GStreamer 1.0), `numpy`, and TI's `onnxruntime` (`TIDLExecutionProvider`) are pre-installed on the EdgeAI image. Install FastAPI and Uvicorn if needed:

```bash
pip3 install fastapi "uvicorn[standard]"
```

### 3. Network Ports
Ensure the following ports are open if a firewall is active:
* `8000/tcp` – FastAPI web interface & WebSocket endpoint (`/ws/dets`)
* `8889/tcp` – MediaMTX WebRTC WHEP HTTP signaling
* `8189/udp` – MediaMTX WebRTC ICE/UDP media transport
* `5000/udp` – Localhost GStreamer MPEG-TS feed into MediaMTX

### 4. Run the Application

**Terminal 1 (Start MediaMTX):**
```bash
cd /opt/mediamtx
./mediamtx
```

**Terminal 2 (Start Pose Estimation & Web Server):**
```bash
python3 webrtc_pose_stream.py
```

Open `http://<BeagleY-AI-IP>:8000` in any modern web browser to view the live 720p30 WebRTC video stream with real-time 17-keypoint COCO skeleton overlays.

---

## Documentation
For full diagnostic commands (`v4l2-ctl`, `gst-inspect-1.0`), tensor format details, and complete source code walkthrough, refer to the included PDF technical guide in this repository.

## License
Provided as-is under the **MIT License**.
