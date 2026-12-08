import asyncio
from contextlib import asynccontextmanager
import json
import os
import threading
import gi
import numpy as np
import onnxruntime as ort
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, Response

gi.require_version("Gst", "1.0")
from gi.repository import Gst

Gst.init(None)

SENSOR_DEVICE = "/dev/video-imx219-cam0"
SUBDEV_DEVICE = "/dev/v4l-imx219-subdev0"
DCC_VISS_FILE = "/opt/imaging/imx219/linear/dcc_viss_1920x1080.bin"
DCC_2A_FILE = "/opt/imaging/imx219/linear/dcc_2a_1920x1080.bin"

CAM_W = 1920
CAM_H = 1080
CAM_FPS = 30

STREAM_W = 1280
STREAM_H = 720
STREAM_BITRATE = 4000000

# 16:9 ulaz direktno iz hardverskog skalera (bez izobličenja i bez cv2.resize)
AI_W = 640
AI_H = 360
MODEL_W = 640
MODEL_H = 640
PAD_COLOR = 114
SCORE_THRESHOLD = 0.45
KPT_THRESHOLD = 0.35

MEDIAMTX_UDP_HOST = "127.0.0.1"
MEDIAMTX_UDP_PORT = 5000
MEDIAMTX_WEBRTC_PORT = 8889
MEDIAMTX_STREAM_NAME = "cam"

MODEL_PATH = (
    "/opt/model_zoo/ONR-KD-7060-human-pose-yolox-s-640x640/model/"
    "yolox_s_pose_ti_lite_640_20220301_model.onnx"
)
ARTIFACTS_DIR = (
    "/opt/model_zoo/ONR-KD-7060-human-pose-yolox-s-640x640/artifacts"
)

stop_event = threading.Event()
clients_lock = threading.Lock()
ws_clients: set[tuple[asyncio.AbstractEventLoop, asyncio.Queue[str]]] = set()


def create_tidl_session() -> tuple[ort.InferenceSession | None, str | None]:
    ort.set_default_logger_severity(3)

    if not os.path.exists(MODEL_PATH) or not os.path.isdir(ARTIFACTS_DIR):
        print(
            "Upozorenje: Pose model ili artifacts nisu pronađeni; AI detekcija isključena.",
            flush=True,
        )
        return None, None

    providers = [
        ("TIDLExecutionProvider", {"artifacts_folder": ARTIFACTS_DIR, "debug_level": 0}),
        "CPUExecutionProvider",
    ]
    sess = ort.InferenceSession(MODEL_PATH, providers=providers)
    input_name = sess.get_inputs()[0].name
    print("Aktivni provajderi sesije:", sess.get_providers(), flush=True)
    return sess, input_name


def extract_pose_dets(outputs: list[np.ndarray]) -> np.ndarray | None:
    if not outputs:
        return None
    for out in outputs:
        arr = np.asarray(out)
        if arr.ndim == 2 and arr.shape[-1] == 57:
            return arr
        if arr.ndim == 3 and arr.shape[-1] == 57:
            return arr.reshape(-1, 57)
    return None


def log_gst_bus_errors(pipeline: Gst.Element) -> None:
    bus = pipeline.get_bus()
    if bus is None:
        return
    while True:
        msg = bus.pop_filtered(Gst.MessageType.ERROR | Gst.MessageType.WARNING)
        if msg is None:
            break
        if msg.type == Gst.MessageType.ERROR:
            err, dbg = msg.parse_error()
            print(f"[Gst ERROR]: {err} ({dbg})", flush=True)
        elif msg.type == Gst.MessageType.WARNING:
            err, dbg = msg.parse_warning()
            print(f"[Gst WARNING]: {err} ({dbg})", flush=True)


def build_pipeline_str() -> str:
    return (
        f"v4l2src device={SENSOR_DEVICE} io-mode=dmabuf ! "
        f"video/x-bayer,format=rggb,width={CAM_W},height={CAM_H},framerate={CAM_FPS}/1 ! "
        f"tiovxisp sensor-name=SENSOR_SONY_IMX219_RPI "
        f"dcc-isp-file={DCC_VISS_FILE} format-msb=7 "
        f"sink_0::dcc-2a-file={DCC_2A_FILE} sink_0::device={SUBDEV_DEVICE} ! "
        f"video/x-raw,format=NV12,width={CAM_W},height={CAM_H},framerate={CAM_FPS}/1 ! "
        f"tiovxmultiscaler name=scaler "
        # Grana 1: WebRTC video preko MediaMTX (0% CPU kopiranja)
        f"scaler. ! queue max-size-buffers=2 leaky=downstream ! "
        f"video/x-raw,format=NV12,width={STREAM_W},height={STREAM_H} ! "
        f"v4l2h264enc "
        f'extra-controls="controls,video_gop_size={CAM_FPS},h264_i_frame_period={CAM_FPS},'
        f"prepend_sps_and_pps_to_idr=1,frame_level_rate_control_enable=1,"
        f'video_bitrate={STREAM_BITRATE},h264_i_frame_qp_value=22,h264_maximum_qp_value=32" ! '
        f"h264parse config-interval=-1 ! "
        f"video/x-h264,stream-format=byte-stream,alignment=au ! "
        f"mpegtsmux ! udpsink host={MEDIAMTX_UDP_HOST} port={MEDIAMTX_UDP_PORT} sync=false "
        # Grana 2: Hardverski skaliran RGB direktno za TIDL
        f"scaler. ! queue max-size-buffers=1 leaky=downstream ! "
        f"video/x-raw,format=NV12,width={AI_W},height={AI_H} ! "
        f"tiovxdlcolorconvert out-pool-size=4 ! "
        f"video/x-raw,format=RGB,width={AI_W},height={AI_H} ! "
        f"appsink name=ai_sink emit-signals=false max-buffers=1 drop=true sync=false"
    )


def broadcast_poses(poses: list[dict]) -> None:
    payload = json.dumps({"poses": poses})
    with clients_lock:
        dead: list[tuple[asyncio.AbstractEventLoop, asyncio.Queue[str]]] = []
        for loop, q in ws_clients:
            if loop.is_closed():
                dead.append((loop, q))
                continue

            def _enqueue(queue: asyncio.Queue[str] = q, msg: str = payload) -> None:
                if queue.full():
                    try:
                        queue.get_nowait()
                    except asyncio.QueueEmpty:
                        pass
                try:
                    queue.put_nowait(msg)
                except asyncio.QueueFull:
                    pass

            try:
                loop.call_soon_threadsafe(_enqueue)
            except RuntimeError:
                dead.append((loop, q))

        for item in dead:
            ws_clients.discard(item)


def pipeline_and_ai_loop() -> None:
    sess, input_name = create_tidl_session()
    pipeline = None
    canvas = np.full((MODEL_H, MODEL_W, 3), PAD_COLOR, dtype=np.uint8)
    expected_bytes = AI_H * AI_W * 3

    try:
        pipeline = Gst.parse_launch(build_pipeline_str())
        if pipeline is None:
            print("Greška pri parsiranju GStreamer pajplajna.", flush=True)
            return

        ai_sink = pipeline.get_by_name("ai_sink")
        if ai_sink is None:
            print("Ne mogu da pronađem ai_sink.", flush=True)
            return

        ret = pipeline.set_state(Gst.State.PLAYING)
        if ret == Gst.StateChangeReturn.FAILURE:
            log_gst_bus_errors(pipeline)
            return

        if ret == Gst.StateChangeReturn.ASYNC:
            state_ret, cur_state, _ = pipeline.get_state(5 * Gst.SECOND)
            print(f"GStreamer stanje: ret={state_ret}, state={cur_state}", flush=True)
            if state_ret == Gst.StateChangeReturn.FAILURE:
                log_gst_bus_errors(pipeline)
                return

        first_frame = True
        while not stop_event.is_set():
            sample = ai_sink.emit("try-pull-sample", 50 * Gst.MSECOND)
            if sample is None:
                log_gst_bus_errors(pipeline)
                continue

            buf = sample.get_buffer()
            if buf is None:
                continue

            ok, map_info = buf.map(Gst.MapFlags.READ)
            if not ok:
                continue

            try:
                arr = np.frombuffer(map_info.data, dtype=np.uint8)
                if arr.size < expected_bytes:
                    continue
                rgb = arr[:expected_bytes].reshape((AI_H, AI_W, 3))
                canvas[:AI_H, :AI_W] = rgb
            finally:
                buf.unmap(map_info)

            if first_frame:
                first_frame = False
                print("Pipeline aktivan (WebRTC UDP + Human Pose TIDL).", flush=True)

            poses: list[dict] = []
            if sess is not None and input_name is not None:
                chw = np.transpose(canvas, (2, 0, 1))
                inp = np.ascontiguousarray(chw[np.newaxis, ...], dtype=np.float32)
                outputs = sess.run(None, {input_name: inp})
                dets = extract_pose_dets(outputs)

                if dets is not None:
                    for row in dets:
                        x1, y1, x2, y2, score = (
                            float(row[0]),
                            float(row[1]),
                            float(row[2]),
                            float(row[3]),
                            float(row[4]),
                        )
                        if score < SCORE_THRESHOLD:
                            continue

                        nx1 = max(0.0, min(1.0, x1 / float(AI_W)))
                        ny1 = max(0.0, min(1.0, y1 / float(AI_H)))
                        nx2 = max(0.0, min(1.0, x2 / float(AI_W)))
                        ny2 = max(0.0, min(1.0, y2 / float(AI_H)))
                        if nx2 <= nx1 or ny2 <= ny1:
                            continue

                        kpts: list[list[float]] = []
                        for k in range(17):
                            base = 6 + 3 * k
                            kx = max(0.0, min(1.0, float(row[base]) / float(AI_W)))
                            ky = max(0.0, min(1.0, float(row[base + 1]) / float(AI_H)))
                            kc = float(row[base + 2])
                            kpts.append([round(kx, 4), round(ky, 4), round(kc, 3)])

                        poses.append(
                            {
                                "box": [
                                    round(nx1, 4),
                                    round(ny1, 4),
                                    round(nx2, 4),
                                    round(ny2, 4),
                                    round(score, 3),
                                ],
                                "kpts": kpts,
                            }
                        )

            broadcast_poses(poses)
    except Exception as exc:
        print(f"Izuzetak u pipeline_and_ai_loop: {exc}", flush=True)
    finally:
        if pipeline is not None:
            log_gst_bus_errors(pipeline)
            pipeline.set_state(Gst.State.NULL)
        del sess


worker_thread: threading.Thread | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global worker_thread
    stop_event.clear()
    worker_thread = threading.Thread(target=pipeline_and_ai_loop, daemon=True)
    worker_thread.start()
    try:
        yield
    finally:
        stop_event.set()
        if worker_thread is not None:
            worker_thread.join(timeout=3.0)


app = FastAPI(lifespan=lifespan)


@app.get("/", response_class=HTMLResponse)
def index():
    return f"""
    <!doctype html>
    <html>
      <head>
        <meta charset="utf-8" />
        <title>BeagleY-AI WebRTC + YOLOX Human Pose</title>
      </head>
      <body style="background:#111;color:#eee;font-family:sans-serif;text-align:center;margin:20px;">
        <h3>BeagleY-AI — WebRTC ({STREAM_W}x{STREAM_H}@{CAM_FPS}fps) + TIDL Human Pose</h3>
        <div style="position:relative;display:inline-block;max-width:100%;">
          <video id="video" autoplay muted playsinline controls
                 style="display:block;max-width:100%;width:{STREAM_W}px;background:#000;border:1px solid #444;"></video>
          <canvas id="overlay"
                  style="position:absolute;left:0;top:0;width:100%;height:100%;pointer-events:none;"></canvas>
        </div>
        <div id="status" style="margin-top:10px;color:#aaa;font-size:14px;">Pokretanje WebRTC veze...</div>
        <script>
          const video = document.getElementById("video");
          const canvas = document.getElementById("overlay");
          const ctx = canvas.getContext("2d");
          const statusEl = document.getElementById("status");
          const KPT_THR = {KPT_THRESHOLD};

          // Standardne COCO veze za 17 tačaka tela
          const SKELETON = [
            [0, 1], [0, 2], [1, 3], [2, 4],
            [5, 6], [5, 11], [6, 12], [11, 12],
            [5, 7], [7, 9], [6, 8], [8, 10],
            [11, 13], [13, 15], [12, 14], [14, 16]
          ];

          function syncCanvasSize() {{
            const w = video.videoWidth || {STREAM_W};
            const h = video.videoHeight || {STREAM_H};
            if (canvas.width !== w || canvas.height !== h) {{
              canvas.width = w;
              canvas.height = h;
            }}
          }}
          video.addEventListener("loadedmetadata", syncCanvasSize);
          video.addEventListener("resize", syncCanvasSize);

          async function startWebRTC() {{
            const pc = new RTCPeerConnection({{ iceServers: [] }});
            pc.addTransceiver("video", {{ direction: "recvonly" }});
            pc.ontrack = (ev) => {{
              if (video.srcObject !== ev.streams[0]) {{
                video.srcObject = ev.streams[0];
              }}
            }};
            pc.onconnectionstatechange = () => {{
              statusEl.textContent = "WebRTC: " + pc.connectionState;
            }};

            const offer = await pc.createOffer();
            await pc.setLocalDescription(offer);

            const whepUrl = `http://${{location.hostname}}:{MEDIAMTX_WEBRTC_PORT}/{MEDIAMTX_STREAM_NAME}/whep`;
            const res = await fetch(whepUrl, {{
              method: "POST",
              headers: {{ "Content-Type": "application/sdp" }},
              body: offer.sdp,
            }});
            if (!res.ok) {{
              throw new Error(`WHEP HTTP ${{res.status}}`);
            }}
            const answerSdp = await res.text();
            await pc.setRemoteDescription({{ type: "answer", sdp: answerSdp }});
          }}

          startWebRTC().catch((err) => {{
            console.error(err);
            statusEl.textContent = "WebRTC greška: " + err.message;
          }});

          const proto = location.protocol === "https:" ? "wss:" : "ws:";
          const ws = new WebSocket(`${{proto}}//${{location.host}}/ws/dets`);
          ws.onmessage = (event) => {{
            syncCanvasSize();
            const data = JSON.parse(event.data);
            const poses = data.poses || [];
            ctx.clearRect(0, 0, canvas.width, canvas.height);

            for (const p of poses) {{
              const [nx1, ny1, nx2, ny2, score] = p.box;
              const kpts = p.kpts || [];

              // Bounding box
              const x = nx1 * canvas.width;
              const y = ny1 * canvas.height;
              const w = (nx2 - nx1) * canvas.width;
              const h = (ny2 - ny1) * canvas.height;
              ctx.lineWidth = 2;
              ctx.strokeStyle = "#00dc00";
              ctx.strokeRect(x, y, w, h);

              ctx.font = "16px sans-serif";
              ctx.fillStyle = "#00dc00";
              ctx.fillText(`Osoba ${{score.toFixed(2)}}`, x, Math.max(18, y - 6));

              // Linije skeleta
              ctx.lineWidth = 3;
              ctx.strokeStyle = "#00e5ff";
              for (const [a, b] of SKELETON) {{
                if (a >= kpts.length || b >= kpts.length) continue;
                const [ax, ay, ac] = kpts[a];
                const [bx, by, bc] = kpts[b];
                if (ac >= KPT_THR && bc >= KPT_THR) {{
                  ctx.beginPath();
                  ctx.moveTo(ax * canvas.width, ay * canvas.height);
                  ctx.lineTo(bx * canvas.width, by * canvas.height);
                  ctx.stroke();
                }}
              }}

              // Zglobovi (keypoints)
              ctx.fillStyle = "#ff5722";
              for (const [kx, ky, kc] of kpts) {{
                if (kc >= KPT_THR) {{
                  ctx.beginPath();
                  ctx.arc(kx * canvas.width, ky * canvas.height, 4, 0, Math.PI * 2);
                  ctx.fill();
                }}
              }}
            }}
          }};
        </script>
      </body>
    </html>
    """


@app.get("/favicon.ico")
def favicon():
    return Response(status_code=204)


@app.websocket("/ws/dets")
async def ws_dets(websocket: WebSocket):
    await websocket.accept()
    loop = asyncio.get_running_loop()
    q: asyncio.Queue[str] = asyncio.Queue(maxsize=2)
    entry = (loop, q)
    with clients_lock:
        ws_clients.add(entry)
    try:
        while not stop_event.is_set():
            msg = await q.get()
            await websocket.send_text(msg)
    except (WebSocketDisconnect, asyncio.CancelledError, RuntimeError):
        pass
    finally:
        with clients_lock:
            ws_clients.discard(entry)


if __name__ == "__main__":
    try:
        uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
    except KeyboardInterrupt:
        print("\nZaustavljeno.", flush=True)