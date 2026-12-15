import os
import time
import platform
import threading
import subprocess
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

try:
    import psutil
    PSUTIL_AVAILABLE = True
except ImportError:
    PSUTIL_AVAILABLE = False

try:
    import pynvml
    pynvml.nvmlInit()
    NVML_AVAILABLE = True
except Exception:
    NVML_AVAILABLE = False

# ---------------------------------------------------------
# 1. CONFIGURATION
# ---------------------------------------------------------
MODEL_PATH = r"D:\lampn\Programming\KortextForklift\KortexForklift\models\KortekFL01102601.engine"
VIDEO_PATH = r"D:\lampn\Programming\KortextForklift\KortexForklift\test_feed.mp4"
OUTPUT_DIR = r"D:\lampn\Programming\KortextForklift\KortexForklift\benchmarks"

# Inference parameters (match your model's training/export settings)
IMGSZ = 736          # Use [736, 1280] if your engine was exported rectangular
BATCH_SIZE = 4       # Matches TensorRT engine profile batch size (use 1 for single-stream)
CONF_THRESH = 0.25
IOU_THRESH = 0.45
DEVICE = 0

# Set to an integer (e.g., 300) to cap frames per scenario, or None to run the full video
MAX_FRAMES = None
WARMUP_BATCHES = 3

# ---------------------------------------------------------
# 2. ENVIRONMENT & AUGMENTATION TRANSFORMS
# ---------------------------------------------------------
_FISHEYE_CACHE = {}

def aug_clean(frame: np.ndarray) -> np.ndarray:
    return frame


def aug_low_light(frame: np.ndarray) -> np.ndarray:
    """Simulates night shift or unlit warehouse aisles (-40% gain, darker shadows)."""
    return cv2.convertScaleAbs(frame, alpha=0.60, beta=-20)


def aug_high_glare(frame: np.ndarray) -> np.ndarray:
    """Simulates open bay doors or overhead specular glare (+35% exposure)."""
    return cv2.convertScaleAbs(frame, alpha=1.35, beta=30)


def aug_motion_blur(frame: np.ndarray) -> np.ndarray:
    """Simulates fast-moving carts/forklifts or slight focus drift."""
    k = 9
    kernel = np.zeros((k, k), dtype=np.float32)
    kernel[k // 2, :] = np.ones(k, dtype=np.float32) / k
    return cv2.filter2D(frame, -1, kernel)


def aug_rtsp_compression_noise(frame: np.ndarray) -> np.ndarray:
    """Simulates CMOS sensor noise + heavy H.264/JPEG substream compression."""
    noise = np.random.normal(0, 14, frame.shape).astype(np.float32)
    noisy = np.clip(frame.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    _, enc = cv2.imencode(".jpg", noisy, [int(cv2.IMWRITE_JPEG_QUALITY), 35])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)


def aug_fisheye_warp(frame: np.ndarray) -> np.ndarray:
    """Simulates peripheral wide-angle barrel distortion."""
    h, w = frame.shape[:2]
    if (h, w) not in _FISHEYE_CACHE:
        k1 = -0.28
        fx, fy = w * 0.8, h * 0.8
        cx, cy = w / 2.0, h / 2.0
        cam_mtx = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)
        dist_coeffs = np.array([k1, 0.05, 0.0, 0.0], dtype=np.float32)
        map_x, map_y = cv2.initUndistortRectifyMap(
            cam_mtx, dist_coeffs, None, cam_mtx, (w, h), cv2.CV_32FC1
        )
        _FISHEYE_CACHE[(h, w)] = (map_x, map_y)

    map_x, map_y = _FISHEYE_CACHE[(h, w)]
    return cv2.remap(frame, map_x, map_y, interpolation=cv2.INTER_LINEAR)


def aug_rotate_90(frame: np.ndarray) -> np.ndarray:
    """Tests orientation invariance for top-down ceiling cameras."""
    return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)


def aug_compound_worst_case(frame: np.ndarray) -> np.ndarray:
    """Worst-case compound factory degradation: dim lighting + motion blur + compression."""
    out = aug_low_light(frame)
    out = aug_motion_blur(out)
    out = aug_rtsp_compression_noise(out)
    return out


ENVIRONMENTS = {
    "1_Clean_Baseline": aug_clean,
    "2_Low_Light_Night": aug_low_light,
    "3_High_Glare_BayDoor": aug_high_glare,
    "4_Motion_Blur": aug_motion_blur,
    "5_RTSP_Noise_Compress": aug_rtsp_compression_noise,
    "6_Fisheye_Edge_Warp": aug_fisheye_warp,
    "7_Rotated_90_Deg": aug_rotate_90,
    "8_Compound_WorstCase": aug_compound_worst_case,
}

# ---------------------------------------------------------
# 3. BACKGROUND HARDWARE TELEMETRY SAMPLER
# ---------------------------------------------------------
class HardwareMonitor:
    """Polls CPU load, RAM, GPU VRAM, GPU utilization, temp, and wattage in a daemon thread."""
    def __init__(self, gpu_index: int = 0, interval: float = 0.15):
        self.gpu_index = gpu_index
        self.interval = interval
        self.pid = os.getpid()
        self.running = False
        self.thread = None

        self.sys_cpu_samples = []
        self.proc_cpu_samples = []
        self.ram_mb_samples = []
        self.vram_total_used_mb = []
        self.vram_proc_mb = []
        self.gpu_util_samples = []
        self.gpu_temp_samples = []
        self.gpu_power_samples = []

        self.nvml_handle = None
        if NVML_AVAILABLE:
            try:
                self.nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_index)
            except Exception:
                self.nvml_handle = None

        self.proc = psutil.Process(self.pid) if PSUTIL_AVAILABLE else None

    def start(self):
        self.sys_cpu_samples.clear()
        self.proc_cpu_samples.clear()
        self.ram_mb_samples.clear()
        self.vram_total_used_mb.clear()
        self.vram_proc_mb.clear()
        self.gpu_util_samples.clear()
        self.gpu_temp_samples.clear()
        self.gpu_power_samples.clear()

        if PSUTIL_AVAILABLE:
            psutil.cpu_percent(interval=None)
            self.proc.cpu_percent(interval=None)

        self.running = True
        self.thread = threading.Thread(target=self._poll_loop, daemon=True)
        self.thread.start()

    def stop(self) -> dict:
        self.running = False
        if self.thread is not None:
            self.thread.join(timeout=1.0)

        # Fallback to nvidia-smi CLI if pynvml was unavailable
        if not self.vram_total_used_mb:
            cli_vram, cli_util = self._fallback_nvidia_smi()
            if cli_vram > 0:
                self.vram_total_used_mb.append(cli_vram)
                self.gpu_util_samples.append(cli_util)

        return {
            "sys_cpu_avg": float(np.mean(self.sys_cpu_samples)) if self.sys_cpu_samples else 0.0,
            "sys_cpu_peak": float(np.max(self.sys_cpu_samples)) if self.sys_cpu_samples else 0.0,
            "proc_cpu_avg": float(np.mean(self.proc_cpu_samples)) if self.proc_cpu_samples else 0.0,
            "ram_peak_mb": float(np.max(self.ram_mb_samples)) if self.ram_mb_samples else 0.0,
            "vram_total_avg_mb": float(np.mean(self.vram_total_used_mb)) if self.vram_total_used_mb else 0.0,
            "vram_total_peak_mb": float(np.max(self.vram_total_used_mb)) if self.vram_total_used_mb else 0.0,
            "vram_proc_peak_mb": float(np.max(self.vram_proc_mb)) if self.vram_proc_mb else 0.0,
            "gpu_util_avg": float(np.mean(self.gpu_util_samples)) if self.gpu_util_samples else 0.0,
            "gpu_util_peak": float(np.max(self.gpu_util_samples)) if self.gpu_util_samples else 0.0,
            "gpu_temp_peak": float(np.max(self.gpu_temp_samples)) if self.gpu_temp_samples else 0.0,
            "gpu_power_avg_w": float(np.mean(self.gpu_power_samples)) if self.gpu_power_samples else 0.0,
        }

    def _poll_loop(self):
        cpu_cores = psutil.cpu_count(logical=True) if PSUTIL_AVAILABLE else 1
        while self.running:
            if PSUTIL_AVAILABLE:
                try:
                    self.sys_cpu_samples.append(psutil.cpu_percent(interval=None))
                    self.proc_cpu_samples.append(self.proc.cpu_percent(interval=None) / max(cpu_cores, 1))
                    self.ram_mb_samples.append(self.proc.memory_info().rss / (1024 ** 2))
                except Exception:
                    pass

            if self.nvml_handle is not None:
                try:
                    mem = pynvml.nvmlDeviceGetMemoryInfo(self.nvml_handle)
                    self.vram_total_used_mb.append(mem.used / (1024 ** 2))

                    util = pynvml.nvmlDeviceGetUtilizationRates(self.nvml_handle)
                    self.gpu_util_samples.append(util.gpu)

                    temp = pynvml.nvmlDeviceGetTemperature(self.nvml_handle, pynvml.NVML_TEMPERATURE_GPU)
                    self.gpu_temp_samples.append(temp)

                    power_mw = pynvml.nvmlDeviceGetPowerUsage(self.nvml_handle)
                    self.gpu_power_samples.append(power_mw / 1000.0)

                    for p in pynvml.nvmlDeviceGetComputeRunningProcesses(self.nvml_handle):
                        if p.pid == self.pid and p.usedGpuMemory:
                            self.vram_proc_mb.append(p.usedGpuMemory / (1024 ** 2))
                except Exception:
                    pass

            time.sleep(self.interval)

    def _fallback_nvidia_smi(self):
        try:
            out = subprocess.check_output(
                ["nvidia-smi", f"--id={self.gpu_index}", "--query-gpu=memory.used,utilization.gpu",
                 "--format=csv,noheader,nounits"],
                encoding="utf-8", timeout=1.0
            ).strip()
            mem_str, util_str = out.split(",")
            return float(mem_str.strip()), float(util_str.strip())
        except Exception:
            return 0.0, 0.0

# ---------------------------------------------------------
# 4. VIDEO BENCHMARK ENGINE
# ---------------------------------------------------------
def get_system_info(video_meta: dict) -> dict:
    gpu_name = torch.cuda.get_device_name(DEVICE) if torch.cuda.is_available() else "CPU"
    vram_cap_mb = (
        torch.cuda.get_device_properties(DEVICE).total_memory / (1024 ** 2)
        if torch.cuda.is_available() else 0.0
    )
    return {
        "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "OS": f"{platform.system()} {platform.release()}",
        "CPU": platform.processor() or "Unknown CPU",
        "System RAM (GB)": f"{psutil.virtual_memory().total / (1024**3):.1f}" if PSUTIL_AVAILABLE else "N/A",
        "GPU": f"{gpu_name} ({vram_cap_mb:.0f} MB Total VRAM)",
        "PyTorch / CUDA": f"{torch.__version__} / CUDA {torch.version.cuda}",
        "Model Path": MODEL_PATH,
        "Video Path": VIDEO_PATH,
        "Video Specs": f"{video_meta['width']}x{video_meta['height']} @ {video_meta['fps']:.1f} FPS ({video_meta['total_frames']} frames)",
        "Inference Config": f"imgsz={IMGSZ} | batch={BATCH_SIZE} | conf={CONF_THRESH} | iou={IOU_THRESH}",
    }


def warmup_model(model: YOLO, cap: cv2.VideoCapture):
    print(f"Warming up model ({WARMUP_BATCHES} batches)...")
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    frames = []
    while len(frames) < BATCH_SIZE:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)

    if not frames:
        raise RuntimeError("Could not read initial frames from video for warmup.")

    for _ in range(WARMUP_BATCHES):
        model.predict(
            source=frames,
            imgsz=IMGSZ,
            conf=CONF_THRESH,
            iou=IOU_THRESH,
            device=DEVICE,
            verbose=False,
        )


def run_benchmark():
    video_file = Path(VIDEO_PATH)
    if not video_file.exists():
        raise FileNotFoundError(f"Video file not found: {VIDEO_PATH}")

    cap = cv2.VideoCapture(str(video_file))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video stream: {VIDEO_PATH}")

    video_meta = {
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": float(cap.get(cv2.CAP_PROP_FPS)) or 30.0,
        "total_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
    }

    print(f"Loading model: {MODEL_PATH}...")
    model = YOLO(MODEL_PATH, task="detect")
    warmup_model(model, cap)

    hw_monitor = HardwareMonitor(gpu_index=DEVICE, interval=0.15)
    scenario_reports = []
    baseline_detections = None

    for env_name, transform_fn in ENVIRONMENTS.items():
        print(f"Running benchmark -> {env_name}...")
        np.random.seed(42)
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        all_confs = []
        per_frame_counts = []
        pre_times, inf_times, post_times, e2e_frame_times = [], [], [], []
        frames_processed = 0

        hw_monitor.start()
        wall_start = time.perf_counter()

        while True:
            if MAX_FRAMES is not None and frames_processed >= MAX_FRAMES:
                break

            batch_raw = []
            for _ in range(BATCH_SIZE):
                if MAX_FRAMES is not None and (frames_processed + len(batch_raw)) >= MAX_FRAMES:
                    break
                ret, frame = cap.read()
                if not ret:
                    break
                batch_raw.append(frame)

            if not batch_raw:
                break

            t0 = time.perf_counter()
            batch_aug = [transform_fn(f) for f in batch_raw]
            results = model.predict(
                source=batch_aug,
                imgsz=IMGSZ,
                conf=CONF_THRESH,
                iou=IOU_THRESH,
                device=DEVICE,
                verbose=False,
            )
            t1 = time.perf_counter()

            batch_len = len(batch_raw)
            per_frame_e2e_ms = ((t1 - t0) * 1000.0) / batch_len
            e2e_frame_times.extend([per_frame_e2e_ms] * batch_len)

            for res in results:
                spd = res.speed
                pre_times.append(spd.get("preprocess", 0.0))
                inf_times.append(spd.get("inference", 0.0))
                post_times.append(spd.get("postprocess", 0.0))

                if res.boxes is not None and len(res.boxes) > 0:
                    confs = res.boxes.conf.cpu().numpy().tolist()
                    all_confs.extend(confs)
                    per_frame_counts.append(len(confs))
                else:
                    per_frame_counts.append(0)

            frames_processed += batch_len

        wall_elapsed = time.perf_counter() - wall_start
        hw_stats = hw_monitor.stop()

        total_dets = len(all_confs)
        if baseline_detections is None:
            baseline_detections = total_dets
            retention_pct = 100.0
        else:
            retention_pct = (total_dets / baseline_detections * 100.0) if baseline_detections > 0 else 0.0

        empty_frames = sum(1 for c in per_frame_counts if c == 0)
        empty_pct = (empty_frames / frames_processed * 100.0) if frames_processed > 0 else 0.0

        avg_inf_ms = float(np.mean(inf_times)) if inf_times else 0.0
        pure_fps = (1000.0 / avg_inf_ms) if avg_inf_ms > 0 else 0.0
        e2e_fps = (frames_processed / wall_elapsed) if wall_elapsed > 0 else 0.0

        report = {
            "env": env_name,
            "frames": frames_processed,
            "total_dets": total_dets,
            "avg_dets_frame": float(np.mean(per_frame_counts)) if per_frame_counts else 0.0,
            "count_flicker_std": float(np.std(per_frame_counts)) if per_frame_counts else 0.0,
            "empty_frames_pct": empty_pct,
            "retention_pct": retention_pct,
            "avg_conf": float(np.mean(all_confs)) if all_confs else 0.0,
            "low_conf": float(np.min(all_confs)) if all_confs else 0.0,
            "high_conf": float(np.max(all_confs)) if all_confs else 0.0,
            "conf_std": float(np.std(all_confs)) if all_confs else 0.0,
            "e2e_fps": e2e_fps,
            "pure_inf_fps": pure_fps,
            "pre_ms": float(np.mean(pre_times)) if pre_times else 0.0,
            "inf_ms": avg_inf_ms,
            "post_ms": float(np.mean(post_times)) if post_times else 0.0,
            "p95_e2e_ms": float(np.percentile(e2e_frame_times, 95)) if e2e_frame_times else 0.0,
            **hw_stats,
        }
        scenario_reports.append(report)

    cap.release()
    if NVML_AVAILABLE:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass

    # ---------------------------------------------------------
    # 5. FORMAT & SAVE TXT REPORT
    # ---------------------------------------------------------
    sys_info = get_system_info(video_meta)
    lines = []
    lines.append("=" * 124)
    lines.append("YOLO / TENSORRT VIDEO ENVIRONMENT ROBUSTNESS & HARDWARE BENCHMARK REPORT")
    lines.append("=" * 124)
    for k, v in sys_info.items():
        lines.append(f"{k:<18}: {v}")
    lines.append("=" * 124)
    lines.append("")

    # Table 1: Detection Confidence & Stability
    lines.append("[1] DETECTION CONFIDENCE & TEMPORAL STABILITY SUMMARY")
    lines.append("-" * 124)
    hdr1 = (
        f"{'Environment':<23} | {'Dets':>6} | {'Retain%':>7} | {'Det/Frm':>7} | "
        f"{'Flicker':>7} | {'Empty%':>6} | {'AvgConf':>7} | {'LowConf':>7} | {'HighConf':>8} | {'ConfStd':>7}"
    )
    lines.append(hdr1)
    lines.append("-" * 124)
    for r in scenario_reports:
        lines.append(
            f"{r['env']:<23} | "
            f"{r['total_dets']:>6d} | "
            f"{r['retention_pct']:>6.1f}% | "
            f"{r['avg_dets_frame']:>7.2f} | "
            f"{r['count_flicker_std']:>7.2f} | "
            f"{r['empty_frames_pct']:>5.1f}% | "
            f"{r['avg_conf']:>7.3f} | "
            f"{r['low_conf']:>7.3f} | "
            f"{r['high_conf']:>8.3f} | "
            f"{r['conf_std']:>7.3f}"
        )
    lines.append("-" * 124)
    lines.append("")

    # Table 2: Speed & Hardware Load
    lines.append("[2] LATENCY, THROUGHPUT & HARDWARE TELEMETRY SUMMARY")
    lines.append("-" * 124)
    hdr2 = (
        f"{'Environment':<23} | {'E2E FPS':>7} | {'Inf FPS':>7} | {'Inf(ms)':>7} | {'P95(ms)':>7} | "
        f"{'VRAM Peak':>9} | {'GPU Util':>8} | {'GPU Temp':>8} | {'Sys CPU':>7} | {'RAM Peak':>8}"
    )
    lines.append(hdr2)
    lines.append("-" * 124)
    for r in scenario_reports:
        lines.append(
            f"{r['env']:<23} | "
            f"{r['e2e_fps']:>7.1f} | "
            f"{r['pure_inf_fps']:>7.1f} | "
            f"{r['inf_ms']:>7.2f} | "
            f"{r['p95_e2e_ms']:>7.2f} | "
            f"{r['vram_total_peak_mb']:>6.0f} MB | "
            f"{r['gpu_util_avg']:>6.1f}% | "
            f"{r['gpu_temp_peak']:>6.0f} C | "
            f"{r['sys_cpu_avg']:>6.1f}% | "
            f"{r['ram_peak_mb']:>5.0f} MB"
        )
    lines.append("-" * 124)
    lines.append("")

    # Section 3: Detailed Diagnostics per Environment
    lines.append("[3] DETAILED PER-SCENARIO BREAKDOWN & DIAGNOSTICS")
    lines.append("-" * 124)
    for r in scenario_reports:
        lines.append(f"Scenario: {r['env']} ({r['frames']} frames processed)")
        lines.append(
            f"  - Confidence   : Avg={r['avg_conf']:.4f} | Low={r['low_conf']:.4f} | "
            f"High={r['high_conf']:.4f} | StdDev={r['conf_std']:.4f}"
        )
        lines.append(
            f"  - Detections   : Total={r['total_dets']} ({r['retention_pct']:.1f}% of baseline) | "
            f"Avg/Frame={r['avg_dets_frame']:.2f} | Count Flicker StdDev={r['count_flicker_std']:.2f} | "
            f"Zero-Det Frames={r['empty_frames_pct']:.1f}%"
        )
        lines.append(
            f"  - Latency      : Preprocess={r['pre_ms']:.2f}ms | Inference={r['inf_ms']:.2f}ms | "
            f"Postprocess={r['post_ms']:.2f}ms | P95 E2E={r['p95_e2e_ms']:.2f}ms"
        )
        lines.append(
            f"  - GPU Hardware : Total VRAM Avg={r['vram_total_avg_mb']:.0f}MB / Peak={r['vram_total_peak_mb']:.0f}MB | "
            f"Process VRAM Peak={r['vram_proc_peak_mb']:.0f}MB | Core Util Avg={r['gpu_util_avg']:.1f}% (Peak {r['gpu_util_peak']:.0f}%) | "
            f"Peak Temp={r['gpu_temp_peak']:.0f}C | Avg Power={r['gpu_power_avg_w']:.1f}W"
        )
        lines.append(
            f"  - CPU & RAM    : System CPU Avg={r['sys_cpu_avg']:.1f}% (Peak {r['sys_cpu_peak']:.1f}%) | "
            f"Python Process CPU Avg={r['proc_cpu_avg']:.1f}% | Process RAM Peak={r['ram_peak_mb']:.0f}MB"
        )

        # Automated diagnostic flags
        warnings = []
        if r["env"] != "1_Clean_Baseline" and r["retention_pct"] < 80.0:
            warnings.append(f"HIGH DETECTION DROP: Retained only {r['retention_pct']:.1f}% of baseline detections.")
        if r["count_flicker_std"] > 1.5:
            warnings.append(f"HIGH FLICKER: Frame-to-frame object count variance is elevated (StdDev={r['count_flicker_std']:.2f}).")
        if r["p95_e2e_ms"] > 35.0:
            warnings.append(f"LATENCY SPIKE: P95 frame latency ({r['p95_e2e_ms']:.1f}ms) risks bottlenecking 16-stream real-time FPS.")
        if r["gpu_temp_peak"] >= 83.0:
            warnings.append(f"THERMAL THROTTLE RISK: GPU temperature reached {r['gpu_temp_peak']:.0f}C.")

        if warnings:
            for w in warnings:
                lines.append(f"  [!] WARNING    : {w}")
        else:
            lines.append("  [OK] STATUS    : Within nominal accuracy, stability, and hardware thresholds.")
        lines.append("")

    report_text = "\n".join(lines)

    # Display in console
    print("\n" + report_text)

    # Save to TXT file
    out_dir = Path(OUTPUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    txt_path = out_dir / f"benchmark_{video_file.stem}_{ts}.txt"
    txt_path.write_text(report_text, encoding="utf-8")
    print(f"Benchmark report saved to: {txt_path}")


if __name__ == "__main__":
    run_benchmark()