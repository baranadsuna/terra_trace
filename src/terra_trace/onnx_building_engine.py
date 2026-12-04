# -*- coding: utf-8 -*-
"""
TerraTrace - Deep Learning ONNX Satellite Building Segmentation Engine.

Supports pre-trained open-licensed geospatial ONNX models running directly
inside QGIS via `onnxruntime` (CPU multi-thread AVX2, zero PyTorch required):
  1. `ai_dinov3` (Default, Recommended):
     HOTOSM fAIr DINOv3 ViT-S/16 + UPerNet (`hotosm/dinov3s-buildings`, CC-BY-4.0)
     - Input: [1, 3, 256, 256] NCHW ImageNet-normalized RGB float32
     - Output: [1, 3, 256, 256] logits -> softmax [building_interior, building_boundary, background]
  2. `ai_unet` (Fast Lite, ~30 MB):
     GeoBase U-Net (`geobase/building-footprint-segmentation`)
     - Input: [1, 256, 256, 3] NHWC [0, 1] RGB float32
     - Output: [1, 256, 256, 1] building probability

Peer-Reviewed Architectural Foundations (Crossref Verified):
  - Ronneberger, Fischer & Brox (2015), U-Net, DOI: 10.1007/978-3-319-24574-4_28
  - Xiao et al. (2018), UPerNet, DOI: 10.1007/978-3-030-01228-1_26
"""

import os
import urllib.request
from typing import Callable, Dict, Optional, Tuple

import numpy as np

from .qt_compat import log_info, log_warning

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

AI_MODEL_CATALOG: Dict[str, Dict[str, object]] = {
    "ai_dinov3": {
        "name": "HOTOSM fAIr DINOv3-S/16 + UPerNet (High Accuracy)",
        "filename": "hotosm_dinov3s_buildings.onnx",
        "url": "https://huggingface.co/hotosm/dinov3s-buildings/resolve/main/model.onnx",
        "tile_size": 256,
        "stride": 192,
        "default_thresh": 0.50,
        "layout": "NCHW",
        "norm": "imagenet",
        "multi_channel_boundary": True,
        "size_mb": 210,
    },
    "ai_unet": {
        "name": "GeoBase U-Net Buildings (Fast Lite · 30 MB)",
        "filename": "geobase_unet_buildings.onnx",
        "url": "https://huggingface.co/geobase/building-footprint-segmentation/resolve/main/onnx/model.onnx",
        "tile_size": 256,
        "stride": 192,
        "default_thresh": 0.42,
        "layout": "NHWC",
        "norm": "0_1",
        "multi_channel_boundary": False,
        "size_mb": 30,
    },
}

_SESSION_CACHE: Dict[str, object] = {}


def is_onnxruntime_available() -> bool:
    """Return True if onnxruntime can be imported cleanly in this QGIS Python environment."""
    try:
        import onnxruntime  # noqa: F401
        return True
    except Exception:
        return False


def get_models_cache_dir() -> str:
    """Return local user cache directory for ONNX model weights (outside plugin zip & Desktop)."""
    base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
    cache_dir = os.path.join(base, "TerraTrace", "models")
    os.makedirs(cache_dir, exist_ok=True)
    return cache_dir


def get_model_path(model_id: str) -> str:
    spec = AI_MODEL_CATALOG.get(model_id, AI_MODEL_CATALOG["ai_dinov3"])
    return os.path.join(get_models_cache_dir(), str(spec["filename"]))


def is_model_cached(model_id: str) -> bool:
    p = get_model_path(model_id)
    return os.path.exists(p) and os.path.getsize(p) > 1_000_000


def ensure_model_downloaded(
    model_id: str,
    progress_cb: Optional[Callable[[int], None]] = None,
) -> str:
    """
    Ensure the requested ONNX model exists in the local cache directory.
    Downloads atomically via `.part` temporary file if missing.
    """
    if model_id not in AI_MODEL_CATALOG:
        model_id = "ai_dinov3"
    target = get_model_path(model_id)
    if os.path.exists(target) and os.path.getsize(target) > 1_000_000:
        return target

    url = str(AI_MODEL_CATALOG[model_id]["url"])
    part_path = target + ".part"
    log_info(f"Downloading TerraTrace AI model '{model_id}' from {url} -> {target}")

    req = urllib.request.Request(url, headers={"User-Agent": "TerraTrace-QGIS/3.0"})
    with urllib.request.urlopen(req, timeout=180) as resp:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        chunk_sz = 1024 * 256
        with open(part_path, "wb") as fp:
            while True:
                buf = resp.read(chunk_sz)
                if not buf:
                    break
                fp.write(buf)
                done += len(buf)
                if progress_cb is not None and total > 0:
                    progress_cb(min(99, int(100 * done / total)))

    os.replace(part_path, target)
    log_info(f"Cached TerraTrace AI model '{model_id}' ({os.path.getsize(target)} bytes).")
    return target


def _get_or_load_session(model_id: str, progress_cb: Optional[Callable[[int], None]] = None):
    if model_id in _SESSION_CACHE:
        return _SESSION_CACHE[model_id]
    import onnxruntime as ort

    model_path = ensure_model_downloaded(model_id, progress_cb=progress_cb)
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.enable_cpu_mem_arena = True
    opts.enable_mem_pattern = True
    # Use high-throughput physical threads while keeping headroom for QGIS GUI responsiveness
    cpu_cnt = os.cpu_count() or 8
    opts.intra_op_num_threads = max(4, min(10, cpu_cnt - 4))
    sess = ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])
    _SESSION_CACHE[model_id] = sess
    return sess


def _make_cosine_weight_window(tile_size: int) -> np.ndarray:
    """Smooth 2D raised-cosine window for seamless overlapping tile blending."""
    axis = np.sin(np.linspace(0.0, np.pi, tile_size, dtype=np.float32))
    w1d = 0.15 + 0.85 * (axis * axis)
    return np.outer(w1d, w1d).astype(np.float32)


def _compute_tile_starts(length: int, tile_size: int, stride: int) -> list:
    if length <= tile_size:
        return [0]
    starts = list(range(0, length - tile_size + 1, stride))
    if starts[-1] != length - tile_size:
        starts.append(length - tile_size)
    return starts


def infer_building_maps(
    rgb_float01: np.ndarray,
    model_id: str = "ai_dinov3",
    progress_cb: Optional[Callable[[int], None]] = None,
    active_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Run seamless overlapping ONNX sliding-window inference on an (H, W, 3) float32 RGB image in [0, 1].
    When `active_mask` is provided (e.g. for rotated polygons or circles), tiles lying wholly outside
    the 24 px border-dilated mask are skipped to save compute without losing edge context.
    Returns (prob_building, prob_boundary), both float32 arrays of shape (H, W) in [0.0, 1.0].
    """
    if model_id not in AI_MODEL_CATALOG:
        model_id = "ai_dinov3"
    spec = AI_MODEL_CATALOG[model_id]
    tile_size = int(spec["tile_size"])
    stride = int(spec["stride"])
    layout = str(spec["layout"])
    norm_mode = str(spec["norm"])
    has_boundary = bool(spec["multi_channel_boundary"])

    sess = _get_or_load_session(model_id, progress_cb=progress_cb)
    in_name = sess.get_inputs()[0].name

    h, w, _ = rgb_float01.shape
    pad_h = max(0, tile_size - h)
    pad_w = max(0, tile_size - w)
    if pad_h > 0 or pad_w > 0:
        padded = np.pad(rgb_float01, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
    else:
        padded = rgb_float01

    padded_mask: Optional[np.ndarray] = None
    if active_mask is not None and active_mask.shape == (h, w):
        from scipy import ndimage as ndi

        if pad_h > 0 or pad_w > 0:
            padded_mask = np.pad(
                active_mask.astype(bool, copy=False),
                ((0, pad_h), (0, pad_w)),
                mode="constant",
                constant_values=False,
            )
        else:
            padded_mask = active_mask.astype(bool, copy=False)
        padded_mask = ndi.binary_dilation(padded_mask, iterations=24)

    ph, pw, _ = padded.shape
    ys = _compute_tile_starts(ph, tile_size, stride)
    xs = _compute_tile_starts(pw, tile_size, stride)

    acc_bldg = np.zeros((ph, pw), dtype=np.float32)
    acc_edge = np.zeros((ph, pw), dtype=np.float32)
    acc_w = np.zeros((ph, pw), dtype=np.float32)
    win_w = _make_cosine_weight_window(tile_size)

    total_tiles = len(ys) * len(xs)
    done_tiles = 0

    for y0 in ys:
        for x0 in xs:
            if padded_mask is not None and not np.any(
                padded_mask[y0 : y0 + tile_size, x0 : x0 + tile_size]
            ):
                acc_w[y0 : y0 + tile_size, x0 : x0 + tile_size] += win_w
                done_tiles += 1
                if progress_cb is not None:
                    progress_cb(int(100 * done_tiles / max(total_tiles, 1)))
                continue

            patch = padded[y0 : y0 + tile_size, x0 : x0 + tile_size, :].astype(np.float32, copy=False)
            if norm_mode == "imagenet":
                x_in = (patch - _IMAGENET_MEAN) / _IMAGENET_STD
            else:
                x_in = patch

            if layout == "NCHW":
                tensor = np.transpose(x_in, (2, 0, 1))[None, ...].astype(np.float32, copy=False)
            else:
                tensor = x_in[None, ...].astype(np.float32, copy=False)

            raw_out = sess.run(None, {in_name: tensor})[0]
            out_sq = np.squeeze(raw_out)

            if has_boundary and out_sq.ndim == 3 and out_sq.shape[0] >= 3:
                # HOTOSM DINOv3 3-class softmax: ch0=building interior, ch1=boundary seam, ch2=background
                shifted = out_sq - np.max(out_sq, axis=0, keepdims=True)
                ex = np.exp(shifted)
                sm = ex / np.sum(ex, axis=0, keepdims=True)
                p_bldg = sm[0].astype(np.float32)
                p_edge = sm[1].astype(np.float32)
            else:
                if out_sq.ndim == 3:
                    p_raw = out_sq[0] if out_sq.shape[0] == 1 else out_sq[..., 0]
                else:
                    p_raw = out_sq
                if float(p_raw.min()) < -0.01 or float(p_raw.max()) > 1.01:
                    p_bldg = (1.0 / (1.0 + np.exp(-np.clip(p_raw, -20.0, 20.0)))).astype(np.float32)
                else:
                    p_bldg = np.clip(p_raw, 0.0, 1.0).astype(np.float32)
                p_edge = np.zeros_like(p_bldg, dtype=np.float32)

            acc_bldg[y0 : y0 + tile_size, x0 : x0 + tile_size] += p_bldg * win_w
            acc_edge[y0 : y0 + tile_size, x0 : x0 + tile_size] += p_edge * win_w
            acc_w[y0 : y0 + tile_size, x0 : x0 + tile_size] += win_w

            done_tiles += 1
            if progress_cb is not None:
                progress_cb(int(100 * done_tiles / max(total_tiles, 1)))

    denom = np.maximum(acc_w, 1e-6)
    prob_bldg = (acc_bldg / denom)[:h, :w]
    prob_edge = (acc_edge / denom)[:h, :w]
    return np.clip(prob_bldg, 0.0, 1.0), np.clip(prob_edge, 0.0, 1.0)
