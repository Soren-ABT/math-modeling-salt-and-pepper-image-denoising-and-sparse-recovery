from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Any, Dict

import numpy as np
import tifffile
from PIL import Image
from skimage import color

logging.getLogger("tifffile").setLevel(logging.ERROR)


def _drop_uninformative_planes(arr: np.ndarray) -> np.ndarray:
    """剔除标准图像集合中声明错误但内容恒定的附加样本平面。"""
    if arr.ndim != 3:
        return arr
    channels = arr.shape[-1]
    if channels == 2:
        extra = arr[..., 1]
        if np.all(extra == extra.flat[0]) and float(extra.flat[0]) in (1.0, 255.0, 65535.0):
            return arr[..., 0]
    if channels == 4:
        alpha = arr[..., 3]
        if np.all(alpha == alpha.flat[0]) and float(alpha.flat[0]) in (1.0, 255.0, 65535.0):
            return arr[..., :3]
    return arr


def _decode_image(path: Path) -> tuple[np.ndarray, Dict[str, Any]]:
    """按问题一正式协议解码；Pillow 失败时由 tifffile 修复异常 TIFF。"""
    try:
        with Image.open(path) as image:
            image.load()
            if image.mode == "P" and path.suffix.casefold() not in {".tif", ".tiff"}:
                array = np.asarray(image.convert("RGB"))
                palette_expanded = True
            else:
                array = np.asarray(image)
                palette_expanded = False
            return array, {
                "decoder": "Pillow",
                "source_mode": image.mode,
                "nonstandard_extra_sample_removed": False,
                "palette_expanded": palette_expanded,
            }
    except Exception as pillow_error:
        if path.suffix.casefold() not in {".tif", ".tiff"}:
            raise
        with tifffile.TiffFile(path) as tif:
            page = tif.pages[0]
            array = page.asarray()
            removed = False
            palette_expanded = False
            if array.ndim == 3 and array.shape[-1] == 2:
                extra = array[..., 1]
                if not np.all(extra == 255):
                    raise ValueError(
                        f"{path.name}: 不支持的双样本 TIFF；第二平面不是恒定 255"
                    ) from pillow_error
                array = array[..., 0]
                removed = True
            if page.colormap is not None:
                if array.ndim != 2:
                    raise ValueError(f"{path.name}: TIFF 调色板索引不是二维数组")
                indices = np.asarray(array, dtype=np.int64)
                colormap = np.asarray(page.colormap, dtype=np.float64)
                if colormap.shape[0] != 3 or indices.max(initial=0) >= colormap.shape[1]:
                    raise ValueError(f"{path.name}: TIFF 调色板非法")
                scale = float(np.iinfo(page.colormap.dtype).max)
                array = np.moveaxis(colormap[:, indices], 0, -1) / scale
                palette_expanded = True
            return array, {
                "decoder": "tifffile",
                "source_mode": str(page.photometric.name),
                "nonstandard_extra_sample_removed": removed,
                "palette_expanded": palette_expanded,
                "pillow_error": type(pillow_error).__name__,
            }


def _to_unit_gray(array: np.ndarray) -> tuple[np.ndarray, str]:
    array = _drop_uninformative_planes(np.asarray(array))
    if array.ndim == 3:
        if array.shape[-1] not in (3, 4):
            raise ValueError(f"不支持的通道数：{array.shape[-1]}")
        gray = color.rgb2gray(array[..., :3])
        conversion = "skimage.color.rgb2gray (0.2125,0.7154,0.0721)"
    elif array.ndim == 2:
        gray = np.asarray(array, dtype=np.float64)
        if np.issubdtype(array.dtype, np.integer):
            dtype_max = float(np.iinfo(array.dtype).max)
            observed_max = float(np.max(gray)) if gray.size else 0.0
            gray /= 255.0 if dtype_max > 255.0 and observed_max <= 255.0 else dtype_max
        elif np.max(gray, initial=0.0) > 1.0:
            gray /= 255.0
        conversion = "identity grayscale"
    else:
        raise ValueError(f"图像必须是二维灰度或三维 RGB/RGBA，实际形状 {array.shape}")
    if not np.all(np.isfinite(gray)):
        raise ValueError("解码后存在非有限像素")
    return np.clip(np.asarray(gray, dtype=np.float64), 0.0, 1.0), conversion


def load_grayscale_with_metadata(
    path: str | Path, quantize_8bit: bool = True
) -> tuple[np.ndarray, Dict[str, Any]]:
    """读取图像并返回问题一兼容灰度数组及可审计元数据。"""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(source)
    array, decoder = _decode_image(source)
    original_shape = list(array.shape)
    original_dtype = str(array.dtype)
    gray, conversion = _to_unit_gray(array)
    if quantize_8bit:
        quantized = np.rint(gray * 255.0).astype(np.uint8)
        result = quantized.astype(np.float64) / 255.0
        processed_bytes = quantized.tobytes()
        quantization = "round-to-nearest uint8 then divide by 255"
    else:
        result = np.asarray(gray, dtype=np.float64)
        processed_bytes = np.ascontiguousarray(result).tobytes()
        quantization = "none"
    result = np.ascontiguousarray(result, dtype=np.float64)
    metadata: Dict[str, Any] = {
        "file_name": source.name,
        "scene": source.stem,
        "width": int(result.shape[1]),
        "height": int(result.shape[0]),
        "raw_size_bytes": int(source.stat().st_size),
        "decoded_shape": original_shape,
        "decoded_dtype": original_dtype,
        "gray_conversion": conversion,
        "quantization": quantization,
        "processed_array_sha256": hashlib.sha256(processed_bytes).hexdigest(),
        **decoder,
    }
    return result, metadata


def load_grayscale(path: str | Path, quantize_8bit: bool = True) -> np.ndarray:
    return load_grayscale_with_metadata(path, quantize_8bit)[0]


def save_grayscale(image: np.ndarray, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.rint(255.0 * np.clip(image, 0.0, 1.0)).astype(np.uint8)
    Image.fromarray(arr, mode="L").save(path)
