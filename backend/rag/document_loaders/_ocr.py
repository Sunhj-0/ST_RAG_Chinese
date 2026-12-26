"""按需加载本地 OCR。保留已安装 Paddle 的用户环境，默认使用 ONNX Runtime。"""

from functools import lru_cache
from importlib import import_module


@lru_cache(maxsize=1)
def get_ocr(use_cuda: bool = True):
    try:
        paddle = import_module("rapidocr_paddle")
    except ImportError:
        from rapidocr_onnxruntime import RapidOCR

        return RapidOCR()
    return paddle.RapidOCR(det_use_cuda=use_cuda, cls_use_cuda=use_cuda, rec_use_cuda=use_cuda)
