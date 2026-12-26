from collections.abc import Iterator

import fitz  # pyMuPDF里面的fitz包，不要与pip install fitz混淆
import numpy as np
from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document
from tqdm import tqdm

from rag.document_loaders._ocr import get_ocr

# PDF OCR 控制：只对宽高超过页面一定比例（图片宽/页面宽，图片高/页面高）的图片进行 OCR。
# 这样可以避免 PDF 中一些小图片的干扰，提高非扫描版 PDF 处理速度
PDF_OCR_THRESHOLD = (0.6, 0.6)


class OCRPDFLoader(BaseLoader):
    """提取 PDF 正文，仅对覆盖页面主要区域的图片执行 OCR。"""

    def __init__(self, file_path: str) -> None:
        self.file_path = file_path

    def lazy_load(self) -> Iterator[Document]:
        line = self.pdf2text()
        yield Document(page_content=line, metadata={"source": self.file_path})

    def pdf2text(self):
        # Windows 下必须先关闭 PDF，解析中途失败时也要允许删除暂存文件。
        with fitz.open(self.file_path) as doc:
            return self._extract(doc)

    def _extract(self, doc):
        ocr = None
        resp = ""
        for page in tqdm(doc, total=doc.page_count, desc="PDF"):
            text = page.get_text("text")
            resp += text + "\n"
            # 获取图片：获得所有显示的图像的元信息列表。
            # 它适用于所有文档类型，不仅限于 PDF。
            img_list = page.get_image_info(xrefs=True)
            for img in img_list:
                # xref一种编号，指向该图像对象在PDF文件中的位置，程序可以通过这个编号快速定位和提取图像数据。
                if xref := img.get("xref"):
                    # 图像在页面上的位置和尺寸。
                    bbox = img["bbox"]
                    # 检查图片尺寸是否超过设定的阈值
                    if (bbox[2] - bbox[0]) / page.cropbox.width < PDF_OCR_THRESHOLD[0] or (
                        bbox[3] - bbox[1]
                    ) / page.cropbox.height < PDF_OCR_THRESHOLD[1]:
                        continue
                    pix = fitz.Pixmap(doc, xref)
                    if not pix.colorspace:
                        continue
                    if pix.colorspace.n != 3:
                        pix = fitz.Pixmap(fitz.csRGB, pix)
                    pixels = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
                    # PDF 旋转角度为顺时针 90 度的整数倍，转成 OCR 需要的连续 RGB 数组。
                    img_array = np.ascontiguousarray(np.rot90(pixels[:, :, :3], -page.rotation // 90))
                    if ocr is None:
                        ocr = get_ocr()
                    result, _ = ocr(img_array)
                    if result:
                        ocr_result = [line[1] for line in result]
                        resp += "\n".join(ocr_result)
        return resp
