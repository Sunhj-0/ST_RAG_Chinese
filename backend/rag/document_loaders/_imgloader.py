from collections.abc import Iterator

from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document

from rag.document_loaders._ocr import get_ocr


class OCRIMGLoader(BaseLoader):
    """用本地 OCR 识别单张图片。"""

    def __init__(self, img_path: str) -> None:
        self.img_path = img_path

    def lazy_load(self) -> Iterator[Document]:
        line = self.img2text()
        yield Document(page_content=line, metadata={"source": self.img_path})

    def img2text(self):
        resp = ""
        ocr = get_ocr()
        result, _ = ocr(self.img_path)
        if result:
            ocr_result = [line[1] for line in result]
            resp += "\n".join(ocr_result)
        return resp
