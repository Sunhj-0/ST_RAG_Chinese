from pathlib import Path

from langchain_core.documents import Document

from rag.document_loaders._docloader import OCRDOCLoader
from rag.document_loaders._imgloader import OCRIMGLoader
from rag.document_loaders._pdfloader import OCRPDFLoader
from rag.document_loaders._pptloader import OCRPPTLoader

__all__ = [
    "OCRDOCLoader",
    "OCRIMGLoader",
    "OCRPDFLoader",
    "OCRPPTLoader",
    "TextLoader",
]


class TextLoader:
    """保留 Markdown 标记，分块和进度均以原文为准。"""

    def __init__(self, path):
        self.path = Path(path)

    def load(self):
        try:
            text = self.path.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError:
            text = self.path.read_text(encoding="gb18030")
        return [Document(page_content=text)]
