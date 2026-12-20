# 添加当前目录到系统路径
import sys, os
current_path = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_path)

from langchain_community.document_loaders import TextLoader
from langchain_community.document_loaders.markdown import UnstructuredMarkdownLoader

from rag.document_loaders._docloader import OCRDOCLoader
from rag.document_loaders._pptloader import OCRPPTLoader
from rag.document_loaders._imgloader import OCRIMGLoader
from rag.document_loaders._pdfloader import OCRPDFLoader

__all__ = [
    "TextLoader",
    "UnstructuredMarkdownLoader",
    "OCRDOCLoader",
    "OCRPPTLoader",
    "OCRIMGLoader",
    "OCRPDFLoader",
]

