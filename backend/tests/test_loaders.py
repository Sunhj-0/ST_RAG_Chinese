import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import fitz
from docx import Document
from PIL import Image
from pptx import Presentation
from pptx.util import Inches
from pymupdf.utils import insert_image, new_page

from rag.document_loaders import OCRDOCLoader, OCRPDFLoader, OCRPPTLoader


class LoaderTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.image = self.root / "图片.png"
        Image.new("L", (80, 30), color=128).save(self.image)

    def test_rotated_grayscale_pdf(self):
        path = self.root / "扫描.pdf"
        with fitz.open() as pdf:
            page = new_page(pdf, width=80, height=30)
            insert_image(page, page.rect, filename=str(self.image))
            page.set_rotation(90)
            pdf.save(str(path))
        with patch("rag.document_loaders._pdfloader.get_ocr") as load:
            load.return_value.return_value = ([[None, "识别结果"]], None)
            self.assertIn("识别结果", OCRPDFLoader(str(path)).load()[0].page_content)
            self.assertEqual(load.return_value.call_args.args[0].shape, (80, 30, 3))
        path.rename(self.root / "已关闭.pdf")

    def test_office_text_and_embedded_image(self):
        path = self.root / "文档.docx"
        doc = Document()
        doc.add_paragraph("正文")
        doc.add_table(1, 1).cell(0, 0).text = "表格"
        doc.add_picture(str(self.image))
        doc.save(str(path))
        with patch("rag.document_loaders._docloader.get_ocr") as load:
            load.return_value.return_value = ([[None, "图片"]], None)
            text = OCRDOCLoader(str(path)).load()[0].page_content
            self.assertEqual(text.strip().split(), ["正文", "表格", "图片"])

        path = self.root / "演示.pptx"
        deck = Presentation()
        slide = deck.slides.add_slide(deck.slide_layouts[6])
        slide.shapes.add_textbox(Inches(0), Inches(0), Inches(3), Inches(1)).text = "只有文字"
        deck.save(str(path))
        with patch("rag.document_loaders._pptloader.get_ocr") as load:
            self.assertEqual(OCRPPTLoader(str(path)).load()[0].page_content.strip(), "只有文字")
            load.assert_not_called()
