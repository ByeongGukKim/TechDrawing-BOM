"""Regression tests without the user's CAD files."""
import tempfile
import unittest
from pathlib import Path

import pymupdf as fitz

from dimensions import Mark
from detail_index import DetailIndex
from original_v3.vector_pdf import save_view


class PdfTests(unittest.TestCase):
    def test_view_keeps_text_and_vectors(self):
        with tempfile.TemporaryDirectory() as tmp, fitz.open() as source:
            p = source.new_page()
            p.draw_rect((45, 45, 140, 80))
            p.insert_text((50, 65), "M5 TAP DP10", fontsize=7)
            target = Path(tmp) / "detail.pdf"
            save_view(p, target, fitz.Rect(40, 40, 150, 90))
            with fitz.open(target) as view:
                self.assertFalse(view[0].get_images())
                self.assertTrue(view[0].get_drawings())
                self.assertIn("M5 TAP DP10", view[0].get_text())

    def test_short_outside_dimension_and_missing_axis(self):
        with fitz.open() as source:
            page = source.new_page()
            for a,b in [((10,10),(45,10)),((10,20),(45,20)),
                        ((10,10),(10,20)),((45,10),(45,20)),
                        ((46,10),(64,10)),((46,20),(64,20))]:
                page.draw_line(a,b)
            detail = DetailIndex(page, page.get_drawings())
            detail.scales = {1}
            detail.labels = [[], [(34,60,"10",fitz.Rect(50,30,60,38))]]
            detail.arrows = {(1,60): {10,20}}
            _, marks = detail.find((35,10), Mark)
            self.assertEqual([(m.axis,m.text) for m in marks], [(1,"10")])
            detail.labels[1][0] = (34,60,"15",fitz.Rect(50,30,60,38))
            self.assertIsNone(detail.find((35,10), Mark))


if __name__ == "__main__":
    unittest.main()
