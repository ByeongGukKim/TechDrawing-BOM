"""Regression tests without the user's CAD files."""
import tempfile
import unittest
from pathlib import Path

import pymupdf as fitz

from dimensions import Mark
from detail_index import DetailIndex
from original_v3.vector_pdf import save_view
from review_book import common_book, review_book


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

    def test_drawing_downloads_and_individual_bookmarks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            docs, rows, shared = [], [], []
            for number, code in enumerate(("D1", "D2"), 1):
                (root / code).mkdir()
                docs.append([code, code, str(number), None, None, None, number, f"{code}/map.pdf"])
                for name in ("full_page", "map", "A", "B"):
                    with fitz.open() as source:
                        page = source.new_page(width=200 if name == "A" else 400, height=100)
                        page.insert_text((30, 60), f"{code}-{name}")
                        page.draw_rect((25, 30, 120, 80))
                        source.save(root / code / f"{name}.pdf")
                for label in ("A", "B") if code == "D1" else ("A",):
                    path = f"{code}/{label}.pdf"
                    rows.append([code, code, label, "part", "", 1, None, path])
                    item = dict(code=code, label=label, path=path, size="10 x 20", qty=1)
                    if label == "A":
                        shared.append(item)
                    else:
                        single = dict(item, reason="unique")
            groups = [dict(id="P001", drawings=2, total=2, size="10 x 20", estimated=False,
                           variants=[dict(note="", total=2, items=shared)])]
            review_book(root, dict(docs=docs, rows=rows, groups=groups, excluded=[single]))
            common_book(root, groups, [single])
            reports = root / "reports"
            self.assertEqual({p.name for p in reports.glob("*.pdf")}, {"D1.pdf", "D2.pdf", "BOM_common.pdf"})
            for code in ("D1", "D2"):
                with fitz.open(reports / f"{code}.pdf") as book:
                    labels = "AB" if code == "D1" else "A"
                    self.assertEqual(len(book), 2 + len(labels))
                    self.assertIn(f"{code}-full_page", book[0].get_text())
                    self.assertIn(f"{code}-map", book[1].get_text())
                    for index, label in enumerate(labels, 2):
                        with fitz.open(root / code / f"{label}.pdf") as source:
                            self.assertEqual(book[index].rect, source[0].rect)
                            self.assertEqual(book[index].read_contents(), source[0].read_contents())
                            self.assertEqual(book[index].get_drawings(), source[0].get_drawings())
                        bookmark = book.get_toc()[index+1]
                        self.assertEqual(bookmark[2], index+1)
                        self.assertIn("P001-1" if label == "A" else "P002", bookmark[1])
            with fitz.open(reports / "BOM_common.pdf") as book:
                self.assertEqual(len(book), 3)
                self.assertEqual([(level, title.split()[0], n) for level, title, n in book.get_toc()],
                                 [(1, "P001", 1), (2, "P001", 2), (1, "P002", 3)])
                for index, label in [(0, "A"), (2, "B")]:
                    with fitz.open(root / "D1" / f"{label}.pdf") as source:
                        self.assertEqual(book[index].rect, source[0].rect)
                        self.assertEqual(book[index].read_contents(), source[0].read_contents())
                        self.assertEqual(book[index].get_drawings(), source[0].get_drawings())
                self.assertIn("D2-A", book[1].get_text())
                self.assertNotIn("D1-A", book[1].get_text())

    def test_large_group_continues_without_duplicate_parts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            items = []
            for n in range(9):
                code = f"D{n}"
                with fitz.open() as source:
                    source.new_page().insert_text((30, 60), f"view-{n}")
                    source.save(root / f"{code}.pdf")
                items.append(dict(code=code, label="A", qty=1, size="10 x 20",
                                  estimated=n != 8, path=f"{code}.pdf"))
            group = dict(id="P001", size="10 x 20", drawings=9, total=9, estimated=True,
                         variants=[dict(note="TAP", total=9, items=items)])
            common_book(root, [group])
            with fitz.open(root / "reports" / "BOM_common.pdf") as book:
                self.assertEqual(len(book), 3)
                self.assertIn("view-8", book[0].get_text())
                text = "".join(page.get_text() for page in book)
                for n in range(9):
                    self.assertEqual(text.count(f"view-{n}"), 1)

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
