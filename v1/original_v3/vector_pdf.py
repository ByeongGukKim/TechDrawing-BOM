"""Export original PDF content, with optional vector overlays."""
import math
import pymupdf as fitz


def save_view(page, path, clip=None, *, entries=None, legend=None, title=""):
    clip = page.rect if clip is None else page.rect & clip
    if clip.is_empty:
        raise ValueError(f"빈 도면 영역 {path}")
    # Give tiny parts a usable page size without resampling the drawing.
    scale = max(1, min(12, 480/max(clip.width,clip.height)))
    width, height = clip.width*scale, clip.height*scale
    footer = 0 if entries is None else 26 + 14*math.ceil(len(legend)/4)
    with fitz.open() as out:
        view = out.new_page(width=width, height=height+footer)
        if page.get_contents():
            view.show_pdf_page(fitz.Rect(0,0,width,height), page.parent, page.number, clip=clip)
        if entries is not None:
            for text, rect, color, broad in entries:
                box = fitz.Rect(rect) * fitz.Matrix(scale,0,0,scale,-clip.x0*scale,-clip.y0*scale)
                rgb = fitz.sRGB_to_pdf(int(color[1:],16))
                view.draw_rect(box, color=rgb, width=1 if broad else .65)
                x = max(0,min(width-20,box.x0+(3 if broad else 0)))
                y = max(0,box.y0+(2 if broad else -8))
                view.draw_rect((x,y,x+fitz.get_text_length(text,fontsize=6)+3,y+8),
                               color=None,fill=rgb)
                view.insert_text((x+1.5,y+6),text,fontsize=6,color=(1,1,1))
            view.insert_text((6,height+13),title,fontsize=8)
            for j,(label,qty,color) in enumerate(legend):
                view.insert_text((6+j%4*width/4,height+26+j//4*14),f"{label}: {qty}",
                                 fontsize=8,color=fitz.sRGB_to_pdf(int(color[1:],16)))
        out.save(path, deflate=True)
