"""Place the hand-drawn A panels without stretching; retain original vectors in PDF.

PyMuPDF (fitz) is used when it is installed (plotting/requirements_manual_panels.txt).  Without it, raster formats
use Poppler's pdftoppm and the PDF is composed with pypdf; both routes keep the vector panel in the PDF output.
"""
import io
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

import figstyle as fs

ASSETS = Path(__file__).resolve().parent / 'assets'
PT_PER_CM = 72 / 2.54
try:
    import pymupdf as fitz
    HAVE_FITZ = True
except ImportError:
    try:
        import fitz
        HAVE_FITZ = True
    except ImportError:
        fitz = None
        HAVE_FITZ = False


def _path(filename):
    path = ASSETS / filename
    if not path.is_file():
        raise FileNotFoundError(f'Hand-drawn panel not found: {path}')
    return path


def _page_size(filename):
    path = _path(filename)
    if HAVE_FITZ:
        with fitz.open(path) as doc:
            if len(doc) < 1:
                raise ValueError(f'{path}: PDF has no pages')
            return doc[0].rect.width, doc[0].rect.height
    from pypdf import PdfReader
    pages = PdfReader(str(path)).pages
    if len(pages) < 1:
        raise ValueError(f'{path}: PDF has no pages')
    return float(pages[0].mediabox.width), float(pages[0].mediabox.height)


def pdf_panel_height(filename, width_cm):
    w, h = _page_size(filename)
    return width_cm * h / w


def _raster(filename, width_cm, dpi=600):
    path = _path(filename)
    if HAVE_FITZ:
        with fitz.open(path) as doc:
            page = doc[0]
            scale = width_cm * fs.CM * dpi / page.rect.width
            pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
            return np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    exe = shutil.which('pdftoppm')
    if exe is None:
        raise ImportError('Hand-drawn panels require PyMuPDF (plotting/requirements_manual_panels.txt) or pdftoppm')
    from PIL import Image
    res = width_cm * fs.CM * dpi * 72 / _page_size(filename)[0]
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / 'panel'
        subprocess.run([exe, '-f', '1', '-l', '1', '-png', '-singlefile', '-r', f'{res:.3f}', str(path), str(out)],
                       check=True)
        return np.asarray(Image.open(str(out) + '.png').convert('RGB'))


def add_pdf_panel(fig, filename, x, y, width_cm):
    """Top-left position and width in cm; height follows the original page aspect ratio."""
    height_cm = pdf_panel_height(filename, width_cm)
    rgb = _raster(filename, width_cm)
    ax = fs.axes(fig, x, y, width_cm, height_cm)
    ax.set_axis_off()
    ax.imshow(rgb, aspect='auto', interpolation='none')
    if not hasattr(fig, '_pdf_panels'):
        fig._pdf_panels = []
    fig._pdf_panels.append((ax, filename, x, y, width_cm, height_cm))
    return height_cm


def save_with_pdf_panels(fig, stem, outdir=fs.FIG_DIR, formats=fs.FORMATS):
    """Compose original PDF pages over blank slots; raster formats use 600-dpi panels."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    panels = fig._pdf_panels
    if 'pdf' in formats:
        buf = io.BytesIO()
        try:
            for ax, *_ in panels:
                ax.set_visible(False)
            fig.savefig(buf, format='pdf', metadata={'CreationDate': None})
        finally:
            for ax, *_ in panels:
                ax.set_visible(True)
        if HAVE_FITZ:
            with fitz.open(stream=buf.getvalue(), filetype='pdf') as doc:
                page = doc[0]
                for _, filename, x, y, w, h in panels:
                    rect = fitz.Rect(x * PT_PER_CM, y * PT_PER_CM, (x + w) * PT_PER_CM, (y + h) * PT_PER_CM)
                    with fitz.open(_path(filename)) as panel:
                        page.show_pdf_page(rect, panel, 0, keep_proportion=True)
                doc.save(outdir / f'{stem}.pdf', garbage=4, deflate=True)
        else:
            from pypdf import PdfReader, PdfWriter, Transformation
            base = PdfReader(io.BytesIO(buf.getvalue())).pages[0]
            H = float(base.mediabox.height)
            for _, filename, x, y, w, h in panels:
                pg = PdfReader(str(_path(filename))).pages[0]
                mb = pg.mediabox
                s = w * PT_PER_CM / float(mb.width)
                tx = x * PT_PER_CM - float(mb.left) * s
                ty = H - (y + h) * PT_PER_CM - float(mb.bottom) * s
                base.merge_transformed_page(pg, Transformation().scale(s, s).translate(tx, ty))
            wr = PdfWriter()
            wr.add_page(base)
            with open(outdir / f'{stem}.pdf', 'wb') as f:
                wr.write(f)
    # Render PNG from the composed vector PDF to avoid a second raster resampling of the A panel.
    png_from_pdf = 'pdf' in formats and 'png' in formats
    other_formats = tuple(ext for ext in formats if ext != 'pdf' and (ext != 'png' or not png_from_pdf))
    if other_formats:
        fs.save(fig, stem, outdir, other_formats)
    if png_from_pdf:
        pdf_path = outdir / f'{stem}.pdf'
        if HAVE_FITZ:
            with fitz.open(pdf_path) as doc:
                doc[0].get_pixmap(dpi=600, alpha=False).save(outdir / f'{stem}.png')
        else:
            exe = shutil.which('pdftoppm')
            if exe is None:
                raise ImportError('High-resolution PNG export requires PyMuPDF or pdftoppm')
            subprocess.run([exe, '-f', '1', '-singlefile', '-png', '-r', '600',
                            str(pdf_path), str(outdir / stem)], check=True)
    return [outdir / f'{stem}.{ext}' for ext in formats]
