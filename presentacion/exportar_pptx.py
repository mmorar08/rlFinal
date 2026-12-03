"""Genera presentacion.pptx a partir de diapositivas.html.

Cada diapositiva se renderiza con Chrome como imagen de fondo, y los GIF de la
diapositiva de vídeos se colocan encima como imágenes animadas (PowerPoint y
Keynote las reproducen; un PDF no).
Uso: uv run --with python-pptx python presentacion/exportar_pptx.py
"""
import re
import subprocess
import tempfile
from pathlib import Path

from pptx import Presentation
from pptx.util import Emu

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
AQUI = Path(__file__).resolve().parent
ANCHO, ALTO = 1280, 720
EMU_PX = 9525  # EMU por píxel CSS (96 ppp)

html = (AQUI / "diapositivas.html").read_text()
n = html.count('<section class="s')
tmp = Path(tempfile.mkdtemp())

prs = Presentation()
prs.slide_width, prs.slide_height = Emu(ANCHO * EMU_PX), Emu(ALTO * EMU_PX)

for i in range(1, n + 1):
    solo = html.replace(
        "<head>",
        f'<head><base href="{AQUI.as_uri()}/"><style>body{{background:#fcfcfb}} '
        f"section.s{{display:none !important}} "
        f"section.s:nth-of-type({i}){{display:flex !important}}</style>",
        1,
    )
    # los GIF de esta diapositiva se ponen encima del fondo, en la misma posición, para que se animen
    secciones = re.split(r"(?=<section class=\"s)", html)[1:]
    gifs = re.findall(r'<img src="(\.\./resultados/e\d/video\.gif)" style="position:absolute; '
                      r'left:(\d+)px; top:(\d+)px; width:(\d+)px; height:(\d+)px">', secciones[i - 1])
    f = tmp / f"s{i}.html"
    f.write_text(solo)
    png = tmp / f"s{i}.png"
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars",
                    f"--window-size={ANCHO},{ALTO}", "--force-device-scale-factor=1.5",
                    f"--screenshot={png}", f.as_uri()], capture_output=True, check=True)
    s = prs.slides.add_slide(prs.slide_layouts[6])
    s.shapes.add_picture(str(png), 0, 0, prs.slide_width, prs.slide_height)
    for ruta, x, y, w, h in gifs:
        s.shapes.add_picture(str((AQUI / ruta).resolve()), Emu(int(x) * EMU_PX), Emu(int(y) * EMU_PX),
                             Emu(int(w) * EMU_PX), Emu(int(h) * EMU_PX))
    print(f"diapositiva {i}: {len(gifs)} GIF")

prs.save(AQUI / "presentacion.pptx")
print("guardado", AQUI / "presentacion.pptx")
