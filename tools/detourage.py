"""Outil de détourage à la main des R4 : python tools/detourage.py, puis http://127.0.0.1:8766/ (page :
tools/detourage.html).

Trois cartes : à gauche le personnage tel qu'il est aujourd'hui (calques de tools/.cache/calques/) ; au milieu la R4,
qu'on incline à la souris, avec le personnage coché ; à droite un tracé grossier, au pinceau. Le tracé est enregistré
dans tools/r4-mains/<numéro>.png ; « Calculer » l'affine par les modèles (tools/r4.py, refine : bande d'incertitude
autour du tracé, où décident BiRefNet, isnetis, SAM et ToonOut) et refait le fond derrière (LaMa), pour l'essai.
Les calques définitifs : python tools/masques.py (le tracé compte parmi les sources de tools/calques.py).
"""
import io
import json
import re
import sys
import threading
import time
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlparse, unquote

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r4  # noqa: E402

ROOT = r4.ROOT
CALQUES = r4.CACHE
ESSAI = ROOT / 'tools' / '.cache' / 'detourage'  # essais : personnage auto (.auto.png), calques (.p/.b/.t.png), .r.png
PORT = 8766
ID = re.compile(r'^GCG[0-9A-Z]*-[A-Z]*\d+$')
lock = threading.Lock()


def cards():
    out = []
    for f in sorted(CALQUES.glob('*(4).illustration.webp')):
        i = f.name.split('(')[0]
        if ID.match(i):
            out.append({'id': i, 'main': (r4.MAINS / f'{i}.png').exists()})
    return out


def r4_path(i):
    p = ROOT / 'img' / i.split('-')[0] / f'{i}(4).webp'
    if not ID.match(i) or not p.exists():
        raise KeyError(i)
    return p


def compute(i):
    """Le personnage affiné par le tracé, et les trois calques qui vont avec (essai, dans tools/.cache/detourage/)."""
    p = r4_path(i)
    stem = f'{i}(4)'
    clean = r4.f32(Image.open(CALQUES / f'{stem}.illustration.webp').convert('RGB'))
    H, W = clean.shape[:2]
    a4 = r4.f32(Image.open(r4.big(p)).convert('RGB').resize((W, H), Image.BICUBIC))
    ta = r4.f32(Image.open(CALQUES / f'{stem}.couche-t.png').convert('RGBA'))[..., 3]
    ESSAI.mkdir(parents=True, exist_ok=True)
    fa = ESSAI / f'{stem}.auto.png'
    if fa.exists():
        auto = r4.f32(Image.open(fa).convert('L'))
    else:
        auto = r4.auto_person(p, clean)
        r4.L8(auto).save(fa)
    per = r4.person(p, clean, auto=auto)
    lay = r4.finish(a4, clean, clean, per, np.zeros((H, W), bool), ta)
    r4.L8(per).save(ESSAI / f'{stem}.r.png')
    for k in 'pt':
        Image.fromarray((np.clip(lay[k], 0, 1) * 255 + .5).astype(np.uint8), 'RGBA').save(ESSAI / f'{stem}.{k}.png')
    r4.rgb8(lay['b']).save(ESSAI / f'{stem}.b.png')


class Handler(SimpleHTTPRequestHandler):
    def log_message(self, fmt, *args):
        if '/api/' in self.path:
            super().log_message(fmt, *args)

    def send_json(self, obj, code=200):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def send_file(self, f):
        if not f.is_file():
            return self.send_error(404)
        b = f.read_bytes()
        ext = f.suffix.lower()
        self.send_response(200)
        self.send_header('Content-Type', {'.html': 'text/html; charset=utf-8', '.png': 'image/png', '.webp': 'image/webp'}.get(ext, 'application/octet-stream'))
        self.send_header('Content-Length', str(len(b)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(b)

    def route(self):
        path = unquote(urlparse(self.path).path)
        parts = path.strip('/').split('/')
        return path, parts

    def do_GET(self):
        path, parts = self.route()
        if path == '/':
            return self.send_file(HERE / 'detourage.html')
        if path == '/api/cartes':
            return self.send_json(cards())
        if len(parts) == 2 and parts[0] in ('calques', 'essai', 'mains'):
            base = {'calques': CALQUES, 'essai': ESSAI, 'mains': r4.MAINS}[parts[0]]
            name = parts[1]
            if '/' in name or '\\' in name or name.startswith('.'):
                return self.send_error(400)
            return self.send_file(base / name)
        self.send_error(404)

    def do_POST(self):
        path, parts = self.route()
        try:
            if len(parts) == 3 and parts[:2] == ['api', 'main']:
                i = parts[2]
                r4_path(i)
                n = int(self.headers.get('Content-Length', 0))
                if not 0 < n < 20_000_000:
                    return self.send_error(400)
                im = Image.open(io.BytesIO(self.rfile.read(n)))
                if im.format != 'PNG':
                    return self.send_error(400)
                a = np.asarray(im.convert('RGBA'))[..., 3]
                r4.MAINS.mkdir(parents=True, exist_ok=True)
                Image.fromarray(np.where(a > 127, 255, 0).astype(np.uint8)).save(r4.MAINS / f'{i}.png', optimize=True)
                return self.send_json({'ok': True})
            if len(parts) == 3 and parts[:2] == ['api', 'calculer']:
                i = parts[2]
                t = time.time()
                with lock:
                    compute(i)
                return self.send_json({'ok': True, 's': round(time.time() - t, 1)})
        except KeyError:
            return self.send_error(404)
        except Exception as e:  # l'erreur s'affiche dans la page
            import traceback
            traceback.print_exc()
            return self.send_json({'ok': False, 'erreur': f'{type(e).__name__}: {e}'}, 500)
        self.send_error(404)

    def do_DELETE(self):
        path, parts = self.route()
        if len(parts) == 3 and parts[:2] == ['api', 'main']:
            try:
                r4_path(parts[2])
            except KeyError:
                return self.send_error(404)
            (r4.MAINS / f'{parts[2]}.png').unlink(missing_ok=True)
            for k in 'rptb':
                (ESSAI / f'{parts[2]}(4).{k}.png').unlink(missing_ok=True)
            return self.send_json({'ok': True})
        self.send_error(404)


if __name__ == '__main__':
    print(f'Détourage : http://127.0.0.1:{PORT}/', flush=True)
    ThreadingHTTPServer(('127.0.0.1', PORT), Handler).serve_forever()
