"""Outil de détourage à la main des R4 : python tools/detourage.py, puis http://127.0.0.1:8766/ (page :
tools/detourage.html).

Trois cartes : à gauche le personnage tel qu'il est aujourd'hui (calques de tools/.cache/calques/) ; au milieu la R4,
qu'on incline à la souris, avec le personnage coché ; à droite un tracé, au pinceau ou par zones. Le tracé est
enregistré dans tools/r4-mains/<numéro>.png (et les zones peintes « l'IA décide », où ViTMatte tranche seul, dans
<numéro>.ia.png) ; « Calculer » adoucit son bord sur les vrais contours (tools/r4.py, refine : ViTMatte dans une
bande le long du bord, à l'intérieur : rien n'est ajouté hors du tracé, sauf dans les zones « l'IA décide ») et
refait le fond derrière (LaMa), pour l'essai.
Zones (tools/zones.py, calculées à la demande) : un clic gauche ajoute un morceau entier au tracé, un clic droit
l'en retire.
« Valider » envoie le tracé sur la vraie carte (python tools/masques.py --carte <numéro> : calques et images de img/)
et change IMG dans sw.js, une fois par commit.
Étape 2, « Finitions », une fois le calque du personnage validé : sur ce calque, au pinceau ou par zones (celles du
calque seul), deux modes : « Contour », le personnage, qui a le contour brillant et son lineart ; « Sans contour », le
décor du calque (flammes, eau, décor au premier plan : ni le contour du personnage, ni son lineart intérieur ;
tools/r4-mains/<numéro>.sans-contour.png). « Aperçu » calcule le contour (tools/masques.py, edges), posé sur la carte
du milieu ; « Valider les finitions » refait les masques de la carte (python tools/masques.py --finitions). Tant
qu'elle n'a pas été peinte, l'étape part des effets que tools/masques.py trouve seul (.x.webp).
"""
import io
import json
import os
import re
import subprocess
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
import masques  # noqa: E402
import r4  # noqa: E402
import zones  # noqa: E402

ROOT = r4.ROOT
CALQUES = r4.CACHE
ESSAI = ROOT / 'tools' / '.cache' / 'detourage'  # essais : calques (.p/.b/.t.png), personnage recollé (.r.png)
PORT = 8766
ID = re.compile(r'^GCG[0-9A-Z]*-[A-Z]*\d+$')
lock = threading.Lock()
lock_save = threading.Lock()
lock_zones = threading.Lock()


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


_r4_time = Path(r4.__file__).stat().st_mtime


def fresh_r4():
    """tools/r4.py relu s'il a changé depuis le lancement (sinon l'outil garderait l'ancien affinage)."""
    global _r4_time
    t = Path(r4.__file__).stat().st_mtime
    if t != _r4_time:
        import importlib
        importlib.reload(r4)
        _r4_time = t
        print('tools/r4.py relu', flush=True)


def compute(i):
    """Le personnage affiné par le tracé, et les trois calques qui vont avec (essai, dans tools/.cache/detourage/)."""
    fresh_r4()
    p = r4_path(i)
    stem = f'{i}(4)'
    clean = r4.f32(Image.open(CALQUES / f'{stem}.illustration.webp').convert('RGB'))
    H, W = clean.shape[:2]
    a4 = r4.f32(Image.open(r4.big(p)).convert('RGB').resize((W, H), Image.BICUBIC))
    ta = r4.f32(Image.open(CALQUES / f'{stem}.couche-t.png').convert('RGBA'))[..., 3]
    ESSAI.mkdir(parents=True, exist_ok=True)
    per = r4.person(p, clean)
    lay = r4.finish(a4, clean, clean, per, np.zeros((H, W), bool), ta)
    r4.L8(per).save(ESSAI / f'{stem}.r.png')
    for k in 'pt':
        Image.fromarray((np.clip(lay[k], 0, 1) * 255 + .5).astype(np.uint8), 'RGBA').save(ESSAI / f'{stem}.{k}.png')
    r4.rgb8(lay['b']).save(ESSAI / f'{stem}.b.png')


def bump_img():
    """IMG de sw.js changé une fois depuis le dernier commit (les images d'une carte ont changé) ; le nouveau nom."""
    f = ROOT / 'sw.js'
    s = f.read_bytes().decode('utf-8')
    pat = re.compile(r"(const IMG = '[^']*-v)(\d+)'")
    now = int(pat.search(s)[2])
    try:
        head = subprocess.run(['git', 'show', 'HEAD:sw.js'], cwd=ROOT, capture_output=True, check=True).stdout
        then = int(pat.search(head.decode('utf-8'))[2])
    except Exception:
        then = now
    if now <= then:
        s = pat.sub(lambda m: f"{m[1]}{then + 1}'", s, count=1)
        f.write_bytes(s.encode('utf-8'))
    return pat.search(s)[0]


def apercu(i):
    """Étape « Finitions » : le contour du personnage et son lineart (sans les zones « sans contour »), à la taille de
    l'outil, dans tools/.cache/detourage/<numéro>(4).e.png (opacité en gris)."""
    p = r4_path(i)
    e = masques.edges(p)
    ESSAI.mkdir(parents=True, exist_ok=True)
    r4.L8(r4.f32(r4.L8(e).resize((zones.TW, zones.TH), Image.BILINEAR))).save(ESSAI / f'{i}(4).e.png')


def validate_finitions(i):
    """Les finitions sur la vraie carte : ses masques refaits, sans ses calques (tools/masques.py --finitions)."""
    r4_path(i)
    out = subprocess.run([sys.executable, str(HERE / 'masques.py'), '--finitions', i], cwd=ROOT, capture_output=True,
                         text=True, encoding='utf-8', errors='replace')
    if out.returncode:
        raise RuntimeError((out.stderr or out.stdout).strip().splitlines()[-1])
    return bump_img()


def validate(i):
    """Le tracé sur la vraie carte : la R4 refaite (tools/masques.py --carte : calques, masques, images de img/)."""
    r4_path(i)
    out = subprocess.run([sys.executable, str(HERE / 'masques.py'), '--carte', i], cwd=ROOT, capture_output=True,
                         text=True, encoding='utf-8', errors='replace')
    if out.returncode:
        raise RuntimeError((out.stderr or out.stdout).strip().splitlines()[-1])
    return bump_img()


FILES = {'main': '', 'ia': '.ia', 'sans-contour': '.sans-contour'}  # tools/r4-mains/<numéro><…>.png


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
        if len(parts) == 2 and parts[0] in ('calques', 'essai', 'mains', 'zones'):
            base = {'calques': CALQUES, 'essai': ESSAI, 'mains': r4.MAINS, 'zones': zones.ZONES}[parts[0]]
            name = parts[1]
            if '/' in name or '\\' in name or name.startswith('.'):
                return self.send_error(400)
            return self.send_file(base / name)
        if len(parts) == 3 and parts[0] == 'auto' and parts[2] == 'x':
            # les effets trouvés seuls (tools/masques.py, sans contour), point de départ de l'étape « Finitions » quand
            # elle n'a pas encore été peinte
            try:
                return self.send_file(r4_path(parts[1]).with_name(f'{parts[1]}(4).{parts[2]}.webp'))
            except KeyError:
                return self.send_error(404)
        self.send_error(404)

    def do_POST(self):
        path, parts = self.route()
        try:
            if len(parts) == 3 and parts[0] == 'api' and parts[1] in FILES:
                # le tracé (<numéro>.png), les zones « l'IA décide » (<numéro>.ia.png) ou la finition « sans contour » ;
                # un fichier de zones ou de finitions vide est retiré
                i = parts[2]
                r4_path(i)
                n = int(self.headers.get('Content-Length', 0))
                if not 0 < n < 20_000_000:
                    return self.send_error(400)
                im = Image.open(io.BytesIO(self.rfile.read(n)))
                if im.format != 'PNG':
                    return self.send_error(400)
                a = np.asarray(im.convert('RGBA'))[..., 3] > 127
                f = r4.MAINS / f'{i}{FILES[parts[1]]}.png'
                if parts[1] != 'main' and not a.any():
                    f.unlink(missing_ok=True)
                else:
                    r4.MAINS.mkdir(parents=True, exist_ok=True)
                    tmp = f.with_name(f'{f.stem}.{threading.get_ident()}.tmp')  # jamais de tracé à moitié écrit
                    Image.fromarray(np.where(a, 255, 0).astype(np.uint8)).save(tmp, 'PNG', optimize=True)
                    with lock_save:
                        os.replace(tmp, f)
                return self.send_json({'ok': True})
            if len(parts) == 3 and parts[:2] == ['api', 'calculer']:
                i = parts[2]
                t = time.time()
                with lock:
                    compute(i)
                return self.send_json({'ok': True, 's': round(time.time() - t, 1)})
            if len(parts) == 3 and parts[:2] == ['api', 'zones']:
                i = parts[2]
                r4_path(i)
                t = time.time()
                with lock_zones:
                    n = zones.segment(i)
                return self.send_json({'ok': True, 'n': n, 's': round(time.time() - t, 1)})
            if len(parts) == 3 and parts[:2] == ['api', 'apercu']:
                i = parts[2]
                t = time.time()
                apercu(i)
                return self.send_json({'ok': True, 's': round(time.time() - t, 1)})
            if len(parts) == 3 and parts[:2] == ['api', 'valider-finitions']:
                i = parts[2]
                t = time.time()
                with lock:
                    img = validate_finitions(i)
                return self.send_json({'ok': True, 's': round(time.time() - t, 1), 'img': img})
            if len(parts) == 3 and parts[:2] == ['api', 'valider']:
                i = parts[2]
                t = time.time()
                with lock:
                    img = validate(i)
                return self.send_json({'ok': True, 's': round(time.time() - t, 1), 'img': img})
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
            for k in ('', '.ia'):
                (r4.MAINS / f'{parts[2]}{k}.png').unlink(missing_ok=True)
            for k in 'rptb':
                (ESSAI / f'{parts[2]}(4).{k}.png').unlink(missing_ok=True)
            return self.send_json({'ok': True})
        self.send_error(404)


if __name__ == '__main__':
    print(f'Détourage : http://127.0.0.1:{PORT}/', flush=True)
    ThreadingHTTPServer(('127.0.0.1', PORT), Handler).serve_forever()
