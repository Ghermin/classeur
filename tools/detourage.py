"""Outil d'édition des masques du personnage : python tools/detourage.py, puis http://127.0.0.1:8766/ (page :
tools/detourage.html).

Pour le moment, seulement le masque du personnage (et de ce qui est au premier plan) des R3 et des R4 de personnage,
sur la carte d'origine agrandie (@2x, affichée en 1376 × 1920). Au départ, le détourage automatique (tools/personnage.py, <carte>.auto.png) ; au pinceau, au lasso ou par zones (tools/zones.py :
un clic ajoute ou retire un morceau entier, un flocon, un éclat de glace ; Maj : les grosses zones), on ajoute ou on
retire. Les zones sont calculées à la demande si elles manquent (~40 s à 1,5 min) ; « Recalculer les zones » les
recoupe sur le masque enregistré. Bord (tools/affiner.py) : « Coller au lineart », « Lisser ».
« Enregistrer » garde le masque dans tools/.cache/masques/<carte>.png, refait les masques de la carte à toutes les
raretés (la R3 sert aussi aux R1 et R2 : tools/personnage.py, tools/calques_r1.py, tools/calques_r2.py) puis ceux de la page
(tools/masques.py), et change MASQUES dans sw.js, une fois par commit. « Revenir à l'automatique » efface le masque
édité : la carte reprend le détourage automatique, comme toutes les cartes sans masque édité.
Le site est servi aussi (http://127.0.0.1:8766/index.html) pour voir le résultat avec le bouton « Masques ».

Calques du holo « amazing » (depuis le 2026-12-08, Noëlle R4) : tools/amazing.py garde chacun de ses masques sans perte
dans tools/.cache/masques/<carte>.holo.<nom>.png ; l'outil les montre, cochés un à un, chacun dans sa couleur, du
dessous au dessus (HOLO), pour voir comment ils sont agencés. Un seul s'édite pour le moment (demandé le 2026-12-08) :
la zone du personnage. C'est le masque du personnage de l'outil : une fois enregistré, il fait foi pour le holo (son
contour, sa gravure : personnage_dessine dans tools/amazing.py), qui est recalculé en tâche de fond (HOLO_GEN, quelques
minutes, en priorité basse ; /api/holo-etat/<carte> dit où il en est). « Partir de la zone du holo » reprend comme
masque le personnage tel que le holo le voit. Zoom : molette, boutons en bas à gauche, + et − (jusqu'à 16 fois, pixels
nets), pour dessiner au pixel près.
"""
import io
import re
import os
import subprocess
import sys
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import personnage  # noqa: E402
import zones  # noqa: E402
import affiner  # noqa: E402

ROOT = personnage.ROOT
MASQUES = personnage.MASQUES
PORT = 8766
STEM = re.compile(r'^GCG[0-9A-Z]*-[A-Z]*\d+\([34]\)$')
lock = threading.Lock()
lock_zones = threading.Lock()
lock_holo = threading.Lock()
# cartes dont le holo se recalcule quand la zone du personnage change : le script qui le fait
HOLO_GEN = {'GCG01B-C014(4)': 'amazing.py'}
_holo = {}
_jpeg = {}


def names():
    """Nom anglais de chaque carte, pris dans le catalogue (js/catalog.js)."""
    txt = (ROOT / 'js' / 'catalog.js').read_text('utf-8')
    return dict(re.findall(r'\["(GCG[0-9A-Z]*-[A-Z]*\d+)","([^"]+)"', txt))


def cards():
    n = names()
    out = []
    for cid in personnage.personnages():
        for g in '34':
            stem = f'{cid}({g})'
            if personnage.source(stem).exists():
                out.append({'id': stem, 'card': cid, 'g': g, 'name': n.get(cid, cid),
                            'edited': (MASQUES / f'{stem}.png').exists(), 'holo': bool(holo(stem))})
    return out


# Calques du holo « amazing », du dessous au dessus : nom du fichier, titre, couleur de repère
HOLO = [('gravure', 'Gravure du fond', '#5ec8ff'), ('silhouette', 'Personnage (zone du holo)', '#ffffff'),
        ('gravure-perso', 'Gravure du personnage', '#ff7ac8'), ('gravure-foil', 'Foil (niveau de chaque secteur)', '#c0c0c0'),
        ('traits', 'Traits du dessin', '#b06bff'), ('contour', 'Contour (trait imprimé)', '#ff5a5a'),
        ('cristaux', 'Cristaux (calque à part, sans gravure)', '#ffd93d'), ('aretes', 'Arêtes, orbes et éclats', '#6bff95'),
        ('dorure', 'Dorures (nom, PV, rareté)', '#ffa820')]


def holo(stem):
    """Les calques du holo gardés pour cette carte."""
    return [{'nom': n, 'titre': t, 'couleur': c} for n, t, c in HOLO if (MASQUES / f'{stem}.holo.{n}.png').exists()]


def holo_refaire(stem):
    """Relance le holo de la carte en tâche de fond (sa zone du personnage a changé) ; un seul calcul à la fois :
    demandé pendant un calcul, il sera refait à la fin."""
    gen = HOLO_GEN.get(stem)
    if not gen:
        return False
    with lock_holo:
        e = _holo.setdefault(stem, {})
        if e.get('etat') == 'en cours':
            e['encore'] = True
            return True
        e.update(etat='en cours', debut=time.time(), msg='', encore=False)
    threading.Thread(target=_holo_calcul, args=(stem, gen), daemon=True).start()
    return True


def _holo_calcul(stem, gen):
    env = {**os.environ, 'PYTHONIOENCODING': 'utf-8'}
    while True:
        try:
            r = subprocess.run([sys.executable, str(HERE / gen)], cwd=ROOT, capture_output=True, text=True,
                               encoding='utf-8', errors='replace', env=env)
            ok, msg = r.returncode == 0, (r.stderr or r.stdout or '')[-600:]
        except Exception as err:  # noqa: BLE001
            ok, msg = False, str(err)
        with lock_holo:
            e = _holo[stem]
            if e.get('encore'):
                e.update(encore=False, debut=time.time())
                continue
            e.update(etat='fait' if ok else 'erreur', fin=time.time(), msg='' if ok else msg)
        if ok:
            bump_img()
        return


def holo_etat(stem):
    with lock_holo:
        e = dict(_holo.get(stem, {}))
    if e.get('etat') == 'en cours':
        e['depuis'] = int(time.time() - e['debut'])
    return {'etat': e.get('etat', ''), 'depuis': e.get('depuis', 0), 'fin': e.get('fin', 0), 'msg': e.get('msg', ''),
            'recalcule': stem in HOLO_GEN}


def check(stem):
    if not STEM.match(stem) or not personnage.source(stem).exists():
        raise KeyError(stem)
    return stem


def base_jpeg(stem):
    """La carte (@2x, agrandie à la taille des masques) en JPEG, gardée en mémoire."""
    f = personnage.source(stem)
    key = (stem, f.stat().st_mtime)
    if key not in _jpeg:
        b = io.BytesIO()
        personnage.image(stem).save(b, 'JPEG', quality=92)
        _jpeg[key] = b.getvalue()
    return _jpeg[key]


def mask_png(stem, auto=False):
    edited = MASQUES / f'{stem}.png'
    f = edited if edited.exists() and not auto else MASQUES / f'{stem}.auto.png'
    if not f.exists():
        personnage.auto(stem)
    im = Image.open(f).convert('L')
    if im.size != personnage.SIZE:
        im = im.resize(personnage.SIZE, Image.BILINEAR)
    b = io.BytesIO()
    im.save(b, 'PNG')
    return b.getvalue()


def zones_png(stem, again=False, gros=False):
    """Les zones fines (ou grosses) de la carte (tools/zones.py), calculées si elles manquent ou si on les redemande."""
    f = zones.ZONES / f'{stem}{".gros" if gros else ""}.png'
    with lock_zones:
        if again or not f.exists():
            zones.segment(stem)
    return f.read_bytes()


def refine(stem, mode, data):
    """Le masque envoyé par l'outil (PNG en niveaux de gris), son bord collé au lineart ou lissé (tools/affiner.py)."""
    m = np.asarray(Image.open(io.BytesIO(data)).convert('L'), np.float32) / 255
    if mode == 'coller':
        img = np.asarray(personnage.image(stem))
        out = affiner.coller(m, img)
    else:
        out = affiner.lisser(m)
    b = io.BytesIO()
    Image.fromarray((np.clip(out, 0, 1) * 255 + .5).astype(np.uint8)).save(b, 'PNG')
    return b.getvalue()


def bump_img():
    """Change le nom du cache des masques dans sw.js, une fois tant que sw.js n'est pas commité."""
    sw = ROOT / 'sw.js'
    if subprocess.run(['git', 'diff', '--quiet', '--', 'sw.js'], cwd=ROOT).returncode:
        return
    s = sw.read_text('utf-8')
    s = re.sub(r"(const MASQUES = 'classeur-tcg-masques-v)(\d+)'", lambda m: f"{m[1]}{int(m[2]) + 1}'", s, count=1)
    sw.write_text(s, 'utf-8')


def refresh(stem):
    """Refait les masques de la carte (toutes ses raretés) puis ceux de la page."""
    cid = stem.split('(')[0]
    personnage.derive(cid)
    import os
    env = {**os.environ, 'PYTHONIOENCODING': 'utf-8'}
    run = lambda *a: subprocess.run([sys.executable, *map(str, a)], cwd=ROOT, capture_output=True, text=True,
                                    encoding='utf-8', errors='replace', env=env)
    r3 = stem.endswith('(3)')  # la R1 et la R2 suivent la R3
    steps = ([HERE / 'calques_r1.py', cid] if r3 else []), ([HERE / 'calques_r2.py', cid] if r3 else []), [HERE / 'masques.py']
    for a in steps:
        if a and (r := run(*a)).returncode:
            raise RuntimeError(r.stderr[-800:])
    bump_img()
    return r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ''


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **k):
        super().__init__(*a, directory=str(ROOT), **k)

    def log_message(self, fmt, *args):
        pass

    def send_bytes(self, b, ctype, code=200):
        self.send_response(code)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(b)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(b)

    def send_json(self, obj, code=200):
        import json
        self.send_bytes(json.dumps(obj, ensure_ascii=False).encode(), 'application/json; charset=utf-8', code)

    def end_headers(self):
        if self.path.startswith('/img/') or self.path.endswith(('.js', '.css', '.html')):
            self.send_header('Cache-Control', 'no-cache')
        super().end_headers()

    def do_GET(self):
        path = unquote(urlparse(self.path).path)
        try:
            if path in ('/', '/outil'):
                return self.send_bytes((HERE / 'detourage.html').read_bytes(), 'text/html; charset=utf-8')
            if path == '/api/cartes':
                return self.send_json(cards())
            if path.startswith('/api/base/'):
                return self.send_bytes(base_jpeg(check(path[10:])), 'image/jpeg')
            if path.startswith('/api/masque/'):
                return self.send_bytes(mask_png(check(path[12:])), 'image/png')
            if path.startswith('/api/auto/'):
                return self.send_bytes(mask_png(check(path[10:]), auto=True), 'image/png')
            if path.startswith('/api/zones/'):
                gros = 'gros=1' in urlparse(self.path).query
                return self.send_bytes(zones_png(check(path[11:]), gros=gros), 'image/png')
            if path.startswith('/api/holo-etat/'):
                return self.send_json(holo_etat(check(path[15:])))
            if path.startswith('/api/holo/'):
                stem, _, nom = path[10:].partition('/')
                if not nom:
                    return self.send_json(holo(check(stem)))
                if nom not in [h[0] for h in HOLO] or not (f := MASQUES / f'{check(stem)}.holo.{nom}.png').exists():
                    raise KeyError(nom)
                return self.send_bytes(f.read_bytes(), 'image/png')
        except KeyError:
            return self.send_json({'erreur': 'carte inconnue'}, 404)
        return super().do_GET()

    def do_POST(self):
        path = unquote(urlparse(self.path).path)
        if path.startswith('/api/zones/'):
            try:
                return self.send_bytes(zones_png(check(path[11:]), again=True), 'image/png')
            except KeyError:
                return self.send_json({'erreur': 'carte inconnue'}, 404)
        if path.startswith('/api/affiner/'):
            try:
                stem = check(path[13:])
                mode = 'coller' if 'mode=coller' in urlparse(self.path).query else 'lisser'
                data = self.rfile.read(int(self.headers.get('Content-Length', 0)))
                return self.send_bytes(refine(stem, mode, data), 'image/png')
            except KeyError:
                return self.send_json({'erreur': 'carte inconnue'}, 404)
            except Exception as e:  # noqa: BLE001
                return self.send_json({'erreur': str(e)}, 500)
        if not path.startswith('/api/masque/'):
            return self.send_json({'erreur': 'inconnu'}, 404)
        try:
            stem = check(path[12:])
            data = self.rfile.read(int(self.headers.get('Content-Length', 0)))
            im = Image.open(io.BytesIO(data)).convert('L')
            if im.size != personnage.SIZE:
                return self.send_json({'erreur': f'taille {im.size}'}, 400)
            with lock:
                tmp = MASQUES / f'{stem}.png.tmp'
                im.save(tmp, 'PNG')
                tmp.replace(MASQUES / f'{stem}.png')
                msg = refresh(stem)
            return self.send_json({'ok': True, 'masques': msg, 'holo': holo_refaire(stem)})
        except KeyError:
            return self.send_json({'erreur': 'carte inconnue'}, 404)
        except Exception as e:  # noqa: BLE001
            return self.send_json({'erreur': str(e)}, 500)

    def do_DELETE(self):
        path = unquote(urlparse(self.path).path)
        try:
            stem = check(path[12:]) if path.startswith('/api/masque/') else None
            if not stem:
                return self.send_json({'erreur': 'inconnu'}, 404)
            with lock:
                (MASQUES / f'{stem}.png').unlink(missing_ok=True)
                msg = refresh(stem)
            return self.send_json({'ok': True, 'masques': msg, 'holo': holo_refaire(stem)})
        except KeyError:
            return self.send_json({'erreur': 'carte inconnue'}, 404)
        except Exception as e:  # noqa: BLE001
            return self.send_json({'erreur': str(e)}, 500)


def main():
    srv = ThreadingHTTPServer(('127.0.0.1', PORT), Handler)
    print(f'Outil des masques : http://127.0.0.1:{PORT}/  (site : http://127.0.0.1:{PORT}/index.html)')
    srv.serve_forever()


if __name__ == '__main__':
    main()
