"""Outil d'édition des masques du personnage : python tools/detourage.py, puis http://127.0.0.1:8766/ (page :
tools/detourage.html).

Les R4 (demandé le 2026-12-08) : plus de masque (pixels), seulement des calques de tracés de plume (voir « Calques
dessinés »). La R4 est une autre image que les autres raretés : ce qu'on y enregistre ne touche qu'elle, et la R3 ne
touche pas à la R4 (refresh ne refait que la rareté enregistrée, plus la R1 et la R2 pour la R3). Les détections
automatiques y sont relevées d'office en tracés de plume, à corriger à la main : le personnage dans « Personnage »
(perso_auto), le décor que le holo détecte (cristaux, traits clairs) dans « Décor (par-dessus) » (decor_auto).
Les R3 : le masque du personnage (et de ce qui est au premier plan),
sur la carte d'origine agrandie (@2x, affichée en 1376 × 1920). Au départ, le détourage automatique (tools/personnage.py, <carte>.auto.png) ; au pinceau, au lasso ou par zones (tools/zones.py :
un clic ajoute ou retire un morceau entier, un flocon, un éclat de glace ; Maj : les grosses zones), on ajoute ou on
retire. Les zones sont calculées à la demande si elles manquent (~40 s à 1,5 min) ; « Recalculer les zones » les
recoupe sur le masque enregistré. Bord (tools/affiner.py) : « Coller au lineart », « Lisser ».
Plume (demandé le 2026-12-08) : des points posés un à un, reliés par des droites ; un tracé fermé s'ajoute au masque
ou s'en retire. « Modifier le contour » relève le contour du masque en points (/api/contour : contour) à glisser,
ajouter, retirer, ou à retracer en partie ; seul ce qui a bougé change dans le masque.
Calques dessinés (demandé le 2026-12-08) : au-dessus du masque (pixels), des calques de tracés gardés un à un (tracés
de plume, droits ou à poignées de courbe ; coups de pinceau ; formes du lasso), qu'on choisit avec l'outil Sélection,
qu'on déplace, et qu'on range d'un calque à l'autre. Au départ deux calques : « Personnage », dont le contour est
relevé en tracés de plume (courbes : le personnage tel que le holo le voit s'il y en a un, sinon le masque), et
« Décor (par-dessus) », vide. Ils sont enregistrés à part, dans tools/.cache/masques/dessin/ (<carte>.json : les
tracés ; <carte>.<calque>.png : chaque calque en niveaux de gris), sans toucher au masque ni au holo : ils serviront
ensuite à régler les effets. Depuis le 2026-12-08, le holo « amazing » part d'eux (tools/amazing.py :
calques_dessines ; « Personnage » : la zone du personnage ; « Décor (par-dessus) » : cristaux et orbes) : les
enregistrer relance son calcul, comme pour le masque. Outils : Zones (sur un calque dessiné, la zone cliquée devient un
tracé de plume : /api/contour avec le coin du morceau), Plume, Cercle (un rond à 4 points arrondis), Sélection ; le
pinceau et le lasso ont été retirés (demandé le 2026-12-08).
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
import base64
import io
import json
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
DESSIN = MASQUES / 'dessin'  # les calques dessinés à la main dans l'outil
CALQUE = re.compile(r'^[a-z0-9]{1,12}$')
PORT = 8766
STEM = re.compile(r'^GCG[0-9A-Z]*-[A-Z]*\d+\([34]\)$')
lock = threading.Lock()
lock_zones = threading.Lock()
lock_holo = threading.Lock()
# cartes dont le holo se recalcule quand la zone du personnage change : le script qui le fait
HOLO_GEN = {'GCG01B-C014(4)': 'amazing.py', 'GCG01B-C014(3)': 'amazing_r3.py'}
_holo = {}


def holo_gen(stem):
    """Le script (et ses arguments) qui refait le holo de la carte, ou None. Hors de Noëlle (HOLO_GEN), toute carte dont
    tools/amazing_faces.py fait le holo (son masque « gravure » est publié) : il est refait pour elle seule, d'après ses
    calques dessinés (demandé le 2026-12-09 sur Xingqiu R3 : enregistrer ses calques refait son holo)."""
    if stem in HOLO_GEN:
        return [HOLO_GEN[stem]]
    if (ROOT / 'img' / stem.split('-')[0] / 'holo' / f'{stem}.gravure.webp').exists():
        return ['amazing_faces.py', stem]
    return None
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
                            'edited': (MASQUES / f'{stem}.png').exists(), 'holo': bool(holo(stem)),
                            'dessin': (DESSIN / f'{stem}.json').exists()})
    return out


# Calques du holo « amazing », du dessous au dessus : nom du fichier, titre, couleur de repère
HOLO = [('gravure', 'Gravure du fond', '#5ec8ff'), ('silhouette', 'Personnage (zone du holo)', '#ffffff'),
        ('gravure-perso', 'Gravure du personnage', '#ff7ac8'), ('gravure-maille', 'Grille de la robe rouge', '#ff4060'), ('gravure-foil', 'Foil (niveau de chaque secteur)', '#c0c0c0'),
        ('traits', 'Traits du dessin', '#b06bff'), ('contour', 'Contour (trait imprimé)', '#ff5a5a'),
        ('cristaux', 'Cristaux (calque à part, sans gravure)', '#ffd93d'), ('aretes', 'Arêtes, orbes et éclats', '#6bff95'),
        ('dorure', 'Dorures (nom, PV, rareté)', '#ffa820')]


def holo(stem):
    """Les calques du holo gardés pour cette carte ; avec des calques dessinés à la main, sans la zone du personnage,
    les cristaux ni « arêtes, orbes et éclats » : ce sont ces calques mêmes (« Personnage », « Décor »), le holo ne
    les détecte plus, pas la peine de les montrer deux fois (demandé le 2026-12-08)."""
    double = ('silhouette', 'cristaux', 'aretes') if (DESSIN / f'{stem}.json').exists() else ()
    return [{'nom': n, 'titre': t, 'couleur': c} for n, t, c in HOLO
            if n not in double and (MASQUES / f'{stem}.holo.{n}.png').exists()]


def holo_refaire(stem):
    """Relance le holo de la carte en tâche de fond (sa zone du personnage a changé) ; un seul calcul à la fois :
    demandé pendant un calcul, il sera refait à la fin."""
    gen = holo_gen(stem)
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
            r = subprocess.run([sys.executable, str(HERE / gen[0]), *gen[1:]], cwd=ROOT, capture_output=True, text=True,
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
            'recalcule': holo_gen(stem) is not None}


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


def contour(data, eps):
    """Le contour du masque envoyé par l'outil (PNG en niveaux de gris), en polygones pour la plume (demandé le
    2026-12-08 : modifier le contour existant, point par point) : chaque forme pleine et chaque trou (au-dessus de
    la moitié), ramenés à leurs sommets (Douglas-Peucker, eps px), au centre des pixels. Les miettes de moins de
    8 px de tour ne sont pas relevées : elles restent telles quelles dans le masque."""
    import cv2
    m = (np.asarray(Image.open(io.BytesIO(data)).convert('L')) > 127).astype(np.uint8)
    polys = []
    for c in cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)[0]:
        if len(c) < 8:
            continue
        a = cv2.approxPolyDP(c, eps, True)[:, 0, :]
        if len(a) >= 3:
            polys.append([[float(x) + .5, float(y) + .5] for x, y in a])
    return polys


def _unite(v):
    n = float(np.hypot(v[0], v[1]))
    return v / n if n > 1e-9 else np.array([1., 0.])


def _bezier(b, u):
    u = u[:, None]
    return (1 - u) ** 3 * b[0] + 3 * (1 - u) ** 2 * u * b[1] + 3 * (1 - u) * u ** 2 * b[2] + u ** 3 * b[3]


def _genere(p, u, t1, t2):
    """La courbe de Bézier qui part de p[0] dans la direction t1, arrive en p[-1] par t2, et passe au plus près des
    points (moindres carrés sur la longueur des deux poignées)."""
    a1 = t1 * (3 * u * (1 - u) ** 2)[:, None]
    a2 = t2 * (3 * u ** 2 * (1 - u))[:, None]
    c00, c01, c11 = (a1 * a1).sum(), (a1 * a2).sum(), (a2 * a2).sum()
    reste = p - (p[0] * ((1 - u) ** 3 + 3 * u * (1 - u) ** 2)[:, None] + p[-1] * (3 * u ** 2 * (1 - u) + u ** 3)[:, None])
    x0, x1 = (a1 * reste).sum(), (a2 * reste).sum()
    det = c00 * c11 - c01 * c01
    l1, l2 = ((x0 * c11 - x1 * c01) / det, (c00 * x1 - c01 * x0) / det) if abs(det) > 1e-12 else (0, 0)
    corde = float(np.hypot(*(p[-1] - p[0])))
    if l1 < 1e-6 * corde or l2 < 1e-6 * corde:
        l1 = l2 = corde / 3
    return np.array([p[0], p[0] + t1 * l1, p[-1] + t2 * l2, p[-1]])


def _ajuste(p, t1, t2, err, out):
    """Des points (N × 2) en courbes de Bézier à moins de err px (Schneider, Graphics Gems) : une courbe si elle
    suffit, sinon coupée là où elle s'écarte le plus."""
    n = len(p)
    if n <= 2:
        d = float(np.hypot(*(p[-1] - p[0]))) / 3
        out.append(np.array([p[0], p[0] + t1 * d, p[-1] + t2 * d, p[-1]]))
        return
    pas = np.hypot(*np.diff(p, axis=0).T)
    u = np.concatenate([[0], np.cumsum(pas)])
    u = u / u[-1] if u[-1] > 0 else np.linspace(0, 1, n)
    k = n // 2
    for essai in range(5):
        b = _genere(p, u, t1, t2)
        e = ((_bezier(b, u) - p) ** 2).sum(1)
        k = int(e.argmax())
        if e[k] < err * err:
            out.append(b)
            return
        if e[k] > (4 * err) ** 2:
            break
        # chaque point rapproché de son point de la courbe (Newton)
        d = _bezier(b, u) - p
        b1 = 3 * (b[1:] - b[:-1])
        b2 = 2 * (b1[1:] - b1[:-1])
        v = u[:, None]
        q1 = (1 - v) ** 2 * b1[0] + 2 * (1 - v) * v * b1[1] + v ** 2 * b1[2]
        q2 = (1 - v) * b2[0] + v * b2[1]
        den = (q1 * q1).sum(1) + (d * q2).sum(1)
        u = np.clip(u - np.where(np.abs(den) > 1e-12, (d * q1).sum(1) / np.where(den == 0, 1, den), 0), 0, 1)
    k = min(max(k, 1), n - 2)
    tc = _unite(p[k - 1] - p[k + 1])
    _ajuste(p[:k + 1], t1, tc, err, out)
    _ajuste(p[k:], -tc, t2, err, out)


def _trace(c, err):
    """Un contour fermé (N × 2, pixel à pixel) en tracé de plume : des points d'ancrage et leurs poignées
    [x, y, avant x, avant y, après x, après y] (poignées en écart au point ; 0 : angle vif ou droite). Le contour est
    d'abord adouci le long de son tour (l'escalier des pixels) et posé au bord des pixels (DEMI) ; ses angles (plus de ~45° en 5 px) restent des angles, entre eux des courbes à moins de err px."""
    n = len(c)
    r = 4
    if n > 4 * r:
        g = np.exp(-np.arange(-r, r + 1) ** 2 / (2 * 1.2 ** 2))
        g /= g.sum()
        e = np.concatenate([c[-r:], c, c[:r]])
        c = np.stack([np.convolve(e[:, 0], g, 'valid'), np.convolve(e[:, 1], g, 'valid')], 1)
    t = np.roll(c, -2, 0) - np.roll(c, 2, 0)
    t /= np.maximum(np.hypot(t[:, 0], t[:, 1]), 1e-9)[:, None]
    c = c + DEMI * np.stack([t[:, 1], -t[:, 0]], 1)
    coins, k = [], 5
    if n >= 6 * k:
        v1, v2 = c - np.roll(c, k, 0), np.roll(c, -k, 0) - c
        a = np.abs(np.arctan2(v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0], (v1 * v2).sum(1)))
        for i in np.argsort(-a):
            if a[i] < .75:
                break
            if all(min(abs(i - j), n - abs(i - j)) > 2 * k for j in coins):
                coins.append(int(i))
        coins.sort()
    bz = []
    if not coins:
        p = np.concatenate([c, c[:1]])
        t1 = _unite(c[2 % n] - c[-2 % n])
        _ajuste(p, t1, -t1, err, bz)
    else:
        for a, b in zip(coins, coins[1:] + [coins[0] + n]):
            p = c[np.arange(a, b + 1) % n]
            m = min(3, len(p) - 1)
            _ajuste(p, _unite(p[m] - p[0]), _unite(p[-1 - m] - p[-1]), err, bz)
    pts = [[float(b[0][0]), float(b[0][1]), 0., 0., 0., 0.] for b in bz]
    for i, b in enumerate(bz):
        corde = b[3] - b[0]
        l = float(np.hypot(*corde))
        ecart = max(abs(float(corde[0] * (q[1] - b[0][1]) - corde[1] * (q[0] - b[0][0]))) / l for q in (b[1], b[2])) if l > 1e-6 else 1
        if ecart < .2:  # une droite : pas de poignées
            continue
        j = (i + 1) % len(bz)
        pts[i][4], pts[i][5] = (float(v) for v in b[1] - b[0])
        pts[j][2], pts[j][3] = (float(v) for v in b[2] - b[3])
    return [[round(v, 2) for v in q] for q in pts]


# Le contour relevé passe par le centre des pixels du bord, et l'adoucir le rentre un peu : décalé vers le fond (à
# droite du sens de parcours d'OpenCV), il retombe sur le bord du masque (mesuré : autant de pixels en plus qu'en moins).
DEMI = -.3


def courbes(data, err, coin=None):
    """Le contour d'un masque (PNG en niveaux de gris) en tracés de plume à courbes, pour les calques dessinés
    (demandé le 2026-12-08 : le contour du personnage devient un tracé de plume à ajuster) : chaque forme pleine
    ajoute, chaque trou retire, une île dans un trou ajoute de nouveau ; rangés du dehors vers le dedans, l'ordre où
    ils s'appliquent. Les miettes de moins de 12 px de tour ne sont pas relevées.
    coin : (x0, y0), le coin sur la carte d'un morceau d'image envoyé seul (une zone cliquée dans l'outil : elle
    devient un tracé de plume) ; sans lui, l'image est la carte entière."""
    import cv2
    im = Image.open(io.BytesIO(data)).convert('L')
    if coin is None and im.size != personnage.SIZE:
        im = im.resize(personnage.SIZE, Image.BILINEAR)
    cs, hier = cv2.findContours((np.asarray(im) > 127).astype(np.uint8), cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    out = []
    for i, c in enumerate(cs):
        if len(c) < 12:
            continue
        prof, j = 0, hier[0][i][3]
        while j >= 0:
            prof, j = prof + 1, hier[0][j][3]
        pts = _trace(c[:, 0, :].astype(np.float64) + .5 + (coin or (0, 0)), err)
        if len(pts) >= 2:
            out.append((prof, {'t': 'path', 'pts': pts, 'closed': True, 'add': prof % 2 == 0}))
    out.sort(key=lambda k: k[0])
    return [k[1] for k in out]


def perso_auto(stem):
    """Le personnage détecté d'office, en PNG : celui du holo s'il y en a un ; pour une R4, celui que la page et le
    holo utilisent (<carte>(4).perso.png) ; sinon le masque de l'outil (édité, ou le détourage automatique)."""
    for f in (MASQUES / f'{stem}.holo.silhouette.png', *([MASQUES / f'{stem}.perso.png'] if stem.endswith('(4)') else [])):
        if f.exists():
            return f.read_bytes()
    return mask_png(stem)


def decor_auto(stem):
    """Le décor détecté d'office pour le holo de la carte, en PNG, s'il y en a un : ses cristaux (Noëlle), sinon ses
    traits clairs imprimés (éclairs, arêtes des cubes, méduses… : le calque « aretes » de tools/amazing_faces.py)."""
    f = MASQUES / f'{stem}.holo.cristaux.png'
    if f.exists():
        return f.read_bytes()
    f = ROOT / 'img' / stem.split('-')[0] / 'holo' / f'{stem}.aretes.webp'
    if not f.exists():
        return None
    b = io.BytesIO()
    Image.open(f).convert('RGBA').getchannel('A').save(b, 'PNG')
    return b.getvalue()


def dessin(stem):
    """Les calques dessinés de la carte, du dessous au dessus. Sans rien d'enregistré, les détections automatiques
    relevées en tracés de plume, à corriger à la main (demandé le 2026-12-08 : plus de tracé automatique à part, il
    devient des tracés de plume, dans le calque du personnage ou dans celui du décor) : « Personnage », le contour du
    personnage détecté (perso_auto), et « Décor (par-dessus) », le décor que le holo détecte (decor_auto ; vide sans
    holo)."""
    f = DESSIN / f'{stem}.json'
    if f.exists():
        return {**json.loads(f.read_text('utf-8')), 'neuf': False}
    d = decor_auto(stem)
    return {'neuf': True, 'calques': [
        {'id': 'perso', 'nom': 'Personnage', 'couleur': '#4fd8ff', 'vu': True, 'objs': courbes(perso_auto(stem), 1.2)},
        {'id': 'decor', 'nom': 'Décor (par-dessus)', 'couleur': '#ffb03a', 'vu': True, 'objs': courbes(d, .7) if d else []}]}


def dessin_ecrire(stem, obj):
    """Enregistre les calques dessinés : leurs tracés (<carte>.json) et l'image de chacun (<carte>.<calque>.png,
    en niveaux de gris, rendue par l'outil) ; les images des calques supprimés sont retirées."""
    DESSIN.mkdir(exist_ok=True)
    calques, garde = [], set()
    for k in obj['calques']:
        cid = str(k['id'])
        if not CALQUE.match(cid) or cid in garde:
            raise ValueError(f'calque {cid}')
        im = Image.open(io.BytesIO(base64.b64decode(obj['images'][cid].split(',', 1)[1]))).convert('L')
        if im.size != personnage.SIZE:
            raise ValueError(f'taille {im.size}')
        im.save(DESSIN / f'{stem}.{cid}.png', 'PNG')
        garde.add(cid)
        calques.append({'id': cid, 'nom': str(k.get('nom', cid))[:40], 'couleur': str(k.get('couleur', '#4fd8ff'))[:7],
                        'vu': bool(k.get('vu', True)), 'objs': list(k.get('objs', []))})
    for f in DESSIN.iterdir():
        if f.name.startswith(f'{stem}.') and f.suffix == '.png' and f.name[len(stem) + 1:-4] not in garde:
            f.unlink()
    tmp = DESSIN / f'{stem}.json.tmp'
    tmp.write_text(json.dumps({'calques': calques}, ensure_ascii=False, separators=(',', ':')), 'utf-8')
    tmp.replace(DESSIN / f'{stem}.json')
    return len(calques)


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
    """Refait les masques de la carte puis ceux de la page : ceux de sa rareté seulement, plus la R1 et la R2 quand
    c'est la R3 (elles partagent son personnage). La R4 est une autre image : son masque ne touche qu'elle, et celui
    de la R3 ne la touche pas (demandé le 2026-12-08)."""
    cid = stem.split('(')[0]
    personnage.derive(cid, stem[-2])
    import os
    env = {**os.environ, 'PYTHONIOENCODING': 'utf-8'}
    run = lambda *a: subprocess.run([sys.executable, *map(str, a)], cwd=ROOT, capture_output=True, text=True,
                                    encoding='utf-8', errors='replace', env=env)
    r3 = stem.endswith('(3)')  # la R1 et la R2 suivent la R3
    # (calques_r3 ensuite : derive vient de retirer <carte>(3).perso.png s'il n'y a pas de masque en pixels, c'est aussi
    # le calque perso de la R3, refait d'après le personnage commun)
    steps = ([HERE / 'calques_r1.py', cid] if r3 else []), ([HERE / 'calques_r2.py', cid] if r3 else []),         ([HERE / 'calques_r3.py', cid] if r3 else []), [HERE / 'masques.py']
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
            if path.startswith('/api/calques/'):
                return self.send_json(dessin(check(path[13:])))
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
        if path == '/api/contour':
            try:
                q = urlparse(self.path).query
                eps = min(max(float(re.search(r'eps=([\d.]+)', q).group(1)), .2), 12)
                data = self.rfile.read(int(self.headers.get('Content-Length', 0)))
                if 'courbes=1' in q:
                    coin = re.search(r'x0=(-?\d+)&y0=(-?\d+)', q)
                    return self.send_json({'traces': courbes(data, eps, coin and (int(coin[1]), int(coin[2])))})
                return self.send_json({'polys': contour(data, eps)})
            except Exception as e:  # noqa: BLE001
                return self.send_json({'erreur': str(e)}, 500)
        if path.startswith('/api/calques/'):
            try:
                stem = check(path[13:])
                obj = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))).decode('utf-8'))
                with lock:
                    n = dessin_ecrire(stem, obj)
                    # R3 : son calque « Personnage » est aussi le personnage des R1 et R2 (calques_r1.dessine_r3,
                    # recalé sur leurs cartes ; demandé le 2026-12-09) : leurs masques sont refaits
                    msg = refresh(stem) if stem.endswith('(3)') else ''
                # le holo de la carte part de ces calques (tools/amazing.py : calques_dessines) : il est refait
                return self.send_json({'ok': True, 'calques': n, 'masques': msg, 'holo': holo_refaire(stem)})
            except KeyError:
                return self.send_json({'erreur': 'carte inconnue'}, 404)
            except Exception as e:  # noqa: BLE001
                return self.send_json({'erreur': str(e)}, 500)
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
