"""Le masque du personnage (et de ce qui est au premier plan) des cartes de personnage, pour l'outil d'édition des
masques (tools/detourage.py).

    python tools/personnage.py [<numéro>…]          # refait les masques des cartes dont un masque a été édité
    python tools/personnage.py --auto <numéro>…     # refait aussi leur détourage automatique

Il travaille sur la carte d'origine agrandie (img/<série>/<carte>(<rareté>)@2x.webp), ramenée à 1376 × 1920 :
1. Détourage automatique d'une R3 ou d'une R4 : celui de la page (tools/masques.py, seg_34 : sur la carte aux textes
   bouchés, union de deux modèles de segmentation, chacun sur l'image et son miroir, isnetis (anime-seg) et BiRefNet,
   qui prend mieux le premier plan : eau, livre, arc, lanterne) : tools/.cache/masques/<carte>.auto.png. C'est le
   point de départ de l'outil.
2. Le masque édité dans l'outil : <carte>.png. Seul un masque édité est publié : sans lui, tools/masques.py garde le
   détourage automatique de la carte (tools/.cache/personnages/textes-bouches/), comme toutes les R3 / R4.
3. Masques des R3 / R4, à la taille des @2x (688 × 960), <carte>.perso.png, lus par tools/masques.py. La R1 et la R2
   prennent celui de la R3, recalé, dans leurs calques (tools/calques_r1.py, tools/calques_r2.py : calque perso).
(Avant le 2026-12-07, il travaillait sur des images sans texte, générées par IA : abandonnées, trop retouchées.)
Puis lancer tools/calques_r1.py <numéro>, tools/calques_r2.py <numéro> et tools/masques.py, ce que tools/detourage.py
fait lui-même.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / 'tools' / '.cache'
MASQUES = CACHE / 'masques'
IMG = ROOT / 'img'
MODELS = CACHE / 'modele'
SIZE = (1376, 1920)  # masques de l'outil d'édition (la carte @2x agrandie ×2)
CARD = (688, 960)    # les @2x des R1 / R2, et les masques publiés

_isn = _bir = None
THREADS = None  # fils de calcul des modèles (None : tous les cœurs ; tools/masques.py en donne moins à chacun de ses processus)


def _sessions():
    global _isn, _bir
    if _isn is None:
        import os
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = THREADS or os.cpu_count() or 4
        _isn = ort.InferenceSession(str(MODELS / 'isnetis.onnx'), so, providers=['CPUExecutionProvider'])
        _bir = ort.InferenceSession(str(MODELS / 'BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx'), so,
                                    providers=['CPUExecutionProvider'])
    return _isn, _bir


def isnetis(im):
    isn, _ = _sessions()
    s = 1024
    w0, h0 = im.size
    k = s / max(w0, h0)  # le grand côté à 1024 (portrait ou paysage : quelques cartes promo), le reste en noir
    w, h = round(w0 * k), round(h0 * k)
    pw, ph = (s - w) // 2, (s - h) // 2
    x = np.zeros((s, s, 3), np.float32)
    x[ph:ph + h, pw:pw + w] = np.asarray(im.resize((w, h), Image.BICUBIC), np.float32) / 255
    run = lambda a: isn.run(None, {'img': np.ascontiguousarray(a.transpose(2, 0, 1)[None])})[0][0, 0]
    m = (run(x) + run(x[:, ::-1])[:, ::-1]) / 2
    return cv2.resize(np.clip(m[ph:ph + h, pw:pw + w], 0, 1), (w0, h0), interpolation=cv2.INTER_CUBIC)


def birefnet(im):
    _, bir = _sessions()
    x = np.asarray(im.resize((1024, 1024), Image.BICUBIC), np.float32) / 255
    x = ((x - [.485, .456, .406]) / [.229, .224, .225]).astype(np.float32)
    run = lambda a: 1 / (1 + np.exp(-bir.run(None, {bir.get_inputs()[0].name: np.ascontiguousarray(a.transpose(2, 0, 1)[None])})[-1][0, 0]))
    m = (run(x) + run(x[:, ::-1])[:, ::-1]) / 2
    return cv2.resize(m, im.size, interpolation=cv2.INTER_CUBIC)


def save_l(m, f):
    """Écrit à côté puis met en place, avec quelques nouvelles tentatives : sous Windows, l'ouverture échoue parfois
    (Errno 22) quand plusieurs processus écrivent dans le dossier."""
    import os
    import time
    f = Path(f)
    tmp = f.with_name(f.stem + '.tmp.png')
    im = Image.fromarray((np.clip(m, 0, 1) * 255 + .5).astype(np.uint8))
    for essai in range(8):
        try:
            im.save(tmp)
            os.replace(tmp, f)
            return
        except OSError:
            if essai == 7:
                raise
            time.sleep(.5 * (essai + 1))


def load_l(f, size=None):
    im = Image.open(f).convert('L')
    if size and im.size != size:
        im = im.resize(size, Image.BILINEAR)
    return np.asarray(im, np.float32) / 255


def source(stem):
    """La carte d'origine agrandie (@2x) d'une R3 / R4, ex. GCG01B-C001(3)."""
    cid, g = stem[:-3], stem[-2]
    return card(cid, g)


def image(stem):
    """La carte, à la taille des masques de l'outil (1376 × 1920)."""
    return Image.open(source(stem)).convert('RGB').resize(SIZE, Image.LANCZOS)


def auto(stem, force=False):
    """Détourage automatique d'une R3 / R4 : celui de la page (tools/masques.py, seg_34), refait si besoin."""
    import masques
    out = MASQUES / f'{stem}.auto.png'
    src = source(stem)
    if not force and out.exists() and out.stat().st_mtime >= src.stat().st_mtime:
        return out
    page = masques.PERSONS_34 / f'{stem}.png'
    if force or not page.exists() or page.stat().st_mtime < src.stat().st_mtime:
        masques.seg_34(src, page)
    save_l(load_l(page, SIZE), out)
    return out


def mask(stem):
    """Le masque du personnage d'une R3 / R4 (1376 × 1920) : celui de l'outil d'édition, sinon l'automatique."""
    edited = MASQUES / f'{stem}.png'
    return load_l(edited if edited.exists() else MASQUES / f'{stem}.auto.png', SIZE)


def card(cid, g):
    return IMG / cid.split('-')[0] / f'{cid}({g})@2x.webp'


# ------------------------------------------------------------------ R1 / R2 : où la carte montre l'illustration

_sift = None


def homography(a, b, ma=None, mb=None):
    """D'une rareté à l'autre (souvent presque l'identité). ma, mb : où chercher les points (uint8, 0 / 255) ; pour
    recaler le personnage, le personnage seul : sinon les points du cadre, du bandeau et de la goutte, imprimés au
    même endroit sur toutes les raretés, l'emportent quand l'illustration est décalée (Ayaka : ~23 px entre R2 et R3)."""
    global _sift
    _sift = _sift or cv2.SIFT_create(3000)
    ka, da = _sift.detectAndCompute(cv2.cvtColor(a, cv2.COLOR_RGB2GRAY), ma)
    kb, db = _sift.detectAndCompute(cv2.cvtColor(b, cv2.COLOR_RGB2GRAY), mb)
    if da is None or db is None or len(ka) < 30 or len(kb) < 30:
        return np.eye(3)
    good = [m for m, n in cv2.BFMatcher().knnMatch(da, db, k=2) if m.distance < .7 * n.distance]
    if len(good) < 30:
        return np.eye(3)
    h, _ = cv2.findHomography(np.float32([ka[m.queryIdx].pt for m in good]), np.float32([kb[m.trainIdx].pt for m in good]), cv2.RANSAC, 2)
    return h if h is not None else np.eye(3)


def rgb(f):
    return np.asarray(Image.open(f).convert('RGB').resize(CARD, Image.BICUBIC))


def edited(stem):
    return (MASQUES / f'{stem}.png').exists()


def derive(cid, raretes='34'):
    """Les masques des R3 / R4 d'un personnage (<carte>.perso.png, 688 × 960) d'après ses masques édités ; sans masque
    édité, retirés (tools/masques.py reprend alors le détourage automatique). raretes : celles à refaire (l'outil
    d'édition ne refait que celle qu'il vient d'enregistrer : la R4 n'est pas la même image que les autres, son
    masque ne touche qu'elle, et la R3 ne touche pas à celui de la R4 ; demandé le 2026-12-08)."""
    for g in raretes:
        stem = f'{cid}({g})'
        if edited(stem):
            save_l(cv2.resize(mask(stem), CARD, interpolation=cv2.INTER_AREA), MASQUES / f'{stem}.perso.png')
        else:
            (MASQUES / f'{stem}.perso.png').unlink(missing_ok=True)


def personnages():
    """Les cartes de personnage qui ont une R3 ou une R4 agrandie."""
    return sorted({f.name.split('(')[0] for g in '34' for f in IMG.glob(f'*/*-C*({g})@2x.webp')})


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    force = '--auto' in sys.argv
    MASQUES.mkdir(parents=True, exist_ok=True)
    todo = args or sorted({f.name.split('(')[0] for f in MASQUES.glob('*-C*([34]).png')})
    for i, cid in enumerate(todo, 1):
        for g in '34':
            stem = f'{cid}({g})'
            if force and source(stem).exists():
                auto(stem, True)
        derive(cid)
        print(f'\r{cid} {i}/{len(todo)}', end='', flush=True)
    print()


if __name__ == '__main__':
    main()
