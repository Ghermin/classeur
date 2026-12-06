"""Dos des cartes des personnages : la carte sans aucun texte (étape 1 du nouveau process R3 / R4 : son image de base,
tools/base.py, ou à défaut la carte sans texte de tools/sans_texte.py),
la R3 pour les R1 à R3, la R4 pour la R4 (le dos d'une vraie R4 montre son illustration sans texte). Pas d'effet ni de
calque sur le dos. Les autres cartes (actions, personnages sans dos à eux) : le dos commun img/dos-commun.webp, fait
à partir du scan d'une vraie carte (1200 dpi), redressé une fois pour toutes dans tools/.cache/dos/dos-scan.png :

    python tools/dos.py --scan "<scan.png>" x0 y0 x1 y1   (la zone autour de la carte dans le scan, avec de la marge)

    python tools/dos.py

Écrit img/<série>/<numéro>(3).dos.webp et (4).dos.webp (688 × 960, montrés seulement dans la vue en grand) et la
liste js/dos.js, pour chaque R3 / R4 de personnage dont l'image sans texte est dans tools/.cache/etapes/1-sans-texte/.
Demande Pillow.

En pause depuis le 2026-12-06 (PAR_CARTE = False) : toutes les cartes ont le dos commun ; js/dos.js est écrit vide et
les dos par carte ne sont plus publiés.
"""
import json
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / 'tools' / '.cache' / 'etapes' / '1-sans-texte'
BASE = ROOT / 'tools' / '.cache' / 'base'
SIZE = (688, 960)
PAR_CARTE = False  # dos propre à chaque personnage : en pause, dos commun partout


SCAN = ROOT / 'tools' / '.cache' / 'dos' / 'dos-scan.png'  # le dos commun d'une vraie carte, redressé (voir from_scan)


def from_scan(scan, box):
    """Découpe une carte dans un scan (fond blanc) : box = (x0, y0, x1, y1), la zone autour de la carte, avec de la
    marge. La carte est trouvée (tout ce qui n'est pas le blanc du fond), redressée et mise aux proportions des cartes,
    à 3 × la taille montrée (2064 × 2880), dans SCAN ; rognée de l'ombre de son bord ; ses coins
    arrondis sont redessinés, de la couleur de son bord."""
    import cv2
    import numpy as np
    Image.MAX_IMAGE_PIXELS = None
    a = np.asarray(Image.open(scan).crop(box).convert('RGB'))
    m = ((255 - a.astype(np.int16)).max(2) > 45).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    m = (lab == 1 + np.argmax(st[1:, 4])).astype(np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    (cx, cy), (w, h), ang = cv2.minAreaRect(max(cs, key=cv2.contourArea))
    if w > h:
        w, h, ang = h, w, ang - 90
    w, h = w - 90, h - 90  # 45 px de scan rognés tout autour : l'ombre du bord de la carte dans le scan
    W, H = SIZE[0] * 3, SIZE[1] * 3
    M = cv2.getRotationMatrix2D((cx, cy), ang, 1)
    M[:, 2] += (W / 2 - cx, H / 2 - cy)
    S = np.array([[W / w, 0, W / 2 * (1 - W / w)], [0, H / h, H / 2 * (1 - H / h)], [0, 0, 1]])
    M = (S @ np.vstack([M, [0, 0, 1]]))[:2]
    out = cv2.warpAffine(a, M, (W, H), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
    r = round(W * .045)  # coins arrondis redessinés, de la couleur du bord (la vue les arrondit aussi)
    inside = np.zeros((H, W), np.uint8)
    cv2.rectangle(inside, (r, 0), (W - 1 - r, H - 1), 1, -1)
    cv2.rectangle(inside, (0, r), (W - 1, H - 1 - r), 1, -1)
    for x, y in ((r, r), (W - 1 - r, r), (r, H - 1 - r), (W - 1 - r, H - 1 - r)):
        cv2.circle(inside, (x, y), r, 1, -1, cv2.LINE_AA)
    border = np.median(out[H // 2 - 200:H // 2 + 200, 30:60].reshape(-1, 3), 0)
    out[inside == 0] = border
    SCAN.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(out).save(SCAN, optimize=True)


def generic():
    """Le dos commun img/dos-commun.webp (688 × 960), depuis SCAN."""
    Image.open(SCAN).convert('RGB').resize(SIZE, Image.LANCZOS).save(ROOT / 'img' / 'dos-commun.webp', 'WEBP', quality=88, method=6)


def main():
    keys, outs, version = [], [], 0
    for p in sorted(SRC.glob('*-C*(*).png')) if PAR_CARTE else []:
        stem = p.stem  # numéro(rareté)
        if stem[-2] not in '34':
            continue
        if (BASE / f'{stem}.png').exists():  # l'image de base de l'étape 1 (tools/base.py), si elle est faite
            p = BASE / f'{stem}.png'
        version = max(version, int(p.stat().st_mtime))
        out =ROOT / 'img' / stem.split('-')[0] / f'{stem}.dos.webp'
        if not out.exists() or out.stat().st_mtime < p.stat().st_mtime:
            im = Image.open(p).convert('RGB')
            if im.size != SIZE:
                im = im.resize(SIZE, Image.LANCZOS)
            im.save(out, 'WEBP', quality=84, method=6)
        keys.append(f'{stem[:-3]}#{stem[-2]}')
        outs.append(out)
    (ROOT / 'js' / 'dos.js').write_text(
        "// Généré par tools/dos.py : les dos des personnages (clé « numéro#rareté », 3 : dos des R1 à R3, 4 : de la R4),\n"
        "// images img/<série>/<numéro>(<rareté>).dos.webp.\n"
        "'use strict';\n\n"
        f"const DOS = new Set({json.dumps(keys)});\n"
        "// Change quand les dos changent : leur adresse aussi, pour que le cache des images ne garde pas les anciens.\n"
        f"const DOS_V = '{version:x}';\n", encoding='utf-8')
    if SCAN.exists():
        generic()
    print(f'{len(keys)} dos, {sum(o.stat().st_size for o in outs) / 1e6:.1f} Mo ; dos commun : img/dos-commun.webp')


if __name__ == '__main__':
    import sys
    if sys.argv[1:2] == ['--scan']:  # python tools/dos.py --scan <scan.png> x0 y0 x1 y1
        from_scan(sys.argv[2], tuple(int(v) for v in sys.argv[3:7]))
    main()
