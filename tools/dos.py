"""Dos des cartes des personnages : la carte sans aucun texte (étape 1 du nouveau process R3 / R4, tools/sans_texte.py),
la R3 pour les R1 à R3, la R4 pour la R4 (le dos d'une vraie R4 montre son illustration sans texte). Pas d'effet ni de
calque sur le dos. Les autres cartes (actions, personnages sans dos à eux) : le dos commun img/dos.webp, fait à partir
du dos du jeu numérique (UI_Gcg_CardBack_01.png, 420 × 720, dans tools/.cache/dos/) : plus étroit que les cartes, il
est élargi seulement dans ses parties unies (entre le cadre et le cercle, et au milieu des bords du haut et du bas) :
l'emblème, les coins et le cadre gardent leur forme.

    python tools/dos.py

Écrit img/<série>/<numéro>(3).dos.webp et (4).dos.webp (688 × 960, montrés seulement dans la vue en grand) et la
liste js/dos.js, pour chaque R3 / R4 de personnage dont l'image sans texte est dans tools/.cache/etapes/1-sans-texte/.
Demande Pillow.
"""
import json
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / 'tools' / '.cache' / 'etapes' / '1-sans-texte'
SIZE = (688, 960)


GENERIC = ROOT / 'tools' / '.cache' / 'dos' / 'UI_Gcg_CardBack_01.png'


def widen(a, x0, x1, extra):
    """Élargit l'image a (H × W × C) de extra px en étirant ses colonnes x0 à x1."""
    import numpy as np
    strip = np.asarray(Image.fromarray(a[:, x0:x1]).resize((x1 - x0 + extra, a.shape[0]), Image.BICUBIC))
    return np.concatenate([a[:, :x0], strip, a[:, x1:]], 1)


def generic():
    """Le dos commun, aux proportions des cartes (63 × 88), 688 × 960."""
    import numpy as np
    im = Image.open(GENERIC).convert('RGBA')
    a = np.asarray(im)
    ys, xs = np.nonzero(a[..., 3] > 8)
    a = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]  # (marge transparente)
    H, W = a.shape[:2]
    extra = round(H * SIZE[0] / SIZE[1]) - W
    band = 61  # haut et bas : le cadre et ses coins ; élargis au milieu (des traits droits seulement)
    top, mid, bot = a[:band], a[band:H - band], a[H - band:]
    top, bot = (widen(x, W // 2 - 30, W // 2 + 30, extra) for x in (top, bot))
    half = extra // 2  # milieu : la bande unie entre le trait du cadre et le cercle, à gauche et à droite
    mid = widen(widen(mid, W - 38, W - 26, extra - half), 26, 38, half)
    out = Image.fromarray(np.concatenate([top, mid, bot], 0)).resize(SIZE, Image.LANCZOS)
    bg = Image.new('RGB', SIZE, tuple(int(v) for v in a[H // 2, 6, :3]))  # coins arrondis : la couleur du bord
    bg.paste(out, (0, 0), out)
    bg.save(ROOT / 'img' / 'dos.webp', 'WEBP', quality=86, method=6)


def main():
    keys, outs = [], []
    for p in sorted(SRC.glob('*-C*(*).png')):
        stem = p.stem  # numéro(rareté)
        if stem[-2] not in '34':
            continue
        out = ROOT / 'img' / stem.split('-')[0] / f'{stem}.dos.webp'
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
        f"const DOS = new Set({json.dumps(keys)});\n", encoding='utf-8')
    if GENERIC.exists():
        generic()
    print(f'{len(keys)} dos, {sum(o.stat().st_size for o in outs) / 1e6:.1f} Mo ; dos commun : img/dos.webp')


if __name__ == '__main__':
    main()
