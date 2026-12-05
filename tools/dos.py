"""Dos des cartes des personnages : la carte sans aucun texte (étape 1 du nouveau process R3 / R4, tools/sans_texte.py),
la R3 pour les R1 à R3, la R4 pour la R4 (le dos d'une vraie R4 montre son illustration sans texte). Pas d'effet ni de
calque sur le dos.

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
    print(f'{len(keys)} dos, {sum(o.stat().st_size for o in outs) / 1e6:.1f} Mo')


if __name__ == '__main__':
    main()
