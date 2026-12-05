"""Dos des cartes des personnages : l'illustration de leur R4 sans aucun texte (étape 1 du nouveau process R3 / R4,
tools/sans_texte.py), le même dos pour R1 à R4 pour le moment (le dos d'une vraie R4 montre son illustration sans
texte). Pas d'effet ni de calque sur le dos.

    python tools/dos.py

Écrit img/<série>/<numéro>.dos.webp (688 × 960, montré seulement dans la vue en grand) et la liste js/dos.js, pour
chaque personnage dont la R4 sans texte est dans tools/.cache/etapes/1-sans-texte/. Demande Pillow.
"""
import json
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / 'tools' / '.cache' / 'etapes' / '1-sans-texte'
SIZE = (688, 960)


def main():
    ids = []
    for p in sorted(SRC.glob('*-C*(4).png')):
        cid = p.stem[:-3]
        out = ROOT / 'img' / cid.split('-')[0] / f'{cid}.dos.webp'
        if not out.exists() or out.stat().st_mtime < p.stat().st_mtime:
            im = Image.open(p).convert('RGB')
            if im.size != SIZE:
                im = im.resize(SIZE, Image.LANCZOS)
            im.save(out, 'WEBP', quality=84, method=6)
        ids.append(cid)
    (ROOT / 'js' / 'dos.js').write_text(
        "// Généré par tools/dos.py : les personnages qui ont un dos (img/<série>/<numéro>.dos.webp).\n"
        "'use strict';\n\n"
        f"const DOS = new Set({json.dumps(ids)});\n", encoding='utf-8')
    size = sum((ROOT / 'img' / i.split('-')[0] / f'{i}.dos.webp').stat().st_size for i in ids)
    print(f'{len(ids)} dos, {size / 1e6:.1f} Mo')


if __name__ == '__main__':
    main()
