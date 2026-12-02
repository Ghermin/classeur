"""Convertit le dossier d'images des cartes en WebP compacts pour l'appli, et écrit la liste js/images.js.

    python tools/images.py "C:/chemin/vers/images"

Entrée : <dossier>/<série>/<numéro>(<rareté>).png (ex. GCG01B/GCG01B-C006(4).png).
Sortie : img/<série>/<numéro>(<rareté>).webp, 430 px de large ; les fichiers déjà convertis sont gardés.
Demande Pillow (pip install pillow).
"""
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'img'
WIDTH = 430
NAME = re.compile(r'^(GCG[\w]*-[A-Z]+\d+)\((\w+)\)\.(png|jpe?g|webp)$', re.I)


def convert(job):
    src, dst = job
    if dst.exists() and dst.stat().st_mtime >= src.stat().st_mtime:
        return 'gardée'
    with Image.open(src) as im:
        im = im.convert('RGBA')
        if im.width > WIDTH:
            im = im.resize((WIDTH, round(im.height * WIDTH / im.width)), Image.LANCZOS)
        dst.parent.mkdir(parents=True, exist_ok=True)
        im.save(dst, 'WEBP', quality=82, method=6)
    return 'convertie'


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    src = Path(sys.argv[1])
    jobs, keys = [], []
    for f in sorted(src.rglob('*')):
        m = NAME.match(f.name)
        if not m or not f.is_file():
            continue
        card, grade = m.group(1).upper(), m.group(2).upper()
        if re.match(r'^GCG\d+S-', card) or grade == '0':
            continue  # decks de démarrage (Lv0) : pas dans le classeur
        dst = OUT / card.split('-')[0] / f'{card}({grade}).webp'
        jobs.append((f, dst))
        keys.append(f'{card}#{grade}')
    with ProcessPoolExecutor() as ex:
        res = list(ex.map(convert, jobs, chunksize=16))
    keys = sorted(set(keys))
    (ROOT / 'js' / 'images.js').write_text(
        '// Généré par tools/images.py : les cartes qui ont une image dans img/ (clé « numéro#rareté »).\n'
        "'use strict';\n\n"
        f'const IMAGES = new Set({json.dumps(keys, separators=(",", ":"))});\n',
        encoding='utf-8')
    size = sum(p.stat().st_size for p in OUT.rglob('*.webp'))
    print(f"{res.count('convertie')} converties, {res.count('gardée')} gardées, {len(keys)} images, {size / 1e6:.0f} Mo dans img/")


if __name__ == '__main__':
    main()
