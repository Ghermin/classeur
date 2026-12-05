"""Étape 1 par lots : cartes envoyées à ezremove.ai (Text Remover, modèle V2), puis tools/sans_texte.py sur chacune.

    python tools/ezremove_lot.py suivantes 8 [GCG01B]   # les 8 cartes suivantes (R3 / R4) pas encore envoyées
    python tools/ezremove_lot.py recup <fichier.json>    # {carte: lien du résultat} : télécharge, étape 1, planche
    python tools/ezremove_lot.py etat [GCG01B]           # où on en est

Registre des envois : tools/.cache/etapes/1-sans-texte/sources/registre.tsv. Une carte y est inscrite AVANT d'être
envoyée (« suivantes ») : elle n'est jamais renvoyée, même si son résultat se perd (chaque envoi coûte des crédits).
L'envoi lui-même se fait dans la page d'ezremove, connectée, par tools/ezremove_lot.js (ezLot([...cartes])) : l'image
est prise sur la page publiée du classeur (ghermin.github.io/classeur/img/...@2x.webp).
Planche de contrôle du dernier lot : tools/.cache/etapes/1-sans-texte/dernier-lot.jpg (carte | sans texte), et
l'écart hors de la zone et les restes de texte détectés (PP-OCR, voir tools/masques.py) affichés pour chaque carte.
"""
import datetime
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sans_texte  # noqa: E402

ROOT = sans_texte.ROOT
OUT = sans_texte.OUT
SRC = OUT / 'sources'
REG = SRC / 'registre.tsv'


def registre():
    if not REG.exists():
        return {}
    lines = REG.read_text(encoding='utf-8').splitlines()[1:]
    return {l.split('\t')[0]: l for l in lines if l.strip()}


def inscrire(stem, note):
    if not REG.exists():
        REG.write_text('carte\tenvoi\tnote\n', encoding='utf-8')
    with REG.open('a', encoding='utf-8') as f:
        f.write(f'{stem}\t{datetime.date.today()}\t{note}\n')


def cartes(serie):
    """Les R3 / R4 des personnages (C) de la série (pas les actions, A, pour le moment : demandé le 2026-12-05)."""
    ps = sorted((ROOT / 'img' / serie).glob(f'{serie}-C*@2x.webp'))
    return [p.name[:-len('@2x.webp')] for p in ps if p.name[-10] in '34' and p.name.endswith(')@2x.webp')]


def faite(stem):
    return (SRC / f'{stem}.ezremove.png').exists()


def suivantes(n, serie):
    reg = registre()
    todo = [s for s in cartes(serie) if s not in reg and not faite(s)][:n]
    for s in todo:
        inscrire(s, 'envoyée (lot)')
    print(json.dumps(todo))


def residual_text(clean, zone):
    """Restes de texte : (largeur de la plus longue ligne trouvée par le détecteur PP-OCR dans la zone remplacée, en px,
    0 si aucune ; sa boîte). Seules comptent les formes allongées (une ligne de texte), hors du coin du filigrane."""
    import cv2
    import masques
    H, W = zone.shape
    p = masques.text_lines(Image.fromarray((np.clip(clean, 0, 1) * 255).astype(np.uint8)))
    yy, xx = np.mgrid[0:H, 0:W]
    seal = (xx < .36 * W) & (yy > .76 * H)
    m = ((p > .3) & (zone > .5) & ~seal).astype(np.uint8)
    n, _, st, _ = cv2.connectedComponentsWithStats(m)
    lines = [tuple(r[:4]) for r in st[1:] if r[2] >= 25 and r[2] >= 2.5 * r[3]]
    return max(lines, key=lambda r: r[2], default=(0, 0, 0, 0))


def recup(path):
    res = json.loads(Path(path).read_text(encoding='utf-8'))
    tiles = []
    for stem, url in res.items():
        url = url.replace('~', 'https://pbs1.er2imgs.com/removetx/', 1) if url.startswith('~') else url
        dst = SRC / f'{stem}.ezremove.png'
        if not url.startswith('https://'):  # « en cours », « erreur: … », « fait »
            print(f'{stem} : pas de résultat ({url})')
            continue
        if not dst.exists():  # (le CDN refuse le client Python par défaut)
            req = urllib.request.Request(url, headers={'User-Agent': 'curl/8.0'})
            tmp = dst.with_suffix('.tmp')
            tmp.write_bytes(urllib.request.urlopen(req, timeout=60).read())
            tmp.replace(dst)
        try:
            sans_texte.main(stem, dst)
        except (SystemExit, Exception) as e:
            print(f'{stem} : ERREUR {e!r}')
            continue
        clean = np.asarray(Image.open(OUT / f'{stem}.png').convert('RGB'), np.float32) / 255
        zone = np.asarray(Image.open(OUT / f'{stem}.zone.png'), np.float32) / 255
        x, y, w, h = residual_text(clean, zone)
        r = w
        flag = '  <-- texte restant ?' if r else ''
        if r:  # zoom sur le reste trouvé : la carte, puis sans texte
            box = (max(0, x - 40), max(0, y - 30), min(clean.shape[1], x + w + 40), min(clean.shape[0], y + h + 30))
            o = Image.open(ROOT / 'img' / stem.split('-')[0] / f'{stem}@2x.webp').convert('RGB').crop(box)
            c = Image.open(OUT / f'{stem}.png').convert('RGB').crop(box)
            z = Image.new('RGB', (o.width, o.height * 2 + 4), 'white')
            z.paste(o, (0, 0))
            z.paste(c, (0, o.height + 4))
            z.save(OUT / f'{stem}.reste.jpg', quality=90)
            flag += f' {OUT / f"{stem}.reste.jpg"}'
        print(f'{stem} : reste de texte {r} px{flag}')
        card = Image.open(ROOT / 'img' / stem.split('-')[0] / f'{stem}@2x.webp').convert('RGB').resize((230, 321))
        cl = Image.open(OUT / f'{stem}.png').convert('RGB').resize((230, 321))
        t = Image.new('RGB', (464, 336), 'white')
        t.paste(card, (0, 15))
        t.paste(cl, (234, 15))
        ImageDraw.Draw(t).text((2, 1), f'{stem}  texte {r} px', fill='red' if flag else 'black')
        tiles.append(t)
    if tiles:
        cols = 2
        rows = (len(tiles) + cols - 1) // cols
        sheet = Image.new('RGB', (cols * 464, rows * 336), 'white')
        for i, t in enumerate(tiles):
            sheet.paste(t, ((i % cols) * 464, (i // cols) * 336))
        sheet.save(OUT / 'dernier-lot.jpg', quality=85)
        print(OUT / 'dernier-lot.jpg')


def etat(serie):
    cs = cartes(serie)
    reg = registre()
    done = [s for s in cs if faite(s)]
    lost = [s for s in cs if s in reg and not faite(s)]
    print(f'{serie} : {len(cs)} cartes R3/R4, {len(done)} faites, {len(cs) - len(done) - len(lost)} à envoyer')
    if lost:
        print('envoyées sans résultat (ne pas renvoyer sans accord) :', ' '.join(lost))


if __name__ == '__main__':
    a = sys.argv[1:]
    if a[:1] == ['suivantes'] and len(a) >= 2:
        suivantes(int(a[1]), a[2] if len(a) > 2 else 'GCG01B')
    elif a[:1] == ['recup'] and len(a) == 2:
        recup(a[1])
    elif a[:1] == ['etat']:
        etat(a[1] if len(a) > 1 else 'GCG01B')
    else:
        sys.exit(__doc__)
