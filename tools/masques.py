"""Masques de brillance des cartes Lv3 / Lv4 : où le holo et la dorure se posent sur la vraie carte.

    python tools/masques.py              # tous les masques, à partir des images de img/
    python tools/masques.py --refaire    # les refait tous, même ceux qui sont à jour
    python tools/masques.py --detourer   # refait aussi les détourages des personnages (tools/.cache/personnages/)
    python tools/masques.py --apercu A B # écrit un aperçu (image | holo | dorure) des cartes A, B… dans tools/.cache/
                                         # (A = numéro et rareté, ex. GCG01B-C003(4))

Calé sur des photos de vraies cartes :
- Holo (.m.webp) : le pelliculage arc-en-ciel couvre le fond et les zones sombres ou colorées ; le personnage reste
  mat (Lv3 et Lv4). Le personnage est détouré par un modèle de segmentation anime (isnetis.onnx, projet
  skytnt/anime-seg sur Hugging Face, ~170 Mo, lu par onnxruntime), à mettre dans tools/.cache/modele/ ; les
  détourages sont gardés dans tools/.cache/personnages/. Sur le fond, les blancs et couleurs claires restent mats
  (Lv3 ; en Lv4 seuls les blancs). Le texte du bas l'est en partie.
- Dorure (.f.webp) : la dorure à chaud se pose sur le cadre et le nom du bandeau du haut et, sur les personnages,
  sur la goutte des PV et son chiffre. On la trouve dans l'image elle-même (pixels dorés de ces deux zones), donc
  exactement sur le dessin ; les cartes action n'ont pas de PV (le coût en haut à gauche reste mat).
Sortie : img/<série>/<numéro>(<rareté>).m.webp et .f.webp, en demi-taille, blanc avec la brillance dans le canal
alpha (lu par mask-image). Demande Pillow, numpy et onnxruntime.
"""
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
IMG = ROOT / 'img'
GRADES = ('(3)', '(4)')


def smooth(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def characters():
    """Numéros des cartes personnage (elles seules ont des PV), lus dans js/catalog.js."""
    rows = re.findall(r'^\s*(\[".*?"\]),?$', (ROOT / 'js' / 'catalog.js').read_text(encoding='utf-8'), re.M)
    return {r[0] for r in map(json.loads, rows) if r[3] == 'personnage'}


def alpha_png(m):
    white = Image.new('L', (m.shape[1], m.shape[0]), 255)
    a = Image.fromarray((np.clip(m, 0, 1) * 255).astype(np.uint8))
    return Image.merge('RGBA', (white, white, white, a))


TPL_SIZE = (172, 240)
MODEL = ROOT / 'tools' / '.cache' / 'modele' / 'isnetis.onnx'
PERSONS = ROOT / 'tools' / '.cache' / 'personnages'


def person_file(path):
    return PERSONS / f'{path.stem}.png'


def segment(paths):
    """Détoure le personnage de chaque carte (modèle anime-seg), gardé en PNG dans tools/.cache/personnages/."""
    if not paths:
        return
    if not MODEL.exists():
        sys.exit(f'Modèle de détourage absent : télécharger isnetis.onnx (huggingface.co/skytnt/anime-seg) dans {MODEL}')
    import onnxruntime as ort
    sess = ort.InferenceSession(str(MODEL), providers=['CPUExecutionProvider'])
    PERSONS.mkdir(parents=True, exist_ok=True)
    s = 1024
    for i, p in enumerate(paths, 1):
        im = Image.open(p).convert('RGB')
        w0, h0 = im.size
        h, w = (s, int(s * w0 / h0)) if h0 > w0 else (int(s * h0 / w0), s)
        ph, pw = (s - h) // 2, (s - w) // 2
        inp = np.zeros((s, s, 3), np.float32)
        inp[ph:ph + h, pw:pw + w] = np.asarray(im.resize((w, h), Image.BILINEAR), np.float32) / 255
        m = sess.run(None, {'img': inp.transpose(2, 0, 1)[None]})[0][0, 0][ph:ph + h, pw:pw + w]
        Image.fromarray((np.clip(m, 0, 1) * 255).astype(np.uint8)).resize((w0, h0), Image.BILINEAR).save(person_file(p))
        print(f'\rdétourage {i}/{len(paths)}', end='', flush=True)
    print()


def person(path, size):
    m = np.asarray(Image.open(person_file(path)).resize(size, Image.BILINEAR), np.float32) / 255
    return smooth(.25, .6, m)


def templates(files, chars):
    """Forme du bandeau du nom et de la goutte des PV, commune à toutes les cartes d'un même gabarit
    (personnage / action, Lv3 / Lv4) : les pixels du haut de la carte qui ne changent pas d'une carte à l'autre.
    Le fond de l'illustration, lui, change : il reste hors du gabarit même s'il est jaune ou doré."""
    groups = {}
    for p in files:
        groups.setdefault((card_id(p) in chars, p.stem[-3:]), []).append(p)
    out = {}
    for k, ps in groups.items():
        stack = np.stack([np.asarray(Image.open(p).convert('RGB').resize(TPL_SIZE, Image.BILINEAR), np.float32) / 255 for p in ps])
        std = stack.std(0).mean(-1)
        same = (std < (.07 if len(ps) > 8 else .03)).astype(np.float32)
        same[int(TPL_SIZE[1] * .15):] = 0
        img = Image.fromarray((same * 255).astype(np.uint8))
        # On bouche les trous (le nom et le chiffre changent d'une carte à l'autre) et on retire les miettes.
        img = img.filter(ImageFilter.MaxFilter(7)).filter(ImageFilter.MinFilter(7))
        img = img.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.MaxFilter(3))
        # Bandeau : chaque ligne est pleine entre ses deux bouts (sur les Lv4 il est translucide, seuls ses
        # embouts sont identiques d'une carte à l'autre ; au milieu, le nom change).
        t = np.asarray(img).copy()
        c0, c1 = int(TPL_SIZE[0] * .19), int(TPL_SIZE[0] * .81)  # sans la goutte des PV, à gauche
        for yy in range(t.shape[0]):
            xs = np.nonzero(t[yy, c0:c1] > 127)[0]
            if len(xs) > 1:
                t[yy, c0 + xs[0]:c0 + xs[-1] + 1] = 255
        out[k] = Image.fromarray(t).filter(ImageFilter.GaussianBlur(1))
    return out


def masks(path, has_hp, tpl=None):
    grade4 = path.stem.endswith('(4)')
    im = Image.open(path).convert('RGBA')
    w, h = im.size
    small = im.resize((w // 2, h // 2), Image.LANCZOS)
    a = np.asarray(small).astype(np.float32) / 255
    rgb, alpha = a[..., :3], a[..., 3]
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mx, mn = rgb.max(-1), rgb.min(-1)
    d = mx - mn + 1e-6
    lum = rgb @ np.array([.2126, .7152, .0722], np.float32)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0)
    hue = np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) * 60
    hh, ww = lum.shape
    y = np.arange(hh)[:, None] / hh
    x = np.arange(ww)[None, :] / ww

    # Holo : clair et peu saturé = mat ; sombre ou coloré = métallisé. Lv4 : seuls les blancs restent mats.
    if grade4:
        matte = smooth(.68, .9, lum) * (1 - smooth(.18, .45, sat))
        floor = .3
    else:
        matte = smooth(.55, .85, lum) * (1 - smooth(.35, .7, sat))
        floor = .18
    holo = np.maximum(np.clip(1 - matte, 0, 1), floor)
    holo *= 1 - person(path, (ww, hh))  # le personnage reste mat, comme sur les vraies cartes
    holo *= 1 - .6 * smooth(.66, .72, y) * (1 - smooth(.95, .98, y))  # texte du bas : en grande partie mat
    holo *= alpha

    # Dorure : pixels dorés (jaune-orangé, assez saturés et clairs) du bandeau du nom et de la goutte des PV.
    # (Lv4 : le bandeau est translucide, l'illustration se voit au travers ; il faut un or plus franc.)
    s0, s1 = (.32, .5) if grade4 else (.2, .38)
    gold = smooth(16, 28, hue) * (1 - smooth(50, 60, hue)) * smooth(s0, s1, sat) * smooth(.33, .55, mx)
    band = smooth(.15, .18, x) * (1 - smooth(.79, .81, x)) * (1 - smooth(.105, .118, y))
    zone = band
    if has_hp:
        drop = ((x - .096) / .088) ** 2 + ((y - .072) / .066) ** 2
        zone = np.maximum(zone, 1 - smooth(.8, 1, drop))
    if tpl is not None:
        zone = zone * np.asarray(tpl.resize((ww, hh), Image.BILINEAR), np.float32) / 255
    foil = gold * zone * alpha
    # La dorure est de l'or, pas du holo : pas d'arc-en-ciel par-dessus.
    holo *= 1 - np.clip(foil * 1.6, 0, 1)

    blur = lambda img, rr: img.filter(ImageFilter.GaussianBlur(rr))
    return blur(alpha_png(holo), .8), blur(alpha_png(foil), .5), small


def make(job):
    path, has_hp, tpl, force = job
    if not force and up_to_date(path):
        return 'gardé'
    outs = outputs(path)
    for img, out in zip(masks(path, has_hp, tpl)[:2], outs):
        img.save(out, 'WEBP', quality=70, method=6)
    return 'fait'


def outputs(path):
    return path.with_name(path.stem + '.m.webp'), path.with_name(path.stem + '.f.webp')


def up_to_date(path):
    return all(o.exists() and o.stat().st_mtime >= path.stat().st_mtime for o in outputs(path)) and person_file(path).exists()


def card_id(path):
    return path.stem.rsplit('(', 1)[0]


def sources():
    return [p for p in IMG.rglob('*.webp') if not p.stem.endswith(('.m', '.f')) and p.stem.endswith(GRADES)]


def apercu(names):
    chars = characters()
    tpls = templates(sources(), chars)
    out = ROOT / 'tools' / '.cache'
    out.mkdir(parents=True, exist_ok=True)
    tiles = []
    for n in names:
        p = IMG / n.split('-')[0] / f'{n}.webp'
        if n.startswith('GCG-'):
            p = IMG / 'GCG' / f'{n}.webp'
        hp = card_id(p) in chars
        if not person_file(p).exists():
            segment([p])
        holo, foil, small = masks(p, hp, tpls[(hp, p.stem[-3:])])
        bg = Image.new('RGB', small.size, 'black')
        tiles += [small.convert('RGB'), Image.composite(Image.new('RGB', small.size, 'white'), bg, holo.split()[3]),
                  Image.composite(Image.new('RGB', small.size, 'gold'), small.convert('RGB').point(lambda v: v // 3), foil.split()[3])]
    W = sum(t.width for t in tiles)
    sheet = Image.new('RGB', (W, max(t.height for t in tiles)), 'white')
    x = 0
    for t in tiles:
        sheet.paste(t, (x, 0))
        x += t.width
    sheet.save(out / 'apercu-masques.png')
    print(out / 'apercu-masques.png')


def main():
    if len(sys.argv) > 2 and sys.argv[1] == '--apercu':
        return apercu(sys.argv[2:])
    chars = characters()
    force = '--refaire' in sys.argv
    files = sources()
    segment([p for p in files if not person_file(p).exists() or '--detourer' in sys.argv])
    tpls = templates(files, chars)
    jobs = [(p, card_id(p) in chars, tpls[(card_id(p) in chars, p.stem[-3:])], force) for p in files]
    with ProcessPoolExecutor() as ex:
        res = list(ex.map(make, jobs, chunksize=8))
    size = sum(p.stat().st_size for p in IMG.rglob('*.[mf].webp'))
    print(f"{res.count('fait')} cartes faites, {res.count('gardé')} gardées, masques : {size / 1e6:.1f} Mo")


if __name__ == '__main__':
    main()
