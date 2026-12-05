"""Première version des finitions des R4 (étape « 2. Finitions » de tools/detourage.py), faite d'office à partir des
zones de l'illustration (tools/zones.py), à reprendre ensuite à la main dans l'outil :

- tools/.cache/r4-mains/<numéro>.sans-contour.png : ce que le calque du personnage contient sans être lui ni sa tenue (vent,
  pétales, cristaux, flammes, eau, glace, éclats, décor au premier plan) : ni contour, ni lineart, leur propre holo.
Les R3 n'ont pas de finitions : leur contour et son lineart couvrent tout le calque du personnage.
Les parties brillantes (tools/.cache/r4-mains/<numéro>.brillant.png, R4 seulement) ne sont plus faites d'office : seulement
peintes à la main dans tools/detourage.py (la règle les proposait encore sur --planche, en magenta).

    python tools/finitions.py [<numéro>…] [--refaire]       sans numéro : les R4 qui ont leurs zones (tools/zones.py) ;
                                                             une finition déjà là (peinte à la main) n'est pas touchée
                                                             sans --refaire
    python tools/finitions.py --planche <sortie.jpg> <numéro>…  zones numérotées, effets en cyan, brillant en magenta

Choix des zones (celles qui sont pour plus de moitié dans le calque du personnage) : un effet n'est pas vu comme un
personnage par le modèle anime (isnetis), n'a presque pas de lineart sombre, et il est vif (coloré et clair) ou
translucide ; une pièce brillante est petite, pas de la peau, et argentée ou dorée avec du modelé, ou nettement plus
claire que son pourtour. Puis, carte par carte, les zones ajoutées ou retirées à l'œil, dans
tools/finitions-retouches.json : {"<numéro>": {"effets": [+n, -n…], "brillant": [+n, -n…]}} (numéros de --planche ;
"seul": true pour ne garder que les zones données).
Ensuite : python tools/masques.py --finitions <numéro>… (ou tout refaire).
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import masques as M  # noqa: E402
import zones as Z  # noqa: E402

TW, TH = Z.TW, Z.TH
MAINS = M.ROOT / 'tools' / '.cache' / 'r4-mains'
RETOUCHES = HERE / 'finitions-retouches.json'


def card_path(i):
    """« <numéro> » : la R4 (les R3 n'ont pas de finitions)."""
    if i.endswith(')'):
        sys.exit(f'{i} : seulement les R4 ont des finitions')
    return next(M.ROOT.glob(f'img/*/{i}(4).webp'))


def out_file(i, kind):
    """tools/.cache/r4-mains/<numéro>.<sorte>.png (l'outil de détourage)."""
    return MAINS / f'{i}.{kind}.png'


def _rs(a):
    import cv2
    return cv2.resize(a, (TW, TH), interpolation=cv2.INTER_AREA)


def load(i):
    p = card_path(i)
    fs = M.calques.cached(p)
    if M.needs_segment(p):
        M.segment([p])
    rgb, A = M.subject_layer(p)
    # R4 : les zones d'avant (tools/.cache/zones/v1/), celles des numéros de tools/finitions-retouches.json
    v1 = (Z.V1 / f'{i}.png').exists()
    return dict(lab=Z.load(i, Z.V1 if v1 else Z.ZONES), A=_rs(A),
                il=_rs(np.asarray(Image.open(fs['illustration']).convert('RGB'), np.float32) / 255),
                isn=_rs(M.f32(Image.open(M.person_clean_file(p)).convert('L'))),
                txt=_rs(M.f32(Image.open(fs['textes']).convert('L'))))


def features(d):
    """Pour chaque zone : sa part dans le personnage, ce qu'en pense isnetis, la densité de son lineart sombre, ses
    couleurs, sa part de peau, d'or, d'argent, son modelé et son contraste avec son pourtour."""
    import cv2
    lab, il, A = d['lab'], d['il'], d['A']
    n = lab.max() + 1
    lum = il @ np.array([.2126, .7152, .0722], np.float32)
    mx, mn = il.max(-1), il.min(-1)
    dd = mx - mn + 1e-6
    r, g, b = il[..., 0], il[..., 1], il[..., 2]
    hue = np.where(mx == r, ((g - b) / dd) % 6, np.where(mx == g, (b - r) / dd + 2, (r - g) / dd + 4)) * 60
    sat = (mx - mn) / np.maximum(mx, 1e-6)
    ell = lambda k: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
    dark = cv2.morphologyEx(lum, cv2.MORPH_BLACKHAT, ell(4)) > .12
    spec = cv2.morphologyEx(lum, cv2.MORPH_TOPHAT, ell(5)) > .08
    cnt = np.bincount(lab.ravel(), minlength=n).astype(np.float64)
    mean = lambda v: np.bincount(lab.ravel(), v.ravel().astype(np.float64), n) / np.maximum(cnt, 1)
    F = dict(area=cnt / (TW * TH), ain=mean(A), isn=mean(d['isn']), dens=mean(dark), lum=mean(lum), sat=mean(sat),
             mx=mean(mx), soft=mean((A > .05) & (A < .85)), spec=mean(spec), txt=mean(d['txt']),
             gold=mean((hue > 32) & (hue < 58) & (sat > .35) & (mx > .5)),
             silver=mean((lum > .62) & (sat < .2)),
             skin=mean((hue > 8) & (hue < 40) & (sat > .1) & (sat < .5) & (lum > .55)))
    F['lstd'] = np.sqrt(np.maximum(mean(lum ** 2) - F['lum'] ** 2, 0))
    F['contrast'] = np.zeros(n)
    for t in range(1, n):
        z = lab == t
        if not z.any():
            continue
        ys, xs = np.nonzero(z)
        y0, y1, x0, x1 = max(ys.min() - 8, 0), ys.max() + 9, max(xs.min() - 8, 0), xs.max() + 9
        zz = z[y0:y1, x0:x1].astype(np.uint8)
        ring = (cv2.dilate(zz, ell(6)) > 0) & (zz == 0) & (A[y0:y1, x0:x1] > .5)
        if ring.sum() > 20:
            F['contrast'][t] = F['lum'][t] - lum[y0:y1, x0:x1][ring].mean()
    return F


def choose(F):
    """(zones des effets, zones brillantes), d'après les caractéristiques seules."""
    n = len(F['area'])
    inside = (F['ain'] > .5) & (F['area'] > 0) & (F['txt'] < .5)
    vivid = ((F['sat'] > .35) & (F['mx'] > .65)) | ((F['soft'] > .15) & (F['lum'] > .5)) | ((F['lum'] > .75) & (F['sat'] > .15))
    fx = {t for t in range(1, n) if inside[t] and F['isn'][t] < .45 and F['dens'][t] < .1 and vivid[t]}
    # (à peine un point de départ : les couleurs seules confondent le métal, la peau pâle et les étoffes claires)
    metal = (((F['silver'] > .5) & (F['spec'] > .25)) | ((F['gold'] > .5) & (F['lstd'] > .12) & (F['spec'] > .1)))
    hl = {t for t in range(1, n) if inside[t] and t not in fx and metal[t] and F['skin'][t] < .3 and F['area'][t] < .006}
    return fx, hl


def retouches():
    return json.loads(RETOUCHES.read_text('utf-8')) if RETOUCHES.exists() else {}


def selection(i, d=None):
    d = d or load(i)
    fx, hl = choose(features(d))
    r = retouches().get(i, {})
    if r.get('seul'):  # la règle s'est trop trompée : seulement les zones données
        fx, hl = set(), set()
    for s, key in ((fx, 'effets'), (hl, 'brillant')):
        for v in r.get(key, []):
            (s.add if v > 0 else s.discard)(abs(v))
    hl -= fx
    return d, fx, hl


def write(i, again=False):
    d, fx, hl = selection(i)
    done = []
    for kind, s in (('sans-contour', fx),):  # (le brillant : à la main seulement)
        f = out_file(i, kind)
        if f.exists() and not again:
            continue
        m = np.isin(d['lab'], list(s)) & (d['A'] > .3)
        if m.any():
            f.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray((m * 255).astype(np.uint8)).save(f, optimize=True)
            mark_auto(i, True)
            done.append(kind)
        elif f.exists():
            f.unlink()
            mark_auto(i, False)
    return done


AUTO = Path(__file__).resolve().parent / '.cache' / 'r4-mains' / 'finitions-auto.txt'


def mark_auto(i, on):
    """tools/.cache/r4-mains/finitions-auto.txt : les finitions encore telles qu'écrites ici. La page s'en sert ;
    tools/detourage.py ne les reprend pas (la première fois, tout le calque y est avec contour) et retire la carte de
    la liste dès qu'on y peint sa finition."""
    s = set(AUTO.read_text('utf-8').split()) if AUTO.exists() else set()
    (s.add if on else s.discard)(i)
    AUTO.write_text(''.join(f'{k}\n' for k in sorted(s)), 'utf-8')


def planche(out, ids, scale=.7):
    """Chaque carte : l'illustration, ses effets en cyan, ses pièces brillantes en magenta, les numéros des zones du
    personnage (le décor est voilé)."""
    import cv2
    tiles = []
    font = ImageFont.truetype('arialbd.ttf', 12)
    for i in ids:
        d, fx, hl = selection(i)
        lab, il, A = d['lab'], d['il'].copy(), d['A']
        n = lab.max() + 1
        inn = np.bincount(lab.ravel(), A.ravel(), n) / np.maximum(np.bincount(lab.ravel(), minlength=n), 1) > .5
        im = il * .95
        im[~inn[lab]] *= .35
        e = np.zeros((TH, TW), bool)
        e[:, 1:] |= lab[:, 1:] != lab[:, :-1]
        e[1:] |= lab[1:] != lab[:-1]
        im[e & inn[lab]] = (1, 1, .3)
        for s, c in ((fx, (0, .8, 1)), (hl, (1, .1, .85))):
            m = np.isin(lab, list(s)).astype(np.uint8)
            rim = (cv2.dilate(m, np.ones((5, 5), np.uint8)) > 0) & ~(cv2.erode(m, np.ones((5, 5), np.uint8)) > 0)
            im[m > 0] = im[m > 0] * .75 + np.array(c) * .25
            im[rim] = c
        t_im = Image.fromarray((np.clip(im, 0, 1) * 255).astype(np.uint8)).resize((round(TW * scale), round(TH * scale)), Image.LANCZOS)
        dr = ImageDraw.Draw(t_im)
        for t in range(1, n):
            if not inn[t]:
                continue
            mm = np.pad((lab == t).astype(np.uint8), 1)
            dt = cv2.distanceTransform(mm, cv2.DIST_L2, 5)[1:-1, 1:-1]
            y, x = np.unravel_index(dt.argmax(), dt.shape)
            dr.text((int(x * scale), int(y * scale)), str(t), fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0),
                    font=font, anchor='mm')
        dr.text((6, 6), i, fill=(255, 255, 0), stroke_width=2, stroke_fill=(0, 0, 0), font=ImageFont.truetype('arialbd.ttf', 18))
        tiles.append(Image.fromarray((il * 255).astype(np.uint8)).resize(t_im.size, Image.LANCZOS))
        tiles.append(t_im)
    w, h = tiles[0].size
    sheet = Image.new('RGB', (w * len(tiles), h))
    for k, t in enumerate(tiles):
        sheet.paste(t, (k * w, 0))
    sheet.save(out, quality=88)


if __name__ == '__main__':
    args = sys.argv[1:]
    if args[:1] == ['--planche']:
        planche(args[1], args[2:])
    else:
        names = [a for a in args if not a.startswith('--')]
        # sans numéro : les R4 qui ont leurs zones (celles des R3 servent à l'outil de détourage, pas aux finitions)
        names = names or sorted(i for i in {f.stem for f in Z.ZONES.glob('*.png')} | {f.stem for f in Z.V1.glob('*.png')}
                                if not i.endswith(')'))
        for i in names:
            print(i, write(i, '--refaire' in args) or 'gardé', flush=True)
