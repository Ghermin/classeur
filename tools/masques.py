"""Masques de brillance des cartes : où chaque effet se pose sur la vraie carte.

    python tools/masques.py              # tous les masques, à partir des images de img/
    python tools/masques.py --refaire    # les refait tous, même ceux qui sont à jour
    python tools/masques.py --r4         # refait ceux des R4
    python tools/masques.py --detourer   # refait aussi les détourages des personnages (tools/.cache/personnages/)
    python tools/masques.py --calques    # refait aussi la décomposition des R3 / R4 (tools/calques.py)
    python tools/masques.py --carte GCG01B-C001  # refait une R4 seule (calques et images), même à jour
    python tools/masques.py --dorure     # refait seulement la dorure (.f.webp) des R3 / R4
    python tools/masques.py --palettes   # refait js/contours.js (palette du fond de chaque R3 / R4)
    python tools/masques.py --apercu A B # écrit un aperçu (image puis chaque masque) des cartes A, B… dans tools/.cache/
                                         # (A = numéro et rareté, ex. GCG01B-C003(4))

Calé sur des photos de vraies cartes. À lancer après tools/images.py puis tools/agrandir.py (les R3 / R4 partent des
images @2x).
R1 / R2 : le personnage est détouré par un modèle de segmentation anime (isnetis.onnx, projet skytnt/anime-seg sur
Hugging Face, ~170 Mo, lu par onnxruntime), à mettre dans tools/.cache/modele/ ; il tourne sur plusieurs processus,
chaque carte passe aussi en miroir (moyenne des deux), et les détourages sont gardés dans tools/.cache/personnages/
(refaits seulement si l'image change).
R3 / R4 : décomposées en calques par tools/calques.py (textes, goutte et bandeau, illustration sans texte, personnage,
fond sans personnage), gardés dans tools/.cache/calques/.
- .m.webp (R1 à R4) : où se pose le holo, toujours hors du personnage. R3 / R4 : le fond est métallisé, seuls ses
  blancs francs restent un peu mats ; ni le personnage ni le texte.
- .f.webp (R3 / R4) : la dorure à chaud du bandeau du nom et, sur les personnages, de la goutte des PV : les pixels
  dorés de ces deux formes, séparées (relevées sur toutes les cartes du même gabarit) ; jamais le coût des actions ;
  et la pastille de la rareté, en bas à droite après le numéro.
- .s.webp (R3 / R4) : les points brillants du personnage, sur les reflets de ses parties claires et métallisées
  (armure, plis clairs des vêtements), pas la peau ni les zones sombres.
- R4, trois calques, @2x, du plus bas au plus haut :
  .b.webp le fond : le décor reconstitué derrière le personnage, l'image ailleurs (glisse un peu à l'opposé) ;
  .p.webp le personnage, sans le texte (rebouché dessous), bord net (glisse un peu avec l'inclinaison) ;
  .t.webp où reposer l'image elle-même, immobile, par-dessus : tous les textes, icônes, numéro, marque, bandeau du
  nom et goutte des PV, sceau (opacité seule). Au repos, la carte est l'image.
- img/cadre-2.webp : le trait doré du cadre des R2 et les étoiles des coins, commun à toutes les R2 (relevé sur la
  moyenne des contours de toutes les R2).
Masques blancs avec l'effet dans le canal alpha (lu par mask-image). Demande Pillow, numpy, onnxruntime et opencv-python-headless.
"""
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

import calques

ROOT = Path(__file__).resolve().parent.parent
IMG = ROOT / 'img'
GRADES = ('(1)', '(2)', '(3)', '(4)')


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
FRAME = IMG / 'cadre-2.webp'


TEXT_MODEL = ROOT / 'tools' / '.cache' / 'texte' / 'ch_PP-OCRv4_det_infer.onnx'
_txt = None


def text_lines(im):
    """Probabilité « ligne de texte » de chaque pixel (détecteur PP-OCRv4, carte agrandie ~×3 : le texte est petit)."""
    global _txt
    if _txt is None:
        if not TEXT_MODEL.exists():
            sys.exit(f'Détecteur de texte absent : télécharger ch_PP-OCRv4_det_infer.onnx (huggingface.co/SWHL/RapidOCR, PP-OCRv4) dans {TEXT_MODEL}')
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        _txt = ort.InferenceSession(str(TEXT_MODEL), so, providers=['CPUExecutionProvider'])
    x = np.asarray(im.convert('RGB').resize((1024, 1440), Image.BICUBIC), np.float32)[..., ::-1] / 255
    x = (x - np.array([.485, .456, .406], np.float32)) / np.array([.229, .224, .225], np.float32)
    prob = _txt.run(None, {'x': np.ascontiguousarray(x.transpose(2, 0, 1)[None])})[0][0, 0]
    return np.asarray(Image.fromarray((prob * 255).astype(np.uint8)).resize(im.size, Image.BILINEAR), np.float32) / 255


def person_file(path):
    return PERSONS / f'{path.stem}.png'


_sess = None


def _seg_init(threads):
    global _sess
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    _sess = ort.InferenceSession(str(MODEL), so, providers=['CPUExecutionProvider'])


def _seg_one(p):
    s = 1024
    im = Image.open(p).convert('RGB')
    w0, h0 = im.size
    h, w = (s, int(s * w0 / h0)) if h0 > w0 else (int(s * h0 / w0), s)
    ph, pw = (s - h) // 2, (s - w) // 2
    inp = np.zeros((s, s, 3), np.float32)
    inp[ph:ph + h, pw:pw + w] = np.asarray(im.resize((w, h), Image.BICUBIC), np.float32) / 255
    run = lambda x: _sess.run(None, {'img': np.ascontiguousarray(x.transpose(2, 0, 1)[None])})[0][0, 0]
    m = (run(inp) + run(inp[:, ::-1])[:, ::-1]) / 2  # l'image et son miroir : moins de trous et de bavures
    m = m[ph:ph + h, pw:pw + w]
    Image.fromarray((np.clip(m, 0, 1) * 255).astype(np.uint8)).resize((w0, h0), Image.BICUBIC).save(person_file(p))
    return p


def segment(paths):
    """Détoure le personnage de chaque carte (modèle anime-seg), gardé en PNG dans tools/.cache/personnages/."""
    if not paths:
        return
    if not MODEL.exists():
        sys.exit(f'Modèle de détourage absent : télécharger isnetis.onnx (huggingface.co/skytnt/anime-seg) dans {MODEL}')
    import os
    PERSONS.mkdir(parents=True, exist_ok=True)
    cpus = os.cpu_count() or 4
    workers = max(1, min(4, cpus // 4, len(paths)))
    with ProcessPoolExecutor(workers, initializer=_seg_init, initargs=(max(1, cpus // workers),)) as ex:
        for i, _ in enumerate(ex.map(_seg_one, paths), 1):
            print(f'\rdétourage {i}/{len(paths)}', end='', flush=True)
    print()


def needs_segment(p):
    f = person_file(p)
    return not f.exists() or f.stat().st_mtime < p.stat().st_mtime


def person(path, size):
    m = np.asarray(Image.open(person_file(path)).resize(size, Image.BILINEAR), np.float32) / 255
    return smooth(.25, .6, m)


def frame(files):
    """Trait doré du cadre des R2 et étoiles des coins : le même sur toutes les R2 (seule sa couleur change, selon
    l'élément). Moyenne des contours de toutes les R2, ramenées à la même taille : le trait ressort net, le reste
    (illustrations, textes) se dilue. On ne garde que le trait (à 29,5 px du bord sur 688) et les coins."""
    W, H = 688, 960
    acc = np.zeros((H, W), np.float32)
    ps = [p for p in files if grade_of(p) == '2']
    for p in ps:
        im = Image.open(p).convert('RGB').resize((W, H), Image.BICUBIC)
        a = np.asarray(im, np.float32) / 255
        acc += np.abs(a - np.asarray(im.filter(ImageFilter.GaussianBlur(3)), np.float32) / 255).sum(-1)
    acc /= max(1, len(ps))
    yy, xx = np.arange(H)[:, None], np.arange(W)[None, :]
    dx = np.minimum(xx, W - 1 - xx).astype(np.float32)
    dy = np.minimum(yy, H - 1 - yy).astype(np.float32)
    line = 29.5
    band = ((np.abs(dx - line) < 6) & (dy >= line - 6)) | ((np.abs(dy - line) < 6) & (dx >= line - 6))
    region = (band | ((dx < 48) & (dy < 48))).astype(np.float32)
    m = np.clip((acc / np.percentile(acc[region > 0], 99.3) - .45) / .3, 0, 1) * region
    img = Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.GaussianBlur(.6))
    alpha_png(np.asarray(img, np.float32) / 255).save(FRAME, 'WEBP', quality=80, method=6)


KINDS = {'1': ('m',), '2': ('m',), '3': ('m', 'f', 's', 'l'), '4': ('m', 'f', 's', 'p', 'b', 't', 'l')}
TEXT_TOP = .655  # haut du cadre du texte (fraction de la hauteur)


def grade_of(path):
    return path.stem[-2]


def dilate(img, px):
    """Grossit une forme (image L) de px pixels de chaque côté."""
    return img.filter(ImageFilter.MaxFilter(2 * px + 1))


def L8(m):
    return Image.fromarray((np.clip(m, 0, 1) * 255 + .5).astype(np.uint8))


def f32(img):
    return np.asarray(img, np.float32) / 255


def masks(path, has_hp):
    """Masques d'une carte, {sorte: image}, et l'image réduite (pour l'aperçu)."""
    grade = grade_of(path)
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
    blur = lambda img, rr: img.filter(ImageFilter.GaussianBlur(rr))

    if grade in '12':
        # R1 / R2 : le reflet ou le grain couvre toute la carte, sauf le personnage (et, en R2, presque tout le texte).
        per = person(path, (ww, hh))
        text = 1 - .6 * smooth(.66, .72, y) * (1 - smooth(.95, .98, y))
        return {'m': blur(alpha_png((1 - per) * (text if grade == '2' else 1) * alpha), .8)}, small

    # R3 / R4 : les calques de tools/calques.py (personnage, textes, goutte et bandeau), en taille @2x.
    lay = calques.load(path)
    at = lambda m, size: f32(L8(m).resize(size, Image.BILINEAR))
    per = smooth(.25, .6, at(lay['personnage'], (ww, hh)))
    txt = at(lay['textes'], (ww, hh))
    forms = at(lay['formes'], (ww, hh))

    # Holo : le fond métallisé (seuls ses blancs francs restent un peu mats), ni le personnage ni le texte.
    matte = smooth(.82, .97, lum) * (1 - smooth(.12, .35, sat))
    holo = np.maximum(1 - matte, .55) * (1 - per) * (1 - txt) * alpha

    # Points brillants du personnage : les reflets du dessin sur ses parties claires et métallisées (zones nettement
    # plus claires que leur entourage, assez larges : pas le bord clair des traits), pas la peau ni les blancs purs
    # (plus clairs), ni les zones très colorées, ni le texte. En pleine taille.
    fa = np.asarray(im.convert('RGB'), np.float32) / 255
    flum = fa @ np.array([.2126, .7152, .0722], np.float32)
    fsat = (fa.max(-1) - fa.min(-1)) / np.maximum(fa.max(-1), 1e-6)
    loc = flum - f32(L8(flum).filter(ImageFilter.GaussianBlur(6)))
    hl = smooth(.05, .12, loc) * smooth(.5, .62, flum) * (1 - smooth(.83, .9, flum)) * (1 - smooth(.3, .45, fsat))
    hl *= smooth(.6, .85, at(lay['personnage'], (w, h))) * (1 - at(lay['textes'], (w, h)))
    hl = L8(hl).filter(ImageFilter.MinFilter(5)).filter(ImageFilter.MaxFilter(5))
    spots = f32(hl.resize((ww, hh), Image.BILINEAR)) * alpha

    # Dorure : les pixels dorés (jaune-orangé, saturés et clairs) de la goutte des PV (ou du coût) et du bandeau du
    # nom, deux formes séparées relevées sur toutes les cartes du même gabarit ; pas leur intérieur crème.
    gold = smooth(16, 28, hue) * (1 - smooth(50, 60, hue)) * smooth(.32, .5, sat) * smooth(.33, .55, mx)
    # Dans le bandeau, l'intérieur est translucide : sur une carte dorée, il paraît doré lui aussi. Là, seulement les
    # lettres du nom, plus claires que ce qui les entoure (relevées en pleine taille) ; le cadre, lui, est tout doré.
    ff = at(lay['formes'], (w, h))
    inner = f32(L8(ff).filter(ImageFilter.MinFilter(9))) * (np.arange(h)[:, None] / h < .14)
    letters = smooth(.03, .08, flum - f32(L8(flum).filter(ImageFilter.GaussianBlur(5)))) * smooth(.45, .6, flum)
    letters = f32(L8(letters).filter(ImageFilter.MaxFilter(3)))
    keep = 1 - inner * (1 - letters)
    keep = f32(L8(keep).resize((ww, hh), Image.BOX))
    foil = gold * forms * keep * alpha
    # La pastille de la rareté, en bas à droite juste après le numéro (toujours au même endroit) : dorée elle aussi.
    box = smooth(.872, .882, x) * (1 - smooth(.915, .925, x)) * smooth(.932, .938, y) * (1 - smooth(.966, .972, y))
    badge = smooth(12, 22, hue) * (1 - smooth(58, 68, hue)) * smooth(.2, .35, sat) * smooth(.3, .5, mx)
    foil = np.maximum(foil, badge * box * txt * alpha)
    # La dorure est de l'or, pas du holo : pas d'arc-en-ciel par-dessus.
    holo *= 1 - np.clip(foil * 1.6, 0, 1)
    spots *= 1 - np.clip(foil * 1.6, 0, 1)
    out = {'m': blur(alpha_png(holo), .8), 'f': blur(alpha_png(foil), .5), 's': blur(alpha_png(spots), .5)}
    out['l'] = alpha_png(lineart(path))

    if grade == '4':
        # R4, trois calques, @2x, faits par tools/r4.py (gardés dans tools/.cache/calques/). Couleurs à zéro
        # là où le calque est transparent : elles ne se voient pas, et l'image pèse bien moins.
        fs = calques.cached(path)
        a = np.array(Image.open(fs['couche-p']).convert('RGBA'))
        a[a[..., 3] == 0, :3] = 0
        out['p'] = Image.fromarray(a, 'RGBA')
        # Les textes : leur opacité seule (la page y pose l'image de la carte, déjà chargée) : bien plus léger qu'un
        # calque en couleurs, et la même chose à l'œil.
        out['t'] = alpha_png(np.asarray(Image.open(fs['couche-t']).convert('RGBA'))[..., 3] / 255)
        out['b'] = Image.open(fs['couche-b']).convert('RGB')
    return out, small


def lineart(path):
    """R3 / R4 : le contour des formes du décor (0 à 1, taille @2x), un trait fin que la page pose en or ou en argent
    selon la palette de la carte. Sur le décor sans personnage ni texte (R4 : son calque de fond ; R3 : l'illustration
    sans texte, hors du personnage) : bords nets des formes (Canny sur l'image lissée en gardant les bords), sans les
    petits bouts isolés, ni autour des textes, ni sur le sceau, ni contre le bord de la carte."""
    import cv2
    fs = calques.cached(path)
    if grade_of(path) == '4':
        a = np.asarray(Image.open(fs['couche-b']).convert('RGB'))
        keep = np.ones(a.shape[:2], np.float32)
    else:
        a = np.asarray(Image.open(fs['illustration']).convert('RGB'))
        per = np.asarray(Image.open(fs['personnage']).convert('L'), np.float32) / 255
        keep = 1 - np.clip(cv2.dilate(per, np.ones((7, 7), np.uint8)) * 2, 0, 1)
    H, W = a.shape[:2]
    txt = np.asarray(Image.open(fs['textes']).convert('L').resize((W, H)), np.float32) / 255
    keep *= 1 - np.clip(cv2.dilate(txt, np.ones((21, 21), np.uint8)) * 2, 0, 1)
    import r4
    seal = cv2.resize(r4.seal_template(None), (W, H))
    keep *= 1 - np.clip(cv2.dilate(seal, np.ones((9, 9), np.uint8)) * 30, 0, 1)
    b = round(.02 * W)
    keep[:b], keep[-b:], keep[:, :b], keep[:, -b:] = 0, 0, 0, 0
    f = cv2.bilateralFilter(cv2.bilateralFilter(a, 9, 30, 5), 9, 30, 5)
    e = np.maximum(cv2.Canny(f, 40, 90, L2gradient=True),
                   cv2.Canny(cv2.cvtColor(f, cv2.COLOR_RGB2LAB)[..., 0], 30, 70, L2gradient=True)) > 0
    n, lab, st, _ = cv2.connectedComponentsWithStats(e.astype(np.uint8), connectivity=8)
    ok = np.zeros(n, bool)
    ok[1:] = np.maximum(st[1:, 2], st[1:, 3]) >= 14 * W / 688
    lab_f = cv2.cvtColor(f, cv2.COLOR_RGB2LAB).astype(np.float32)
    g2 = sum((cv2.Sobel(lab_f[..., c], cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(lab_f[..., c], cv2.CV_32F, 0, 1) ** 2) * w
             for c, w in ((0, 1), (1, .5), (2, .5)))
    mag = np.sqrt(g2)
    strength = np.clip(mag / max(np.percentile(mag, 93), 1e-6), .35, 1)  # un bord franc, un trait plein
    m = cv2.GaussianBlur(ok[lab].astype(np.float32) * strength, (0, 0), .55) * 1.6
    return np.clip(m, 0, 1) * keep


def make(job):
    path, has_hp, force = job
    if not force and up_to_date(path):
        return 'gardé'
    for kind, img in masks(path, has_hp)[0].items():
        # R4 : le personnage et le fond comme les images ; les masques (brillance, textes : opacité seule), moins.
        img.save(outputs(path)[kind], 'WEBP', quality={'p': 90, 'b': 90}.get(kind, 70), method=6)
    return 'fait'


def outputs(path):
    return {k: path.with_name(f'{path.stem}.{k}.webp') for k in KINDS[grade_of(path)]}


def up_to_date(path):
    if grade_of(path) in '34':
        src = [path] + [f for k, f in calques.cached(path).items() if k != 'fond' or grade_of(path) == '4']
    else:
        if needs_segment(path):
            return False
        src = [path, person_file(path)]
    t = max(f.stat().st_mtime for f in src if f.exists())
    return all(o.exists() and o.stat().st_mtime >= t for o in outputs(path).values())


def card_id(path):
    return path.stem.rsplit('(', 1)[0]


def sources():
    return [p for p in IMG.rglob('*.webp') if p.stem.endswith(GRADES)]


def apercu(names):
    chars = characters()
    out = ROOT / 'tools' / '.cache'
    tiles = []
    for n in names:
        p = IMG / ('GCG' if n.startswith('GCG-') else n.split('-')[0]) / f'{n}.webp'
        if grade_of(p) in '12' and needs_segment(p):
            segment([p])
        if grade_of(p) in '34':
            calques.run([p])
        ms, small = masks(p, card_id(p) in chars)
        base = small.convert('RGB')
        dim = base.point(lambda v: v // 3)
        colors = {'m': 'white', 'f': 'gold', 's': 'magenta', 't': 'lime'}
        tiles.append(base)
        for k, m in ms.items():
            if k in 'pb':
                tiles.append(m.convert('RGB').resize(base.size, Image.LANCZOS))
                continue
            m = m.split()[3].resize(base.size, Image.BILINEAR)
            tiles.append(Image.composite(Image.new('RGB', base.size, colors[k]), dim, m))
    sheet = Image.new('RGB', (sum(t.width for t in tiles), max(t.height for t in tiles)), 'white')
    x = 0
    for t in tiles:
        sheet.paste(t, (x, 0))
        x += t.width
    sheet.save(out / 'apercu-masques.png')
    print(out / 'apercu-masques.png')


def carte(names):
    """Refait une R4 (calques, masques, images de img/), même si rien n'a changé : tools/detourage.py, « Valider »."""
    chars = characters()
    for n in names:
        p = IMG / n.split('-')[0] / f'{n}(4).webp'
        if not p.exists():
            sys.exit(f'{n} : pas de R4')
        calques.run([p], force=True)
        make((p, card_id(p) in chars, True))
        print(p.stem, 'fait')
    palettes()


def palette(path):
    """Teinte dominante (degrés) et chaleur (0 froid à 1 chaud) du fond d'une R3 ou R4 (R4 : son calque .b.webp ;
    R3 : l'illustration sans texte, hors du personnage), pour accorder les contours (personnage, décor) à la carte :
    or sur une carte chaude, argent sur une froide, teinté de sa couleur."""
    if grade_of(path) == '4':
        a = np.asarray(Image.open(path.with_name(f'{path.stem}.b.webp')).convert('RGB').resize((172, 240)), np.float32) / 255
        bg = 1
    else:
        fs = calques.cached(path)
        a = np.asarray(Image.open(fs['illustration']).convert('RGB').resize((172, 240)), np.float32) / 255
        bg = 1 - np.asarray(Image.open(fs['personnage']).convert('L').resize((172, 240)), np.float32) / 255
    mx, mn = a.max(-1), a.min(-1)
    sat = (mx - mn) / np.maximum(mx, 1e-6)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    d = mx - mn + 1e-6
    hue = np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) * 60
    w = sat * mx * (sat > .15) * bg
    t = np.radians(hue)
    h = np.degrees(np.arctan2((w * np.sin(t)).sum(), (w * np.cos(t)).sum())) % 360
    warm = ((hue < 75) | (hue > 330)).astype(np.float32)
    return round(float(h)), round(float((w * warm).sum() / max(w.sum(), 1e-6)), 2)


def palette_perso(path):
    """R4 : teinte (degrés) et saturation (0 à 1) du bord du personnage (son calque .p.webp, une bande le long de son
    contour, sans le trait sombre du dessin), pour que son contour brillant prenne sa couleur."""
    import cv2
    a = np.asarray(Image.open(path.with_name(f'{path.stem}.p.webp')).convert('RGBA').resize((344, 480)), np.float32) / 255
    inner = (a[..., 3] > .9).astype(np.uint8)
    ring = (inner > 0) & (cv2.erode(inner, np.ones((9, 9), np.uint8)) == 0)
    rgb = a[..., :3]
    mx, mn = rgb.max(-1), rgb.min(-1)
    sat = (mx - mn) / np.maximum(mx, 1e-6)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    d = mx - mn + 1e-6
    hue = np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) * 60
    w = ring * (mx > .22) * mx
    t = np.radians(hue)
    ws = w * sat
    h = np.degrees(np.arctan2((ws * np.sin(t)).sum(), (ws * np.cos(t)).sum())) % 360
    return round(float(h)), round(float((w * sat).sum() / max(w.sum(), 1e-6)), 2)


def palettes():
    """js/contours.js : la palette de chaque R3 et R4 (palette()), pour la couleur de ses contours ; R4 : en plus,
    celle du bord de son personnage (palette_perso())."""
    out = {}
    for p in sorted(sources()):
        if grade_of(p) == '4' and p.with_name(f'{p.stem}.b.webp').exists():
            out[p.stem] = palette(p) + palette_perso(p)
        elif grade_of(p) == '3' and calques.cached(p)['illustration'].exists():
            out[p.stem] = palette(p)
    body = ','.join(f'"{k}":[{",".join(map(str, v))}]' for k, v in out.items())
    head = ('// Généré par tools/masques.py : la palette du fond de chaque R3 et R4, [teinte en degrés, chaleur de 0 à 1],',
            '// pour accorder ses contours (personnage, décor) à la carte (or sur une carte chaude, argent sur une froide) ;',
            '// R4 : suivies de la teinte et de la saturation du bord du personnage, que prend son contour.',
            "'use strict';", '', f'const CONTOURS = {{{body}}};', '')
    (ROOT / 'js' / 'contours.js').write_text(chr(10).join(head), encoding='utf-8')
    return out


def dorure():
    """Refait seulement la dorure (.f.webp) des R3 et R4."""
    chars = characters()
    files = [p for p in sources() if grade_of(p) in '34']
    def one(p):
        img = masks(p, card_id(p) in chars)[0]['f']
        for k in range(5):  # sous Windows, un fichier lu au même moment (serveur, antivirus) refuse parfois l'écriture
            try:
                return img.save(outputs(p)['f'], 'WEBP', quality=70, method=6)
            except OSError:
                if k == 4:
                    raise
                import time
                time.sleep(.5)
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(6) as ex:
        list(ex.map(one, files))
    print(len(files), 'dorures refaites')


def main():
    if len(sys.argv) > 1 and sys.argv[1] == '--dorure':
        return dorure()
    if len(sys.argv) > 1 and sys.argv[1] == '--palettes':
        return print(len(palettes()), 'palettes')
    if len(sys.argv) > 2 and sys.argv[1] == '--apercu':
        return apercu(sys.argv[2:])
    if len(sys.argv) > 2 and sys.argv[1] == '--carte':
        return carte(sys.argv[2:])
    chars = characters()
    force = '--refaire' in sys.argv
    files = sources()
    low = [p for p in files if grade_of(p) in '12']
    segment([p for p in low if needs_segment(p) or '--detourer' in sys.argv])
    if force or not FRAME.exists():
        frame(files)
    missing = [p for p in files if grade_of(p) in '34' and not p.with_name(f'{p.stem}@2x.webp').exists()]
    if missing:
        sys.exit(f'{len(missing)} R3 / R4 sans image @2x : lancer tools/agrandir.py avant.')
    calques.run(files, force='--calques' in sys.argv)
    jobs = [(p, card_id(p) in chars, force or (grade_of(p) == '4' and '--r4' in sys.argv)) for p in files]
    with ProcessPoolExecutor() as ex:
        res = list(ex.map(make, jobs, chunksize=8))
    palettes()
    size = sum(p.stat().st_size for p in IMG.rglob('*.[mfspbt].webp'))
    print(f"{res.count('fait')} cartes faites, {res.count('gardé')} gardées, masques et calques : {size / 1e6:.1f} Mo")


if __name__ == '__main__':
    main()
