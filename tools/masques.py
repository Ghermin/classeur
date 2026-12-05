"""Masques de brillance des cartes : où chaque effet se pose sur la vraie carte.

    python tools/masques.py              # tous les masques, à partir des images de img/
    python tools/masques.py --refaire    # les refait tous, même ceux qui sont à jour
    python tools/masques.py --r4         # refait ceux des R4
    python tools/masques.py --brillance  # refait ceux des R3 / R4 (pas leurs calques : dorure, contours, effets…)
    python tools/masques.py --detourer   # refait aussi les détourages des personnages (tools/.cache/personnages/)
    python tools/masques.py --calques    # refait aussi la décomposition des R3 / R4 (tools/calques.py)
    python tools/masques.py --carte GCG01B-C001  # refait une R4 seule (calques et images), même à jour
    python tools/masques.py --dorure     # refait seulement la dorure (.f.webp) des R3 / R4
    python tools/masques.py --palettes   # refait js/contours.js (palette de chaque R3 / R4, holo de chaque R4)
    python tools/masques.py --finitions GCG01B-C001  # refait les masques d'une R4 sans ses calques (finitions de
                                         # tools/detourage.py : sans contour, zones brillantes)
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
- .f.webp (R3 / R4, @2x) : la dorure à chaud du bandeau du nom (son cadre et le nom) et, sur les personnages, de la
  goutte des PV (toute, sauf le contour sombre du chiffre) : deux formes séparées (relevées sur toutes les cartes du
  même gabarit) ; jamais le coût des actions ; et la pastille de la rareté, en bas à droite après le numéro.
- .s.webp (R4, 344 px) : les parties brillantes du personnage, qui prennent un reflet holo : seulement celles
  peintes à la main dans tools/detourage.py (étape « Finitions », tools/.cache/r4-mains/<numéro>.brillant.png) ;
  sinon vide.
- .x.webp (R4 personnages, 344 px) : les effets que le calque du personnage contient sans être lui (eau,
  flammes, vent, glace, éclats, décor au premier plan ; effects) : pas de contour, leur propre holo. R4 : l'étape
  « Finitions » de tools/detourage.py (tools/.cache/r4-mains/<numéro>.sans-contour.png) si elle a été peinte, sinon trouvés
  seuls (modèle anime et densité du lineart sombre).
- .e.webp (R3 / R4, @2x) : le contour du personnage (son bord même, fin) et, bien plus léger, son lineart intérieur
  (bords nets du dessin, comme le contour du décor) ; ni sur les textes ; R4 : ni sur ses effets (.x.webp). R3 : sur
  tout le calque du personnage (les R3 n'ont que ce calque, le contour et son lineart, le holo : ni 3D, ni parties
  brillantes, ni « sans contour »).
- R4, trois calques, @2x, du plus bas au plus haut :
  .b.webp le fond : le décor reconstitué derrière le personnage, l'image ailleurs (glisse un peu à l'opposé) ;
  .p.webp le personnage, sans le texte (rebouché dessous), bord net (glisse un peu avec l'inclinaison) ;
  .t.webp où reposer l'image elle-même, immobile, par-dessus : tous les textes, icônes, numéro, marque, bandeau du
  nom et goutte des PV (opacité seule ; pas le sceau translucide, ôté des R4 : unseal). Au repos, la carte est
  l'image, sans le sceau.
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


def person_clean_file(path):
    """R3 / R4 : le détourage du modèle anime sur l'illustration sans texte (tools/calques.py), pas sur la carte."""
    return PERSONS / f'{path.stem}.sans-texte.png'


def seg_source(path):
    """(image à détourer, fichier du détourage) : R3 / R4, l'illustration sans texte ; sinon la carte."""
    if grade_of(path) in '34':
        return calques.cached(path)['illustration'], person_clean_file(path)
    return path, person_file(path)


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
    src, dst = seg_source(p)
    im = Image.open(src).convert('RGB')
    w0, h0 = im.size
    h, w = (s, int(s * w0 / h0)) if h0 > w0 else (int(s * h0 / w0), s)
    ph, pw = (s - h) // 2, (s - w) // 2
    inp = np.zeros((s, s, 3), np.float32)
    inp[ph:ph + h, pw:pw + w] = np.asarray(im.resize((w, h), Image.BICUBIC), np.float32) / 255
    run = lambda x: _sess.run(None, {'img': np.ascontiguousarray(x.transpose(2, 0, 1)[None])})[0][0, 0]
    m = (run(inp) + run(inp[:, ::-1])[:, ::-1]) / 2  # l'image et son miroir : moins de trous et de bavures
    m = m[ph:ph + h, pw:pw + w]
    Image.fromarray((np.clip(m, 0, 1) * 255).astype(np.uint8)).resize((w0, h0), Image.BICUBIC).save(dst)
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
    src, f = seg_source(p)
    return not f.exists() or f.stat().st_mtime < src.stat().st_mtime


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


KINDS = {'1': ('m',), '2': ('m',), '3': ('m', 'f', 'l', 'e'), '4': ('m', 'f', 's', 'x', 'p', 'b', 't', 'l', 'e')}
FINITIONS = ('sans-contour', 'brillant')  # tools/.cache/r4-mains/<numéro>.<sorte>.png, peints dans tools/detourage.py


def finition_file(path, kind):
    """R4 : tools/.cache/r4-mains/<numéro>.<sorte>.png (tools/detourage.py, première version par tools/finitions.py).
    Les R3 n'ont pas de finitions."""
    return ROOT / 'tools' / '.cache' / 'r4-mains' / f'{card_id(path)}.{kind}.png'


def finition(path, kind, size):
    """R4 : une finition (0 à 1, à la taille donnée), ou None (toujours pour les R1 à R3)."""
    if grade_of(path) != '4':
        return None
    f = finition_file(path, kind)
    if not f.exists():
        return None
    return f32(Image.open(f).convert('L').resize(size, Image.BILINEAR))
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

    # En taille @2x : l'image agrandie (dorure : le nom et le chiffre des PV restent nets) et les calques.
    fa = np.asarray(Image.open(path.with_name(f'{path.stem}@2x.webp')).convert('RGB'), np.float32) / 255
    H2, W2 = fa.shape[:2]
    fmx, fmn = fa.max(-1), fa.min(-1)
    flum = fa @ np.array([.2126, .7152, .0722], np.float32)
    fsat = (fmx - fmn) / np.maximum(fmx, 1e-6)
    fd = fmx - fmn + 1e-6
    fr, fg, fb = fa[..., 0], fa[..., 1], fa[..., 2]
    fhue = np.where(fmx == fr, ((fg - fb) / fd) % 6, np.where(fmx == fg, (fb - fr) / fd + 2, (fr - fg) / fd + 4)) * 60
    Y2 = np.arange(H2)[:, None] / H2
    X2 = np.arange(W2)[None, :] / W2
    half = (ww * 2, hh * 2)  # .s et .x : à la taille de l'image (344 px)
    fx = effects(path, has_hp) if grade == '4' else np.zeros((H2, W2), np.float32)  # R3 : pas d'effets à part

    # Parties brillantes : les reflets du dessin (zones nettement plus claires que leur entourage), les ornements
    # dorés, le métal et les parties claires (argent, blancs) du personnage ; pas la peau, ni le texte, ni ses effets
    # (eau, flammes : ils ont leur propre holo, .x). (Calculées seules mais plus posées : seules comptent celles peintes
    # à la main sur une R4, plus bas ; les R3 n'en ont pas.)
    srgb, sA = subject_layer(path)
    srgb = srgb * sA[..., None] + fa * (1 - sA[..., None])  # (R4 : sous le calque transparent, l'image : pas de faux bord)
    slum = srgb @ np.array([.2126, .7152, .0722], np.float32)
    smx, smn = srgb.max(-1), srgb.min(-1)
    ssat = (smx - smn) / np.maximum(smx, 1e-6)
    sd = smx - smn + 1e-6
    sr, sg, sb = srgb[..., 0], srgb[..., 1], srgb[..., 2]
    shue = np.where(smx == sr, ((sg - sb) / sd) % 6, np.where(smx == sg, (sb - sr) / sd + 2, (sr - sg) / sd + 4)) * 60
    loc = slum - f32(L8(slum).filter(ImageFilter.GaussianBlur(10)))
    if grade == '3' and not has_hp:
        hl = smooth(.05, .12, loc) * smooth(.55, .7, slum) * (1 - smooth(.45, .6, ssat))
        sA = np.ones_like(sA)
    else:
        # Les reflets : de petites formes plus claires que ce qui les entoure (top-hat : ni les grands aplats clairs
        # comme la peau, même très pâle, ni le bord des traits) ; le métal (ornements dorés, argent) brille par ses
        # reflets serrés.
        import cv2
        ell = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        th_s = cv2.morphologyEx(slum, cv2.MORPH_TOPHAT, ell(4))
        th_l = cv2.morphologyEx(slum, cv2.MORPH_TOPHAT, ell(9))
        spec = smooth(.07, .15, th_s) * smooth(.5, .65, slum)
        gold_o = smooth(32, 40, shue) * (1 - smooth(55, 62, shue)) * smooth(.35, .5, ssat) * smooth(.5, .65, smx)
        silver = smooth(.6, .78, slum) * (1 - smooth(.12, .22, ssat))
        hl = np.maximum.reduce([spec, gold_o * smooth(.04, .09, th_l), .8 * silver * smooth(.05, .1, th_l)])
    hl *= f32(L8(smooth(.6, .9, sA)).filter(ImageFilter.MinFilter(7))) * (1 - lay['textes']) * (1 - smooth(.2, .5, fx))
    hl = L8(hl).filter(ImageFilter.MinFilter(7)).filter(ImageFilter.MaxFilter(7))  # des taches, pas des traits fins
    # Sur la page, seules comptent les parties brillantes peintes à la main dans tools/detourage.py (R4 seulement :
    # le reflet du calque du personnage est réservé aux R4) ; celles trouvées seules (hl) ne sont plus posées.
    spots = np.zeros_like(f32(hl.resize(half, Image.BOX)))
    shiny = finition(path, 'brillant', half) if grade == '4' else None
    if shiny is not None:
        spots = smooth(.3, .7, shiny) * smooth(.3, .7, f32(L8(sA).resize(half, Image.BILINEAR)))
    fxs = f32(L8(fx).resize(half, Image.BOX))

    # Dorure, la même sur toutes les cartes (or holo, tools/../css/style.css) : le cadre du bandeau du nom et le nom,
    # la goutte des PV et son chiffre, la pastille de la rareté ; formes relevées sur toutes les cartes du même
    # gabarit (calques.py), en taille @2x pour que les caractères restent nets.
    gold = smooth(16, 28, fhue) * (1 - smooth(50, 60, fhue)) * smooth(.32, .5, fsat) * smooth(.33, .55, fmx)
    forms = lay['formes']
    # Dans le bandeau, l'intérieur est translucide : sur une carte dorée, il paraît doré lui aussi. Là, seulement les
    # lettres du nom : plus claires que ce qui les entoure, ou dorées (sur un intérieur crème) ; le cadre est tout doré.
    inner = f32(L8(forms).filter(ImageFilter.MinFilter(17))) * (Y2 < .14) * (X2 > .2)
    letters = np.maximum(smooth(.03, .08, flum - f32(L8(flum).filter(ImageFilter.GaussianBlur(10)))) * smooth(.45, .6, flum),
                         smooth(36, 42, fhue) * (1 - smooth(55, 62, fhue)) * smooth(.4, .55, fsat) * smooth(.5, .65, fmx))
    letters = f32(L8(letters).filter(ImageFilter.MaxFilter(3)))
    foil = gold * forms * (1 - inner * (1 - letters))
    r3f = path.with_name(f'{card_id(path)}(3).f.webp')
    if grade == '4' and r3f.exists():
        # R4 : son bandeau translucide laisse voir le dessin (or sur une carte dorée comme Zhongli, décor chargé comme
        # le Lawachurl) et les lettres s'y perdent ; la R3, au même nom au même endroit sur un bandeau crème, les a
        # nettes : dans le bandeau, ses lettres à elle.
        l3 = f32(Image.open(r3f).getchannel('A').resize((W2, H2), Image.BILINEAR))
        foil = foil * (1 - inner) + l3 * inner
    if has_hp and grade == '4':
        # R4 : la goutte des PV, en haut à gauche, toute dorée, sauf le contour sombre du chiffre (R3 : son chiffre
        # crème resterait illisible sur l'or ; seuls ses pixels dorés).
        foil = np.maximum(foil, forms * (X2 < .2) * (Y2 < .14) * smooth(.3, .45, flum) * (1 - smooth(.85, .95, flum) * (1 - smooth(.1, .2, fsat))))
    # La pastille de la rareté, en bas à droite juste après le numéro (toujours au même endroit), sans son chiffre.
    box = smooth(.872, .882, X2) * (1 - smooth(.915, .925, X2)) * smooth(.932, .938, Y2) * (1 - smooth(.966, .972, Y2))
    badge = smooth(.12, .25, fsat) * smooth(.4, .55, fmx)
    foil = np.maximum(foil, badge * box * lay['textes'])
    foil = f32(L8(foil).filter(ImageFilter.GaussianBlur(.6)))
    # La dorure est de l'or, pas du holo : pas d'arc-en-ciel par-dessus.
    fsm = f32(L8(foil).resize((ww, hh), Image.BOX))
    holo *= 1 - np.clip(fsm * 1.6, 0, 1)
    spots *= 1 - np.clip(f32(L8(foil).resize(half, Image.BOX)) * 1.6, 0, 1)
    out = {'m': blur(alpha_png(holo), .8), 'f': alpha_png(foil), 's': blur(alpha_png(spots), .6),
           'x': blur(alpha_png(fxs), .8)}
    plain = grade == '3' and not has_hp  # R3 action : le lineart sur toute l'illustration, sujet compris
    out['l'] = alpha_png(lineart(path, plain))
    out['e'] = alpha_png(edges(path, plain))

    if grade == '4':
        # R4, trois calques, @2x, faits par tools/r4.py (gardés dans tools/.cache/calques/). Couleurs à zéro
        # là où le calque est transparent : elles ne se voient pas, et l'image pèse bien moins.
        fs = calques.cached(path)
        if needs_unseal(path):
            unseal([path])
        ns = unsealed_files(path)
        a = np.array(Image.open(ns['p']).convert('RGBA'))
        a[a[..., 3] == 0, :3] = 0
        out['p'] = Image.fromarray(a, 'RGBA')
        # Les textes : leur opacité seule (la page y pose l'image de la carte, déjà chargée) : bien plus léger qu'un
        # calque en couleurs, et la même chose à l'œil.
        # Le sceau translucide « 闪魂 SHINING SOUL » n'est pas du texte : tools/r4.py le retire du fond et le repose
        # avec les textes ; ici il en est ôté (seule l'encre des caractères posés dessus reste) : il disparaît, le
        # décor reconstitué du fond se voit à sa place, et les effets passent dessus comme ailleurs.
        ta = np.asarray(Image.open(fs['couche-t']).convert('RGBA'))[..., 3] / 255
        out['t'] = alpha_png(ta * (1 - seal_of(path, ta.shape)))
        out['b'] = Image.open(ns['b']).convert('RGB')
    return out, small


def seal_of(path, shape, strokes=False):
    """R4 : là où le sceau translucide « 闪魂 SHINING SOUL » est posé (0 à 1, à la taille donnée), sans l'encre plus
    opaque des caractères qui passent dessus ; zéro si la carte ne l'a pas."""
    import cv2
    import r4
    a4 = np.asarray(Image.open(path.with_name(f'{path.stem}@2x.webp')).convert('RGB'), np.float32) / 255
    al = r4.seal_on(a4, r4.seal_template(None))[0]
    if al is None:
        return np.zeros(shape, np.float32)
    al = cv2.resize(al.astype(np.float32), shape[::-1])
    if strokes:  # seulement ses traits nets (à reboucher), à peine grossis
        return (cv2.dilate((al > .06).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0).astype(np.float32)
    # Le sceau : sa forme, un peu grossie ; l'encre des textes posés dessus (calque « textes » de tools/r4.py, sans le
    # sceau ni la marge autour des lignes) reste.
    zone = np.clip(cv2.dilate(al, np.ones((7, 7), np.uint8)) * 20, 0, 1)
    ink = f32(Image.open(calques.cached(path)['textes']).convert('L').resize(shape[::-1], Image.BILINEAR))
    ink = np.clip(cv2.dilate(ink, np.ones((3, 3), np.uint8)) * 2, 0, 1)
    return zone * (1 - ink)


def unsealed_files(path):
    """R4 : le fond et le personnage sans le sceau, gardés dans tools/.cache/calques/ (unseal)."""
    return {k: calques.CACHE / f'{path.stem}.sans-sceau-{k}.png' for k in 'bp'}


def needs_unseal(path):
    fs, out = calques.cached(path), unsealed_files(path)
    t = max(fs[k].stat().st_mtime for k in ('couche-b', 'couche-p', 'couche-t'))
    return any(not f.exists() or f.stat().st_mtime < t for f in out.values())


def unseal(paths):
    """R4 : le sceau translucide « 闪魂 SHINING SOUL » n'est ni du texte ni du décor : tools/r4.py le retire du fond,
    mais il en reste une trace ; ici ses traits (seulement eux) sont rebouchés par LaMa sur le fond. Le personnage
    n'est pas touché (une étoile, une note posée sur le sceau perdraient de la matière). Une carte sans sceau garde
    ses calques. Les uns après les autres (LaMa, ~200 Mo, une fois)."""
    import r4
    for i, path in enumerate(paths, 1):
        fs, out = calques.cached(path), unsealed_files(path)
        b = np.asarray(Image.open(fs['couche-b']).convert('RGB'), np.float32) / 255
        P = np.asarray(Image.open(fs['couche-p']).convert('RGBA'), np.float32) / 255
        zone = seal_of(path, b.shape[:2], strokes=True) > .5
        if zone.any():
            b = r4.inpaint(b, zone)
        Image.fromarray((b * 255 + .5).astype(np.uint8)).save(out['b'])
        Image.fromarray((P * 255 + .5).astype(np.uint8), 'RGBA').save(out['p'])
        print(f'\rsceau retiré {i}/{len(paths)}', end='', flush=True)
    print()


def sharp_lines(rgb, valid, min_len, keep_score, by_length=False):
    """Les traits nets d'un dessin (0 à 1, même taille) : bords francs et nets (Canny sur l'image lissée en gardant
    les bords), là où valid ; pas les dégradés doux (un bord qui reste aussi fort une fois l'image floutée n'est pas
    net), ni les petits bouts isolés (min_len pixels au moins), ni les morceaux trop faibles (keep_score : force
    moyenne, 0 à 1, du morceau). Un trait doux, plus clair là où le bord est moins franc. by_length : chaque trait
    d'autant plus marqué qu'il est long (les grands traits du dessin d'abord, les petits à peine)."""
    import cv2
    f = cv2.bilateralFilter(cv2.bilateralFilter(rgb, 9, 30, 5), 9, 30, 5)
    lab_f = cv2.cvtColor(f, cv2.COLOR_RGB2LAB).astype(np.float32)
    def grad(img):
        return np.sqrt(sum((cv2.Sobel(img[..., c], cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(img[..., c], cv2.CV_32F, 0, 1) ** 2) * w
                           for c, w in ((0, 1), (1, .5), (2, .5))))
    fine = grad(lab_f)
    coarse = cv2.dilate(grad(cv2.GaussianBlur(lab_f, (0, 0), 3)), np.ones((5, 5), np.uint8))
    sharp = smooth(1.5, 2.4, fine / (coarse + 1e-3))  # net : bien plus fort qu'une fois flouté
    e = np.maximum(cv2.Canny(f, 70, 150, L2gradient=True),
                   cv2.Canny(cv2.cvtColor(f, cv2.COLOR_RGB2LAB)[..., 0], 55, 120, L2gradient=True)) > 0
    e &= valid
    ref = max(np.percentile(fine[valid], 95) if valid.any() else 1, 1e-6)
    force = np.clip(fine / ref, 0, 1) * sharp
    n, lab, st, _ = cv2.connectedComponentsWithStats(e.astype(np.uint8), connectivity=8)
    if n < 2:
        return np.zeros(valid.shape, np.float32)
    score = np.bincount(lab.ravel(), force.ravel(), n) / np.maximum(st[:, 4], 1)
    ok = (np.maximum(st[:, 2], st[:, 3]) >= min_len) & (score >= keep_score)
    ok[0] = False
    m = ok[lab].astype(np.float32) * np.clip(force * 1.4, .5, 1)
    if by_length:
        size = np.maximum(st[:, 2], st[:, 3]).astype(np.float32)
        m *= (.45 + .55 * smooth(min_len, 4 * min_len, size))[lab]
    return np.clip(cv2.GaussianBlur(m, (0, 0), .75) * 1.35, 0, 1)


def lineart(path, plain=False):
    """R3 / R4 : le contour des formes du décor (0 à 1, taille @2x), un trait fin et discret que la page pose en or ou
    en argent selon la palette de la carte, seulement sur les traits nets du dessin (sharp_lines) : pas de trait dans le
    vide sur un dégradé. Sur le décor sans personnage ni texte (R4 : son calque de fond, hors de là où il est rebouché
    derrière le personnage ; R3 : l'illustration sans texte, hors du personnage), ni autour des textes, ni sur le sceau,
    ni contre le bord de la carte. plain (R3 qui ne sont pas des personnages) : sur toute l'illustration sans texte,
    sujet compris."""
    import cv2
    fs = calques.cached(path)
    if grade_of(path) == '4':
        ns = unsealed_files(path)  # le fond sans le sceau (pas de faux traits sur ses lettres)
        a = np.asarray(Image.open(ns['b'] if ns['b'].exists() else fs['couche-b']).convert('RGB'))
        per = np.asarray(Image.open(fs['couche-p']).convert('RGBA'))[..., 3].astype(np.float32) / 255
        keep = 1 - np.clip(cv2.dilate(per, np.ones((9, 9), np.uint8)) * 3, 0, 1)  # derrière lui, le décor est inventé
    else:
        a = np.asarray(Image.open(fs['illustration']).convert('RGB'))
        per = np.asarray(Image.open(fs['personnage']).convert('L'), np.float32) / 255
        keep = np.ones(per.shape, np.float32) if plain else 1 - np.clip(cv2.dilate(per, np.ones((7, 7), np.uint8)) * 2, 0, 1)
    H, W = a.shape[:2]
    txt = np.asarray(Image.open(fs['textes']).convert('L').resize((W, H)), np.float32) / 255
    keep *= 1 - np.clip(cv2.dilate(txt, np.ones((21, 21), np.uint8)) * 2, 0, 1)
    import r4
    if grade_of(path) == '3':  # (R4 : le sceau est retiré du fond)
        seal = cv2.resize(r4.seal_template(None), (W, H))
        keep *= 1 - np.clip(cv2.dilate(seal, np.ones((9, 9), np.uint8)) * 30, 0, 1)
    b = round(.02 * W)
    keep[:b], keep[-b:], keep[:, :b], keep[:, -b:] = 0, 0, 0, 0
    # (les plus longs traits du décor marqués, les petits plus discrets : by_length)
    return sharp_lines(a, keep > .5, 22 * W / 688, .45, by_length=True) * keep


def subject_layer(path):
    """R3 / R4 : le calque du personnage, (couleurs 0 à 1, opacité 0 à 1), taille @2x. R4 : son calque .p ; R3 :
    l'illustration sans texte et son détourage."""
    fs = calques.cached(path)
    if grade_of(path) == '4':
        ns = unsealed_files(path)
        p = np.asarray(Image.open(ns['p'] if ns['p'].exists() else fs['couche-p']).convert('RGBA'), np.float32) / 255
        return p[..., :3], p[..., 3]
    rgb = np.asarray(Image.open(fs['illustration']).convert('RGB'), np.float32) / 255
    A = smooth(.3, .7, f32(Image.open(fs['personnage']).convert('L').resize(rgb.shape[1::-1], Image.BILINEAR)))
    return rgb, A


_fx = {}


def effects(path, has_hp):
    """R4 personnages : ce que le calque du personnage contient et qui n'est pas lui (0 à 1, taille @2x) : eau,
    flammes, vent, glace, éclats, décor au premier plan. Ni contour ni lineart dessus ; ils ont leur propre holo
    (.x.webp). (Les R3 n'en ont pas : leur contour couvre tout le calque du personnage.) La finition « sans contour »
    (tools/.cache/r4-mains/, reprise dans tools/detourage.py ; première version par tools/finitions.py), si elle existe, fait foi ; sinon, trouvés seuls : là où le modèle anime (isnetis, sur l'illustration sans texte : tools/.cache/personnages/<…>.sans-texte.png) ne voit
    pas de personnage, et où le dessin n'a pas les traits sombres et serrés d'un personnage dessiné (un effet est
    peint en dégradés et en traits clairs : son lineart sombre est rare)."""
    import cv2
    hand = finition_file(path, 'sans-contour')
    key = (str(path), hand.stat().st_mtime if hand.exists() else 0, calques.cached(path)['couche-p' if grade_of(path) == '4' else 'personnage'].stat().st_mtime)
    if key in _fx:
        return _fx[key]
    rgb, A = subject_layer(path)
    H, W = A.shape
    no = finition(path, 'sans-contour', (W, H))
    if no is not None:
        fx = no * A
    elif not has_hp:
        fx = np.zeros_like(A)
    else:
        if needs_segment(path):
            segment([path])
        isn = f32(Image.open(person_clean_file(path)).convert('L').resize((W, H), Image.BILINEAR))
        lum = rgb @ np.array([.2126, .7152, .0722], np.float32)
        solid = (A > .5).astype(np.float32)
        # Le lineart sombre : des traits fins plus sombres que ce qui les entoure (black-hat), et leur densité.
        bh = cv2.morphologyEx(lum, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        lines = (bh > .12).astype(np.float32) * solid
        dens = cv2.GaussianBlur(lines, (0, 0), 16) / np.maximum(cv2.GaussianBlur(solid, (0, 0), 16), .05)
        drawn = np.clip(dens / .12, 0, 1)
        # Un effet est lumineux, ou coloré et clair (flammes, eau) : pas une fourrure grise ni une étoffe sombre (une
        # jupe rose foncé, unie, n'est pas un effet).
        mx = rgb.max(-1)
        sat = (mx - rgb.min(-1)) / np.maximum(mx, 1e-6)
        vivid = np.maximum(smooth(.38, .52, lum), smooth(.4, .55, sat) * smooth(.68, .82, mx))
        fx = A * smooth(.35, .65, 1 - np.maximum(isn, drawn)) * cv2.GaussianBlur(vivid, (0, 0), 4)
        # Sans les petits bouts : seulement des morceaux d'au moins 0,15 % de la carte.
        n, lab, st, _ = cv2.connectedComponentsWithStats((fx > .5).astype(np.uint8), connectivity=8)
        ok = st[:, 4] >= .0015 * W * H
        ok[0] = False
        keep = cv2.dilate(ok[lab].astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)
        fx = np.minimum(fx, cv2.GaussianBlur(keep, (0, 0), 1.5)) * A
    txt = f32(Image.open(calques.cached(path)['textes']).convert('L').resize((W, H)))
    fx = np.clip(fx, 0, 1) * (1 - txt)
    _fx[key] = fx
    return fx


INNER = .32  # opacité du lineart intérieur du personnage (ses plus longs traits), bien plus discret que son contour (1)


def edges(path, plain=False):
    """R3 / R4 : le contour brillant du personnage (0 à 1, taille @2x) : son bord même, fin et adouci (le calque du
    personnage moins lui-même rétréci d'un pixel, flouté), et son lineart intérieur, rare et discret (INNER : ses traits
    les plus nets et les plus longs, loin de son bord, d'autant plus marqués qu'ils sont longs : sharp_lines). Ni sur les textes ; R4 : ni là où l'étape
    « Finitions » de tools/detourage.py dit « sans contour » (flammes, eau, décor au premier plan)."""
    import cv2
    fs = calques.cached(path)
    rgb, A = subject_layer(path)
    rgb = np.ascontiguousarray((rgb * 255 + .5).astype(np.uint8))
    H, W = A.shape
    disk = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    # Le bord : la pente du calque adouci (flou de 1,1 px) : un trait fin et lisse, sans escaliers même là où le
    # détourage est crénelé.
    As = cv2.GaussianBlur(A, (0, 0), 1.1)
    outer = np.clip(np.hypot(*np.gradient(As)) / .3, 0, 1) ** 1.2
    # Le dessin à l'intérieur : seulement ses traits les plus nets et les plus longs, loin du bord.
    valid = cv2.erode((A > .9).astype(np.uint8), disk(max(3, round(.006 * W)))) > 0
    inner = np.zeros_like(A) if plain else sharp_lines(rgb, valid, 40 * W / 688, .6, by_length=True) * INNER
    m = np.maximum(outer, inner)
    # Ni sur les lettres (et leur liseré) : seulement elles, sans marge, pour que le contour d'un personnage qui passe
    # sous le texte se voie entre les lettres.
    txt = np.asarray(Image.open(fs['textes']).convert('L').resize((W, H)), np.float32) / 255
    m *= 1 - np.clip(txt * 2, 0, 1)
    # R4 : ni sur les effets (eau, flammes…) que le calque du personnage contient : ils ont leur propre holo. R3 : sur
    # tout le calque du personnage.
    if grade_of(path) == '4':
        fx = effects(path, not plain)
        m *= 1 - smooth(.25, .55, cv2.dilate(fx, disk(3)))
    return m


def make(job):
    path, has_hp, force = job
    if not force and up_to_date(path):
        return 'gardé'
    import os
    for kind, img in masks(path, has_hp)[0].items():
        # R4 : le personnage et le fond comme les images ; les masques (brillance, textes : opacité seule), moins.
        # Écrit à côté puis mis en place : un calcul interrompu ne laisse pas de fichier vide.
        out = outputs(path)[kind]
        tmp = out.with_name(out.name + '.tmp')
        img.save(tmp, 'WEBP', quality={'p': 90, 'b': 90}.get(kind, 70), method=6)
        os.replace(tmp, out)
    return 'fait'


def outputs(path):
    return {k: path.with_name(f'{path.stem}.{k}.webp') for k in KINDS[grade_of(path)]}


def up_to_date(path):
    if grade_of(path) in '34':
        src = [path] + [f for k, f in calques.cached(path).items() if k != 'fond' or grade_of(path) == '4']
        src += [finition_file(path, k) for k in FINITIONS] if grade_of(path) == '4' else []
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
        colors = {'m': 'white', 'f': 'gold', 's': 'magenta', 'x': 'deepskyblue', 't': 'lime', 'l': 'cyan', 'e': 'orange'}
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
    """Refait une R4 (« <numéro> ») ou une R3 (« <numéro>(3) ») : calques, masques, images de img/, même si rien n'a
    changé : tools/detourage.py, « Valider »."""
    chars = characters()
    for n in names:
        p = IMG / n.split('-')[0] / f'{n if n.endswith("(3)") else n + "(4)"}.webp'
        if not p.exists():
            sys.exit(f'{n} : pas de {"R3" if n.endswith("(3)") else "R4"}')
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


def palette_fx(path):
    """R4 : teinte (degrés) et saturation (0 à 1) des effets du calque du personnage (.x.webp : flammes, eau,
    cristaux…), mesurées sur l'image, pour que leur holo prenne leur couleur, mêlée à celle de l'élément de la carte.
    Sans effets : [-1, 0]."""
    rgb = np.asarray(Image.open(path).convert('RGB'), np.float32) / 255
    m = np.asarray(Image.open(path.with_name(f'{path.stem}.x.webp')).convert('RGBA').getchannel('A').resize(
        (rgb.shape[1], rgb.shape[0]), Image.BILINEAR), np.float32) / 255
    mx, mn = rgb.max(-1), rgb.min(-1)
    sat = (mx - mn) / np.maximum(mx, 1e-6)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    d = mx - mn + 1e-6
    hue = np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) * 60
    w = m * (m > .3) * mx
    if w.sum() < 30:
        return -1, 0
    ws = w * sat
    t = np.radians(hue)
    h = np.degrees(np.arctan2((ws * np.sin(t)).sum(), (ws * np.cos(t)).sum())) % 360
    return round(float(h)), round(float(ws.sum() / w.sum()), 2)


def holo_design(path):
    """La forme du holo d'une carte (le holo du fond, .prism et .iris), la même en R3 et en R4, tirée du dessin de son
    décor : celui de sa R4 (calque .b.webp) si elle en a une, sinon celui de sa R3 (illustration sans texte, hors du
    sujet) ; jamais la même sur deux cartes : [forme, angle, centre x, centre y (en %), pas (en %), reflets par pas].
    Forme : « l » des bandes droites le long des lignes dominantes du décor (rayons de lumière, pluie, traits
    obliques) ; « r » des anneaux autour du point dont les formes du décor font le tour (halo, lune, tourbillon) ;
    « c » des rayons partant du point où les lignes du décor convergent (éclat, rayons) ; celle qui suit le mieux
    les bords du décor (orientation de ses gradients). Le pas suit la densité du dessin (fin sur un décor chargé),
    deux reflets par pas sur un décor très structuré, un seul sinon."""
    import cv2
    r4p = path.with_name(f'{card_id(path)}(4).webp')
    if r4p.with_name(f'{r4p.stem}.b.webp').exists():
        g = np.asarray(Image.open(r4p.with_name(f'{r4p.stem}.b.webp')).convert('L').resize((172, 240), Image.BILINEAR), np.float32) / 255
        out = np.zeros((240, 172), bool)
    else:
        fs = calques.cached(path)
        g = np.asarray(Image.open(fs['illustration']).convert('L').resize((172, 240), Image.BILINEAR), np.float32) / 255
        per = np.asarray(Image.open(fs['personnage']).convert('L').resize((172, 240), Image.BILINEAR), np.float32) / 255
        out = cv2.dilate((per > .3).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    g = cv2.GaussianBlur(g, (0, 0), 1.5)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    mag = np.hypot(gx, gy)
    b = 6  # sans le bord de la carte
    sel = np.zeros_like(mag, bool)
    sel[b:-b, b:-b] = True
    sel &= ~out
    sel &= mag > np.percentile(mag[sel], 70)
    w, gx, gy, mag = mag[sel], gx[sel], gy[sel], mag[sel]
    Y, X = np.nonzero(sel)
    j11, j22, j12 = (w * gx * gx / mag ** 2).sum(), (w * gy * gy / mag ** 2).sum(), (w * gx * gy / mag ** 2).sum()
    lin = float(np.hypot(j11 - j22, 2 * j12) / (j11 + j22))
    phi = .5 * np.degrees(np.arctan2(2 * j12, j11 - j22))  # direction des gradients : les bandes leur sont perpendiculaires
    best = {'r': (-1, 0, 0), 'c': (-1, 0, 0)}
    for cx in np.linspace(-.1, 1.1, 25):
        for cy in np.linspace(-.1, 1.1, 25):
            rx, ry = X - cx * 172, Y - cy * 240
            c2 = (gx * rx + gy * ry) ** 2 / (mag ** 2 * (rx ** 2 + ry ** 2) + 1e-6)
            s = float((w * c2).sum() / w.sum())
            for k, v in (('r', 2 * s - 1), ('c', 1 - 2 * s)):
                if v > best[k][0]:
                    best[k] = (v, cx, cy)
    shape, score = 'l', lin
    for k in 'rc':
        if best[k][0] > score + .06:
            shape, score = k, best[k][0]
    dense = float((np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)) > .35).mean())
    period = float(np.clip(30 - 90 * dense, 13, 30))
    if shape == 'l':
        angle, cx, cy = (phi + 90) % 180, 50, 50
    else:
        _, cx, cy = best[shape]
        dx, dy = 50 - cx * 100, 50 - cy * 100  # rayons : départ vers le milieu de la carte
        angle, cx, cy = float(np.degrees(np.arctan2(dx, -dy)) % 360), cx * 100, cy * 100
    return [shape, round(angle), round(cx), round(cy), round(period, 1), 2 if score > .35 else 1]


# Holo du fond posé à la main, quand le dessin a un point de fuite évident que holo_design rate : {numéro: [forme,
# centre x, centre y]} (en %, centre des anneaux ou départ des rayons).
HOLO_FIXES = {
    'GCG01B-C009': ['r', 59, 21],  # Kujou Sara : anneaux autour de la lune, derrière sa tête
}


def palettes():
    """js/contours.js : la palette de chaque R3 et R4 (palette()), pour la couleur de ses contours ; R4 : en plus,
    celle du bord de son personnage (palette_perso()), celle de ses effets (palette_fx()), et la forme de son holo (holo_design(), jamais la même)."""
    out, holos = {}, {}
    for p in sorted(sources()):
        if grade_of(p) == '4' and p.with_name(f'{p.stem}.b.webp').exists():
            out[p.stem] = palette(p) + palette_perso(p) + palette_fx(p)
            holos[card_id(p)] = holo_design(p)
        elif grade_of(p) == '3' and calques.cached(p)['illustration'].exists():
            out[p.stem] = palette(p)
            holos.setdefault(card_id(p), holo_design(p))
    for k, (shape, cx, cy) in HOLO_FIXES.items():
        if k in holos:
            holos[k][0], holos[k][2], holos[k][3] = shape, cx, cy
    # Deux cartes n'ont jamais le même holo : à forme, angle et centre égaux, le pas change.
    # (le pas d'abord, de 13 à 30 % ; s'ils sont tous pris, l'angle tourne de 7°)
    seen = set()
    key = lambda h: (h[0], h[1] // 6, h[2] // 8, h[3] // 8, round(h[4]))
    for k in sorted(holos):
        h = holos[k]
        tries = 0
        while key(h) in seen:
            tries += 1
            h[4] = round(13 + (h[4] - 13 + 1.3) % 17, 1)
            if tries % 14 == 0:
                h[1] = (h[1] + 7) % (180 if h[0] == 'l' else 360)
        seen.add(key(h))
    body = ','.join(f'"{k}":[{",".join(map(str, v))}]' for k, v in out.items())
    hbody = ','.join(f'"{k}":{json.dumps(v)}' for k, v in holos.items())
    head = ('// Généré par tools/masques.py : la palette du fond de chaque R3 et R4, [teinte en degrés, chaleur de 0 à 1],',
            '// pour accorder ses contours (personnage, décor) à la carte (or sur une carte chaude, argent sur une froide) ;',
            '// R4 : suivies de la teinte et de la saturation du bord du personnage, que prend son contour, puis de celles',
            '// de ses effets (flammes, eau…), que prend leur holo (-1 : sans effets).',
            "'use strict';", '', f'const CONTOURS = {{{body}}};', '',
            '// R3 et R4 : la forme du holo du fond, par carte (la même en R3 et en R4), tirée du dessin du décor',
            '// (holo_design) : [forme (l bandes, r anneaux, c rayons), angle en degrés, centre x et y en %, pas en %,',
            '// reflets par pas]. Jamais deux fois la même.',
            f'const HOLOS = {{{hbody}}};', '')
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
    with ThreadPoolExecutor(6) as ex:  # les R3 d'abord : les R4 reprennent les lettres du nom de leur R3
        list(ex.map(one, [p for p in files if grade_of(p) == '3']))
        list(ex.map(one, [p for p in files if grade_of(p) == '4']))
    print(len(files), 'dorures refaites')


def contours(names=(), kind='e'):
    """Refait seulement le contour du personnage et son lineart intérieur (.e.webp, kind 'e') ou le contour du décor
    (.l.webp, kind 'l') des R3 et R4 (ou des cartes données, « <numéro>(<rareté>) »)."""
    files = [p for p in sources() if grade_of(p) in '34' and (not names or p.stem in names)]
    def one(p):
        out = outputs(p)[kind]
        plain = grade_of(p) == '3' and card_id(p) not in chars
        img = alpha_png((edges if kind == 'e' else lineart)(p, plain))
        tmp = out.with_name(out.name + '.tmp')
        img.save(tmp, 'WEBP', quality=70, method=6)
        import os
        for k in range(5):  # sous Windows, un fichier lu au même moment refuse parfois l'écriture
            try:
                return os.replace(tmp, out)
            except OSError:
                if k == 4:
                    raise
                import time
                time.sleep(.5)
    chars = characters()
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(6) as ex:
        list(ex.map(one, files))
    print(len(files), 'contours refaits' if kind == 'e' else 'contours du décor refaits')


def finitions(names):
    """Refait les masques d'une R4 sans refaire ses calques : tools/detourage.py, « Valider les finitions »."""
    chars = characters()
    for n in names:
        p = IMG / n.split('-')[0] / f'{n}(4).webp'
        if not p.exists():
            sys.exit(f'{n} : pas de R4')
        make((p, card_id(p) in chars, True))
        print(p.stem, 'fait')


def main():
    if len(sys.argv) > 2 and sys.argv[1] == '--finitions':
        return finitions(sys.argv[2:])
    if len(sys.argv) > 1 and sys.argv[1] == '--contours':
        return contours(sys.argv[2:])
    if len(sys.argv) > 1 and sys.argv[1] == '--lignes':
        return contours(sys.argv[2:], 'l')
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
    segment([p for p in files if grade_of(p) in '34' and needs_segment(p)])  # le modèle anime sur l'illustration sans texte
    unseal([p for p in files if grade_of(p) == '4' and needs_unseal(p)])  # le sceau ôté des calques des R4
    jobs = [(p, card_id(p) in chars, force or (grade_of(p) == '4' and '--r4' in sys.argv)
             or (grade_of(p) in '34' and '--brillance' in sys.argv)) for p in files]
    with ProcessPoolExecutor() as ex:
        res = list(ex.map(make, jobs, chunksize=8))
    palettes()
    size = sum(p.stat().st_size for p in IMG.rglob('*.[mfspxbtle].webp'))
    print(f"{res.count('fait')} cartes faites, {res.count('gardé')} gardées, masques et calques : {size / 1e6:.1f} Mo")


if __name__ == '__main__':
    main()
