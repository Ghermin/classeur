"""Masques de brillance des cartes : où chaque effet se pose sur la vraie carte.

    python tools/masques.py              # tous les masques, à partir des images de img/
    python tools/masques.py --refaire    # les refait tous, même ceux qui sont à jour
    python tools/masques.py --r4         # refait ceux des R4
    python tools/masques.py --detourer   # refait aussi les détourages des personnages (tools/.cache/personnages/)
    python tools/masques.py --apercu A B # écrit un aperçu (image puis chaque masque) des cartes A, B… dans tools/.cache/
                                         # (A = numéro et rareté, ex. GCG01B-C003(4))

Calé sur des photos de vraies cartes. Le personnage est détouré par un modèle de segmentation anime (isnetis.onnx,
projet skytnt/anime-seg sur Hugging Face, ~170 Mo, lu par onnxruntime), à mettre dans tools/.cache/modele/ ; il
tourne sur plusieurs processus, chaque carte passe aussi en miroir (moyenne des deux, plus fiable), et les détourages
sont gardés dans tools/.cache/personnages/ (refaits seulement si l'image change). Le personnage continue sous le
cadre du texte : le détourage le suit aussi là, et aucun effet de texture ne s'y pose.
- .m.webp (R1 à R4) : où se pose le holo, toujours hors du personnage. R3 / R4 : le fond est métallisé, seuls ses
  blancs francs restent un peu mats ; le texte du bas l'est en partie.
- .f.webp (R3 / R4) : la dorure à chaud du cadre et du nom du bandeau et, sur les personnages, de la goutte des PV
  (pixels dorés de ces zones ; les cartes action n'ont pas de PV, le coût reste mat).
- .s.webp (R3 / R4) : les points brillants du personnage, sur les reflets de ses parties claires et métallisées
  (armure, plis clairs des vêtements), pas la peau ni les zones sombres.
- .p.webp (R4) : ce qui ressort de la carte (le personnage, y compris sous le texte, sans les caractères ni leur
  liseré ; bandeau du nom et goutte des PV, formes nettes et séparées, relevées sur toutes les R4), en pleine taille :
  l'appli le décale très légèrement quand on incline la carte (parallaxe).
- .b.webp (R4) : le fond sous ce qui ressort, en couleurs : à la place du personnage, du bandeau et de la goutte,
  les couleurs d'alentour (remplissage par pyramide). Posé entre l'image et la copie qui glisse : quand elle se
  décale, c'est ce fond qui apparaît, pas un second contour. Ni le décor autour ni les caractères du texte n'y sont
  (l'image d'origine reste visible là, nette).
- .t.webp (R4) : les caractères du texte et leur liseré, pour poser le texte par-dessus la copie qui glisse.
- img/cadre-2.webp : le trait doré du cadre des R2 et les étoiles des coins, commun à toutes les R2 (relevé sur la
  moyenne des contours de toutes les R2).
Le texte des R4 est repéré par un détecteur de texte (PP-OCRv4 det, ch_PP-OCRv4_det_infer.onnx du dépôt SWHL/RapidOCR
sur Hugging Face, ~4,7 Mo), à mettre dans tools/.cache/texte/ : la copie qui glisse continue sous le texte, sauf les
caractères et leur liseré, qui restent posés dessus.
Masques blancs avec l'effet dans le canal alpha (lu par mask-image). Demande Pillow, numpy et onnxruntime.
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


def templates(files, chars):
    """Forme du bandeau du nom et de la goutte des PV, commune à toutes les cartes d'un même gabarit
    (personnage / action, Lv3 / Lv4) : les pixels du haut de la carte qui ne changent pas d'une carte à l'autre.
    Le fond de l'illustration, lui, change : il reste hors du gabarit même s'il est jaune ou doré."""
    groups = {}
    for p in files:
        if grade_of(p) not in '34':
            continue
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


def badges(files, chars):
    """R4 : forme nette de la goutte des PV et du bandeau du nom, en pleine taille. Ce sont les pixels du haut de la
    carte qui ne changent pas d'une R4 personnage à l'autre (contour doré, fond de la goutte), dont on bouche
    l'intérieur (chiffre, nom). Les deux formes restent séparées ; les icônes de droite n'en font pas partie."""
    ps = [p for p in files if grade_of(p) == '4' and card_id(p) in chars]
    if not ps:
        return None
    from PIL import ImageDraw
    W, H = Image.open(ps[0]).size
    top = int(H * .2)
    stack = np.stack([np.asarray(Image.open(p).convert('RGB').resize((W, H), Image.BILINEAR), np.float32)[:top] / 255 for p in ps])
    a = ((stack.std(0).mean(-1) < .08) * 255).astype(np.uint8)

    def clear(a):
        a[:, int(W * .82):] = 0
        a[:5] = 0
        a[:, :5] = 0
        a[-3:] = 0
        return a
    a = clear(np.array(Image.fromarray(clear(a)).filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.MinFilter(3))))
    pad = Image.fromarray(np.pad(a, 1)).copy()
    ImageDraw.floodfill(pad, (0, 0), 128)  # le dehors ; tout le reste (y compris les trous) est la forme
    shape = ((np.array(pad)[1:-1, 1:-1] != 128) * 255).astype(np.uint8)
    shape = Image.fromarray(shape).filter(ImageFilter.MinFilter(3)).filter(ImageFilter.MaxFilter(3))
    full = Image.new('L', (W, H))
    full.paste(shape, (0, 0))
    return full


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


KINDS = {'1': ('m',), '2': ('m',), '3': ('m', 'f', 's'), '4': ('m', 'f', 's', 'p', 'b', 't')}
TEXT_TOP = .655  # haut du cadre du texte (fraction de la hauteur)


def grade_of(path):
    return path.stem[-2]


def dilate(img, px):
    """Grossit une forme (image L) de px pixels de chaque côté."""
    return img.filter(ImageFilter.MaxFilter(2 * px + 1))


def fill(rgb, known):
    """Remplit les pixels inconnus (known = 0) avec les couleurs d'alentour : pyramide (push-pull), chaque niveau
    moyenne les pixels connus, puis on redescend en comblant les trous avec le niveau plus grossier, adouci."""
    if min(known.shape) <= 2:
        w = known.sum()
        return np.broadcast_to((rgb * known[..., None]).sum((0, 1)) / max(w, 1e-6), rgb.shape).copy()
    h, w = known.shape
    H, W = h + h % 2, w + w % 2
    pr = np.pad(rgb * known[..., None], ((0, H - h), (0, W - w), (0, 0)))
    pk = np.pad(known, ((0, H - h), (0, W - w)))
    sk = pk.reshape(H // 2, 2, W // 2, 2).sum((1, 3))
    sr = pr.reshape(H // 2, 2, W // 2, 2, 3).sum((1, 3))
    small = fill(sr / np.maximum(sk, 1e-6)[..., None], np.minimum(sk, 1))
    up = np.asarray(Image.fromarray(np.clip(small * 255, 0, 255).astype(np.uint8)).resize((w, h), Image.BILINEAR), np.float32) / 255
    k = known[..., None]
    return rgb * k + up * (1 - k)


def masks(path, has_hp, tpl=None, badge=None):
    """Masques d'une carte, {sorte: image}, et l'image réduite (pour l'aperçu)."""
    grade = grade_of(path)
    grade4 = grade == '4'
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
    per = person(path, (ww, hh))
    text = 1 - .6 * smooth(.66, .72, y) * (1 - smooth(.95, .98, y))  # texte du bas : en grande partie mat
    blur = lambda img, rr: img.filter(ImageFilter.GaussianBlur(rr))

    if grade in '12':
        # R1 / R2 : le reflet ou le grain couvre toute la carte, sauf le personnage.
        return {'m': blur(alpha_png((1 - per) * (text if grade == '2' else 1) * alpha), .8)}, small

    # R3 / R4 : le fond est métallisé (seuls les blancs francs restent un peu mats), le personnage est mat.
    matte = smooth(.82, .97, lum) * (1 - smooth(.12, .35, sat))
    holo = np.maximum(1 - matte, .55) * (1 - per) * text * alpha

    # Points brillants du personnage : les reflets du dessin sur ses parties claires et métallisées (zones nettement
    # plus claires que leur entourage, assez larges : pas le bord clair des traits), pas la peau ni les blancs purs
    # (plus clairs), ni les zones très colorées. En pleine taille, au-dessus du cadre du texte seulement.
    fa = np.asarray(im.convert('RGB'), np.float32) / 255
    flum = fa @ np.array([.2126, .7152, .0722], np.float32)
    fsat = (fa.max(-1) - fa.min(-1)) / np.maximum(fa.max(-1), 1e-6)
    L = Image.fromarray((flum * 255).astype(np.uint8))
    loc = flum - np.asarray(L.filter(ImageFilter.GaussianBlur(6)), np.float32) / 255
    hl = smooth(.05, .12, loc) * smooth(.5, .62, flum) * (1 - smooth(.83, .9, flum)) * (1 - smooth(.3, .45, fsat))
    yf = np.arange(h)[:, None] / h
    hl *= smooth(.6, .85, person(path, (w, h))) * (1 - smooth(TEXT_TOP - .02, TEXT_TOP, yf))
    hl = Image.fromarray((np.clip(hl, 0, 1) * 255).astype(np.uint8)).filter(ImageFilter.MinFilter(5)).filter(ImageFilter.MaxFilter(5))
    spots = np.asarray(hl.resize((ww, hh), Image.BILINEAR), np.float32) / 255 * alpha

    # Dorure : pixels dorés (jaune-orangé, assez saturés et clairs) du bandeau du nom et de la goutte des PV.
    # (Lv4 : le bandeau est translucide, l'illustration se voit au travers ; il faut un or plus franc.)
    s0, s1 = (.32, .5) if grade4 else (.2, .38)
    gold = smooth(16, 28, hue) * (1 - smooth(50, 60, hue)) * smooth(s0, s1, sat) * smooth(.33, .55, mx)
    band = smooth(.15, .18, x) * (1 - smooth(.79, .81, x)) * (1 - smooth(.105, .118, y))
    zone = band
    if has_hp:
        drop = ((x - .096) / .088) ** 2 + ((y - .072) / .066) ** 2
        zone = np.maximum(zone, 1 - smooth(.8, 1, drop))
    if grade4 and has_hp and badge is not None:
        zone = np.asarray(badge.resize((ww, hh), Image.BILINEAR), np.float32) / 255
    elif tpl is not None:
        zone = zone * np.asarray(tpl.resize((ww, hh), Image.BILINEAR), np.float32) / 255
    foil = gold * zone * alpha
    # La dorure est de l'or, pas du holo : pas d'arc-en-ciel par-dessus.
    holo *= 1 - np.clip(foil * 1.6, 0, 1)
    spots *= 1 - np.clip(foil * 1.6, 0, 1)
    out = {'m': blur(alpha_png(holo), .8), 'f': blur(alpha_png(foil), .5), 's': blur(alpha_png(spots), .5)}

    if grade4:
        # R4 : ce qui ressort de la carte, en pleine taille pour un bord net : le personnage, qui continue sous le
        # cadre du texte, et la goutte des PV et le bandeau du nom (formes nettes, séparées). Les caractères du texte
        # n'en font pas partie : ils restent posés dessus (décalés, ils se dédoubleraient). Lignes de texte repérées
        # par le détecteur (dans le cadre du texte seulement : ailleurs ce serait des motifs de l'illustration),
        # élargies à la hauteur des caractères ; dedans, les traits et leur liseré blanc.
        yf = np.arange(h)[:, None] / h
        lines = (text_lines(im) > .3) & (yf >= TEXT_TOP - .03)
        lines = np.asarray(dilate(Image.fromarray((lines * 255).astype(np.uint8)), max(2, round(h * .008))), np.float32) / 255 > .5
        # Les caractères : leur liseré blanc et ce qu'il entoure (les traits), dans les lignes de texte ; pas les
        # détails fins de l'illustration, qui glissent avec le personnage. Élargis d'un peu plus que le plus grand
        # décalage : la copie qui glisse (texte compris) reste cachée dessous, sans double trait.
        halo = Image.fromarray(((flum > .78) & (fsat < .3) & lines).astype(np.uint8) * 255)
        glyph = halo.filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.MinFilter(3))
        glyph = np.asarray(dilate(glyph, max(3, round(w * .01))).filter(ImageFilter.GaussianBlur(.8)), np.float32) / 255
        out['t'] = alpha_png(glyph * np.asarray(im, np.float32)[..., 3] / 255)
        pop = person(path, (w, h)) * (1 - smooth(.9, .97, yf))
        if has_hp and badge is not None:
            zf = np.asarray(dilate(badge.resize((w, h), Image.BILINEAR), 1).filter(ImageFilter.GaussianBlur(.6)), np.float32) / 255
        else:
            zf = np.asarray(Image.fromarray((zone * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR), np.float32) / 255
        pop = np.maximum(pop, smooth(.35, .6, zf)) * np.asarray(im, np.float32)[..., 3] / 255
        # Grossi d'un pixel : le trait du contour glisse en entier avec le personnage (sinon sa moitié resterait).
        out['p'] = blur(alpha_png(np.asarray(dilate(Image.fromarray((pop * 255).astype(np.uint8)), 1), np.float32) / 255), .5)
        # Fond sous ce qui ressort : à la place du personnage, du bandeau et de la goutte, les couleurs d'alentour
        # (prises hors d'eux, et hors des caractères qui saliraient le remplissage). Au repos la copie le couvre ; il
        # ne dépasse pas d'eux (le décor autour reste celui de l'image, net) et s'efface sous le texte avec eux.
        per_f = person(path, (w, h))
        L8 = lambda m: Image.fromarray((np.clip(m, 0, 1) * 255).astype(np.uint8))
        f32 = lambda img: np.asarray(img, np.float32) / 255
        known = (f32(dilate(L8(np.maximum(per_f > .1, zf > .1)), max(3, round(w * .01)))) < .5) & (glyph < .05)
        plate = fill(fa, known.astype(np.float32))
        # Seulement où la copie est presque opaque : au repos, la carte reste exactement l'image.
        a_out = smooth(.6, .95, f32(out['p'].getchannel('A')))
        out['b'] = Image.fromarray(np.dstack([np.clip(plate * 255 + .5, 0, 255), np.clip(a_out, 0, 1) * 255]).astype(np.uint8), 'RGBA')
    return out, small


def make(job):
    path, has_hp, tpl, badge, force = job
    if not force and up_to_date(path):
        return 'gardé'
    for kind, img in masks(path, has_hp, tpl, badge)[0].items():
        img.save(outputs(path)[kind], 'WEBP', quality=80 if kind == 'b' else 70, method=6)
    return 'fait'


def outputs(path):
    return {k: path.with_name(f'{path.stem}.{k}.webp') for k in KINDS[grade_of(path)]}


def up_to_date(path):
    return not needs_segment(path) and all(o.exists() and o.stat().st_mtime >= max(path.stat().st_mtime, person_file(path).stat().st_mtime) for o in outputs(path).values())


def card_id(path):
    return path.stem.rsplit('(', 1)[0]


def sources():
    return [p for p in IMG.rglob('*.webp') if p.stem.endswith(GRADES)]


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
        if needs_segment(p):
            segment([p])
        ms, small = masks(p, hp, tpls.get((hp, p.stem[-3:])), badges(sources(), chars))
        base = small.convert('RGB')
        dim = base.point(lambda v: v // 3)
        colors = {'m': 'white', 'f': 'gold', 's': 'magenta', 'p': 'cyan', 't': 'lime'}
        if 'b' in ms:
            tiles.append(Image.alpha_composite(small.convert('RGBA'), ms.pop('b').resize(base.size, Image.LANCZOS)).convert('RGB'))
        tiles.append(base)
        for k, m in ms.items():
            m = m.split()[3].resize(base.size, Image.BILINEAR)
            tiles.append(Image.composite(Image.new('RGB', base.size, colors[k]), dim, m))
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
    segment([p for p in files if needs_segment(p) or '--detourer' in sys.argv])
    if force or not FRAME.exists():
        frame(files)
    tpls = templates(files, chars)
    badge = badges(files, chars)
    jobs = [(p, card_id(p) in chars, tpls.get((card_id(p) in chars, p.stem[-3:])), badge if grade_of(p) == '4' else None,
             force or (grade_of(p) == '4' and '--r4' in sys.argv)) for p in files]
    with ProcessPoolExecutor() as ex:
        res = list(ex.map(make, jobs, chunksize=8))
    size = sum(p.stat().st_size for p in IMG.rglob('*.[mfspbt].webp'))
    print(f"{res.count('fait')} cartes faites, {res.count('gardé')} gardées, masques : {size / 1e6:.1f} Mo")


if __name__ == '__main__':
    main()
