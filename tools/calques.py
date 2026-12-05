"""Décompose les cartes R3 et R4 en calques : fond, personnage, textes. Lancé par tools/masques.py (pas seul).

Sur l'image agrandie ×2 (tools/agrandir.py, plus lisible), dans cet ordre :
1. ce qui est toujours au même endroit : goutte des PV (ou coût), bandeau du nom, marques et rareté en bas. Leur
   forme est relevée sur toutes les cartes d'un même gabarit (rareté et sorte de carte) : les pixels qui ne changent
   pas d'une carte à l'autre. Le bandeau et la goutte restent deux formes séparées ;
2. le texte des effets et ses icônes, les étiquettes du coin en haut à droite, le numéro de la carte, le sablier
   (durée) ou le bouclier au-dessus de la rareté, chiffre compris (fixed_icon) : lignes de texte
   repérées par un détecteur (PP-OCRv4 det, voir tools/masques.py), et dedans les caractères au pixel près (liseré
   blanc et ce qu'il entoure). Une carte qui existe en R3 et en R4 a le même texte au même endroit sur les deux, mais
   pas la même illustration : on ne garde que ce qui est identique sur les deux (après recalage) ;
3. tout cela effacé et rebouché par LaMa (inpainting, big-lama en ONNX : lama_fp32.onnx du dépôt Carve/LaMa-ONNX sur
   Hugging Face, ~200 Mo, dans tools/.cache/lama/) : l'illustration seule ;
4. le personnage détouré sur cette illustration propre par BiRefNet (détourage généraliste : il prend aussi les
   monstres, que le modèle anime rate ; BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx des releases de
   danielgatis/rembg, ~220 Mo, dans tools/.cache/modele/) ;
5. R4 : le décor derrière le personnage, rebouché lui aussi par LaMa.
Les calques de chaque carte sont gardés dans tools/.cache/calques/ (refaits si l'image ou son @2x change).
Demande Pillow, numpy, onnxruntime et opencv-python-headless (recalage R3 / R4).
"""
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
IMG = ROOT / 'img'
CACHE = ROOT / 'tools' / '.cache' / 'calques'
LAMA = ROOT / 'tools' / '.cache' / 'lama' / 'lama_fp32.onnx'
BIREFNET = ROOT / 'tools' / '.cache' / 'modele' / 'BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx'
NORM = (430, 600)  # taille commune pour relever les gabarits
TEXT_TOP = .655    # haut du cadre du texte des personnages (fraction de la hauteur)


def f32(img):
    return np.asarray(img, np.float32) / 255


def L8(m):
    return Image.fromarray((np.clip(m, 0, 1) * 255 + .5).astype(np.uint8))


def smooth(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def resize(m, size, rs=Image.BILINEAR):
    return f32(L8(m).resize(size, rs))


def grade_of(p):
    return p.stem[-2]


def card_id(p):
    return p.stem.rsplit('(', 1)[0]


def kind_of(p):
    """Gabarit : rareté et sorte de carte (C personnage, A action, T accessoire, P promo)."""
    cid = card_id(p)
    return grade_of(p), 'P' if cid.startswith('GCG-') else cid.split('-')[1][0]


def big(p):
    return p.with_name(f'{p.stem}@2x.webp')


def partner(p):
    """La même carte dans l'autre rareté à texte identique (R3 ↔ R4), si elle existe."""
    q = p.with_name(f'{card_id(p)}({"4" if grade_of(p) == "3" else "3"}).webp')
    return q if q.exists() and grade_of(p) in '34' else None


# ------------------------------------------------------------------ 1. éléments à place fixe

def fill_shapes(a):
    """Remplit l'intérieur des formes (ce qui n'est pas relié au bord)."""
    pad = Image.fromarray(np.pad(a, 1)).copy()
    ImageDraw.floodfill(pad, (0, 0), 128)
    return ((np.array(pad)[1:-1, 1:-1] != 128) * 255).astype(np.uint8)


def gabarits(files):
    """Pour chaque gabarit : (formes de la goutte et du bandeau, pixels fixes de la ligne du bas), en taille NORM.
    Les pixels qui ne changent pas d'une carte à l'autre (écart type faible) : contour doré de la goutte et du
    bandeau (leur intérieur, chiffre et nom, change : on le bouche), marques et rareté de la ligne du bas."""
    groups = {}
    for p in files:
        if grade_of(p) in '34':
            groups.setdefault(kind_of(p), []).append(p)
    W, H = NORM
    out = {}
    for k, ps in groups.items():
        stack = np.stack([f32(Image.open(q).convert('RGB').resize(NORM, Image.BILINEAR)) for q in ps])
        same = (stack.std(0).mean(-1) < (.08 if len(ps) > 8 else .04)).astype(np.uint8) * 255
        # Haut : la goutte et le bandeau, sans le coin de droite (étiquettes) ni le bord de la carte.
        top = same.copy()
        top[int(H * .2):] = 0
        top[:, int(W * .8):] = 0
        top[:6], top[:, :6] = 0, 0
        top = np.asarray(Image.fromarray(top).filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.MinFilter(3)))
        shape = np.asarray(Image.fromarray(fill_shapes(top)).filter(ImageFilter.MinFilter(5)).filter(ImageFilter.MaxFilter(5)))
        # Bas : marques et rareté (les caractères eux-mêmes, fixes ; le numéro de la carte change, il vient du détecteur).
        bottom = same.copy()
        bottom[:int(H * .935)] = 0
        bottom[-4:], bottom[:, :4], bottom[:, -4:] = 0, 0, 0
        out[k] = (shape, bottom)
    return out


# ------------------------------------------------------------------ 2. textes et icônes

def register(src, dst, zone):
    """Recale src sur dst (affine), sur la zone donnée ; renvoie src recalée."""
    import cv2
    g1 = cv2.cvtColor((src * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    g2 = cv2.cvtColor((dst * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    w = np.eye(2, 3, dtype=np.float32)
    try:
        _, w = cv2.findTransformECC(g2, g1, w, cv2.MOTION_AFFINE,
                                    (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 150, 1e-6), zone.astype(np.uint8), 5)
    except cv2.error:
        pass  # pas de recalage trouvé : on garde l'identité
    return cv2.warpAffine(src, w, (dst.shape[1], dst.shape[0]), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)


def text_top(p):
    """Haut de la zone du texte : fixe pour les personnages ; pour les autres, la première ligne dense en caractères."""
    if kind_of(p)[1] == 'C':
        return TEXT_TOP
    from agrandir import text_top as tt
    return tt(p)


def texts(p, im2, lines):
    """Masque (0 / 1, taille @2x) des textes posés sur l'illustration : effets et leurs icônes, étiquettes du coin en
    haut à droite, numéro de la carte. lines : probabilité « ligne de texte » (détecteur), même taille."""
    import cv2
    a = f32(im2)
    h, w = a.shape[:2]
    s = w / 430  # échelle des tailles en pixels (réglées sur une carte de 430 px)
    k = lambda n: np.ones((max(1, round(n * s)) | 1,) * 2, np.uint8)
    yf = np.arange(h)[:, None] / h
    xf = np.arange(w)[None, :] / w
    lum = a @ np.array([.2126, .7152, .0722], np.float32)
    sat = (a.max(-1) - a.min(-1)) / np.maximum(a.max(-1), 1e-6)
    corner = (xf > .8) & (yf < .24)
    bottom = (yf > .93) & np.ones((1, w), bool)
    body = (yf >= text_top(p) - .04) & ~bottom
    found = cv2.dilate((lines > .25).astype(np.uint8), k(3)) > 0
    # Ce qui est identique sur la R3 et la R4 de la même carte (le texte ; les illustrations diffèrent).
    q = partner(p)
    # Coin en haut à droite : les icônes et leur légende. Sans l'autre rareté pour trier, seulement autour des
    # légendes repérées (sinon les reflets clairs de l'illustration y passeraient).
    # (l'icône est au-dessus de sa légende : la zone monte d'une hauteur d'icône)
    near_found = found.copy()
    for dy in range(1, round(34 * s)):
        near_found[:-dy] |= found[dy:]
    near_found = cv2.dilate(near_found.astype(np.uint8), k(9)) > 0
    cand = (found & (body | bottom)) | (corner & near_found)
    if q is not None and big(q).exists():
        b = f32(Image.open(big(q)).convert('RGB').resize((w, h), Image.BICUBIC))
        reg = register(b, a, (body | bottom | corner) & np.ones((1, w), bool))
        diff = cv2.erode(np.abs(reg - a).max(-1), k(3))  # tolérance d'un pixel
        same = diff < .1
    else:
        same = np.ones((h, w), bool)
    halo = (lum > .72) & (sat < .35)
    core = cand & same & halo
    t = cand & same & (cv2.dilate(core.astype(np.uint8), k(5)) > 0)
    # Ligne du bas : le numéro de la carte, en encre sombre sans liseré.
    t |= bottom & found & ((lum < .5) | halo) & (same | (xf > .85))
    t = cv2.morphologyEx(t.astype(np.uint8), cv2.MORPH_CLOSE, k(3))
    # L'encre au milieu des caractères et des icônes : petits trous bouchés.
    n, lab, st, _ = cv2.connectedComponentsWithStats(1 - t, connectivity=4)
    t = t | np.isin(lab, np.nonzero(st[:, 4] < 90 * s * s)[0])
    # Pour reboucher : les lignes entières (entre les caractères, des bouts de liseré feraient inventer du texte).
    boxes = cv2.dilate((found & (body | bottom)).astype(np.uint8), k(5)) | cv2.dilate(t.astype(np.uint8), k(5))
    return t.astype(np.float32), boxes.astype(np.float32)


# ------------------------------------------------------------------ 2 bis. sablier (durée) et bouclier

# Au-dessus de la rareté, en bas à droite, certaines cartes action ont une icône : un sablier (durée en manches,
# parfois sans chiffre) ou un bouclier (points de bouclier), le chiffre dedans. Elle fait partie des textes : ni holo,
# ni contour du décor dessus, et l'illustration est rebouchée dessous. Le détecteur ne prend que le chiffre.
ICON_ZONE = (520, 740, 688, 910)  # x0, y0, x1, y1, carte ramenée à 688 × 960
ICON_REFS = (('GCG-PR005', (160, 126, 88)), ('GCG01B-A048', (160, 126, 88)), ('GCG-PR003', (165, 128, 185)))
_icons = None


def _icon_shape(z):
    """L'icône d'une zone (0 / 1) : son liseré sombre fermé et tout ce qu'il entoure (chiffre compris), à la taille
    et à la place attendues ; le seuil du sombre est cherché (fonds clairs ou sombres)."""
    import cv2
    lum = f32(z) @ np.array([.2126, .7152, .0722], np.float32)
    best = None
    for thr in (.2, .25, .3, .35, .4, .45):
        dark = cv2.morphologyEx((lum < thr).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        filled = fill_shapes(dark * 255) > 0
        for op in (0, 3, 5):
            f = cv2.morphologyEx(filled.astype(np.uint8), cv2.MORPH_OPEN, np.ones((op, op), np.uint8)) if op else filled.astype(np.uint8)
            n, lab, st, _ = cv2.connectedComponentsWithStats(f)
            for k in range(1, n):
                x, y, bw, bh, ar = st[k]
                if (56 <= bw <= 92 and 70 <= bh <= 108 and ar > .55 * bw * bh
                        and abs(x + bw / 2 + ICON_ZONE[0] - 601) < 24 and abs(y + bh / 2 + ICON_ZONE[1] - 840) < 26):
                    if best is None or ar / (bw * bh) > best[1]:
                        best = (cv2.dilate((lab == k).astype(np.uint8), np.ones((3, 3), np.uint8)), ar / (bw * bh))
    return None if best is None else best[0]


def _zone(p):
    x0, y0, x1, y1 = ICON_ZONE
    return np.asarray(Image.open(big(p)).convert('RGB').resize((688, 960), Image.LANCZOS))[y0:y1, x0:x1]


def icon_templates():
    """Les formes de l'icône (sablier avec chiffre, sablier vide, bouclier), relevées sur trois cartes connues."""
    import cv2
    out = []
    for cid, color in ICON_REFS:
        d = 'GCG' if cid.startswith('GCG-') else cid.split('-')[0]
        m = _icon_shape(_zone(IMG / d / f'{cid}(3).webp'))
        ys, xs = np.nonzero(m)
        m = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        edge = np.argwhere(m - cv2.erode(m, np.ones((3, 3), np.uint8)) > 0)
        out.append((m, edge, (ys.min(), xs.min()), np.array(color)))
    return out


def fixed_icon(p, size):
    """Masque (0 / 1, à la taille donnée) de l'icône sablier ou bouclier d'une carte action, ou None. Gabarits posés
    sur les contours de la carte (distance moyenne de leur bord aux contours nets, à quelques pixels près), et
    l'intérieur de la bonne couleur (bois du sablier, violet du bouclier)."""
    import cv2
    global _icons
    if kind_of(p)[1] == 'C':
        return None
    _icons = _icons or icon_templates()
    z = _zone(p)
    e = cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(z, cv2.COLOR_RGB2GRAY), (3, 3), 0), 30, 80)
    dt = cv2.distanceTransform((e == 0).astype(np.uint8), cv2.DIST_L2, 3)
    zh, zw = dt.shape
    best = (1e9, None)
    for m, pts, (y0, x0), color in _icons:
        for dy in range(-22, 23):
            yy = pts[:, 0] + y0 + dy
            if yy.min() < 0 or yy.max() >= zh:
                continue
            for dx in range(-22, 23):
                xx = pts[:, 1] + x0 + dx
                if xx.min() < 0 or xx.max() >= zw:
                    continue
                d = np.minimum(dt[yy, xx], 6).mean()
                if d < best[0]:
                    best = (d, (m, y0 + dy, x0 + dx, color))
    if best[0] > 1.3:
        return None
    m, y, x, color = best[1]
    inner = cv2.erode(m, np.ones((9, 9), np.uint8)) > 0
    if (np.abs(z[y:y + m.shape[0], x:x + m.shape[1]][inner].astype(int) - color).max(-1) < 40).mean() < .25:
        return None
    full = np.zeros((960, 688), np.float32)
    full[ICON_ZONE[1] + y:ICON_ZONE[1] + y + m.shape[0], ICON_ZONE[0] + x:ICON_ZONE[0] + x + m.shape[1]] = m
    return resize(full, size) > .5


# ------------------------------------------------------------------ 3 à 5. reboucher, détourer

_lama = _bir = None


def _session(path):
    import onnxruntime as ort
    if not path.exists():
        raise SystemExit(f'Modèle absent : {path} (voir l\'en-tête de tools/calques.py)')
    so = ort.SessionOptions()
    so.intra_op_num_threads = int(os.environ.get('R4_THREADS', 0)) or os.cpu_count() or 4
    so.enable_cpu_mem_arena = False  # (sinon plusieurs dizaines de Go réservés par processus)
    return ort.InferenceSession(str(path), so, providers=['CPUExecutionProvider'])


def inpaint(rgb, mask):
    """Rebouche les pixels du masque (> .5) avec LaMa, par fenêtres de 512 px (carte ramenée à 512 de large) ;
    le résultat, agrandi, ne remplace l'image que dans le masque."""
    global _lama
    _lama = _lama or _session(LAMA)
    h, w = mask.shape
    H = round(h * 512 / w)
    im = f32(Image.fromarray((rgb * 255).astype(np.uint8)).resize((512, H), Image.LANCZOS))
    m = (resize(mask, (512, H)) > .3).astype(np.float32)
    im = im * (1 - m[..., None])  # LaMa ne doit rien voir de ce qu'il rebouche (sinon il le recopie)
    H0 = H
    if H < 512:  # cartes à l'horizontale (quelques promos) : complétées en bas jusqu'à 512, recoupées à la fin
        im = np.pad(im, ((0, 512 - H), (0, 0), (0, 0)), mode='edge')
        m = np.pad(m, ((0, 512 - H), (0, 0)))
        H = 512
    out = np.zeros_like(im)
    wsum = np.zeros((H, 1, 1), np.float32)
    for y in sorted({0, H - 512} | set(range(0, H - 512, 320))):
        r = _lama.run(None, {'image': np.ascontiguousarray(im[y:y + 512].transpose(2, 0, 1)[None]),
                             'mask': m[y:y + 512][None, None]})[0][0].transpose(1, 2, 0)
        r = r / 255 if r.max() > 2 else r
        ramp = np.minimum(1, np.minimum(np.arange(512) + 1, 512 - np.arange(512)) / 64)[:, None, None]
        if y == 0:
            ramp[:256] = 1
        if y == H - 512:
            ramp[256:] = 1
        out[y:y + 512] += r * ramp
        wsum[y:y + 512] += ramp
    out = (out / wsum)[:H0]
    out = f32(Image.fromarray(np.clip(out * 255, 0, 255).astype(np.uint8)).resize((w, h), Image.BICUBIC))
    mm = mask[..., None]
    return rgb * (1 - mm) + out * mm


def subject(rgb):
    """Probabilité « personnage » (BiRefNet), même taille que l'image."""
    global _bir
    _bir = _bir or _session(BIREFNET)
    h, w = rgb.shape[:2]
    x = f32(Image.fromarray((rgb * 255).astype(np.uint8)).resize((1024, 1024), Image.BICUBIC))
    x = (x - np.array([.485, .456, .406], np.float32)) / np.array([.229, .224, .225], np.float32)
    y = _bir.run(None, {'input_image': np.ascontiguousarray(x.transpose(2, 0, 1)[None])})[0][0, 0]
    return resize(1 / (1 + np.exp(-y)), (w, h))


# ------------------------------------------------------------------ une carte

FILES = ('textes', 'formes', 'personnage', 'illustration', 'fond')
LAYERS = ('couche-t', 'couche-p', 'couche-b')  # R4 : les trois calques finis (tools/r4.py)


def cached(p):
    fs = {k: CACHE / f'{p.stem}.{k}.{"webp" if k in ("illustration", "fond") else "png"}' for k in FILES}
    fs.update({k: CACHE / f'{p.stem}.{k}.png' for k in LAYERS})
    return fs


def up_to_date(p):
    fs = cached(p)
    need = [fs[k] for k in FILES if k != 'fond' or grade_of(p) == '4'] + ([fs[k] for k in LAYERS] if grade_of(p) == '4' else [])
    srcs = [p, big(p)] + ([big(partner(p))] if partner(p) and big(partner(p)).exists() else [])
    if grade_of(p) == '4':
        srcs += [p.with_name(f'{card_id(p)}(1)@2x.webp'), Path(__file__).with_name('r4.py')]
        srcs += [f for f in [Path(__file__).with_name('r4-retouches.json')] if f.exists()]
    mains = Path(__file__).parent / '.cache' / ('r4-mains' if grade_of(p) == '4' else 'r3-mains')
    srcs += [f for f in [mains / f'{card_id(p)}{k}.png' for k in ('', '.ia', '.repeint')] if f.exists()]  # tools/detourage.py
    t = max(s.stat().st_mtime for s in srcs)
    return all(f.exists() and f.stat().st_mtime >= t for f in need)


def decompose_r4(p, tpl):
    """R4 : décomposition propre à l'effet 3D (tools/r4.py), gardée au même format que les R3, plus les trois calques."""
    import r4
    lay = r4.decompose(p, tpl)
    fs = cached(p)
    CACHE.mkdir(parents=True, exist_ok=True)
    L8(lay['txt']).save(fs['textes'])
    L8(lay['forms']).save(fs['formes'])
    L8(lay['per']).save(fs['personnage'])
    r4.rgb8(lay['clean']).save(fs['illustration'], 'WEBP', quality=92)
    r4.rgb8(lay['b']).save(fs['fond'], 'WEBP', quality=92)
    Image.fromarray((np.clip(lay['t'], 0, 1) * 255 + .5).astype(np.uint8), 'RGBA').save(fs['couche-t'])
    Image.fromarray((np.clip(lay['p'], 0, 1) * 255 + .5).astype(np.uint8), 'RGBA').save(fs['couche-p'])
    r4.rgb8(lay['b']).save(fs['couche-b'])


def decompose(p, gab):
    """Calques d'une carte R3 / R4 (taille @2x), gardés dans tools/.cache/calques/ :
    textes (0 / 1 : effets, icônes, coin, numéro, marques et rareté), formes (goutte et bandeau, pleines),
    personnage (0 à 1), illustration (sans textes ni formes, rebouchée), fond (R4 : sans le personnage non plus)."""
    from masques import text_lines
    im2 = Image.open(big(p)).convert('RGB')
    size = im2.size
    a = f32(im2)
    shape, bottom = gab[kind_of(p)]
    forms = resize(shape / 255, size) > .5
    fixed = resize(bottom / 255, size) > .3
    lines = resize(text_lines(Image.open(p)), size)
    t, boxes = texts(p, im2, lines)
    t = (t > 0) | fixed
    icon = fixed_icon(p, size)  # sablier ou bouclier, en entier
    if icon is not None:
        t |= icon
    t = np.asarray(L8(t).filter(ImageFilter.MaxFilter(3)), np.float32) / 255 > .5  # le liseré en entier
    hide = np.asarray(L8(t | forms | (boxes > 0)).filter(ImageFilter.MaxFilter(5)), np.float32) / 255
    clean = inpaint(a, hide)
    import r4
    # le tracé à la main (tools/.cache/r3-mains/, fait avec tools/detourage.py) fait foi, comme pour les R4 ; sinon BiRefNet
    person = r4.person(p, clean) if r4.hand_file(p).exists() else subject(clean)
    fs = cached(p)
    CACHE.mkdir(parents=True, exist_ok=True)
    L8(t).save(fs['textes'])
    L8(forms).save(fs['formes'])
    L8(person).save(fs['personnage'])
    Image.fromarray((clean * 255 + .5).astype(np.uint8)).save(fs['illustration'], 'WEBP', quality=92)
    if grade_of(p) == '4':
        # Derrière le personnage (grossi : son contour flou part avec lui), le décor rebouché.
        behind = np.asarray(L8(person > .15).filter(ImageFilter.MaxFilter(max(3, round(size[0] * .012)) | 1)), np.float32) / 255
        bg = inpaint(clean, behind)
        Image.fromarray((bg * 255 + .5).astype(np.uint8)).save(fs['fond'], 'WEBP', quality=92)


def load(p):
    """Les calques d'une carte (tableaux 0 à 1, taille @2x)."""
    fs = cached(p)
    out = {k: f32(Image.open(fs[k])) for k in ('textes', 'formes', 'personnage')}
    out['illustration'] = f32(Image.open(fs['illustration']).convert('RGB'))
    if grade_of(p) == '4':
        out['fond'] = f32(Image.open(fs['fond']).convert('RGB'))
    return out


def run(files, force=False):
    """Décompose les R3 et R4 qui ne sont pas à jour (les @2x doivent exister : tools/agrandir.py avant)."""
    todo = [p for p in files if grade_of(p) in '34' and big(p).exists() and (force or not up_to_date(p))]
    if not todo:
        return
    gab = None
    if any(grade_of(p) == '3' for p in todo):
        gab = gabarits([p for p in IMG.rglob('*.webp') if p.stem.endswith(('(3)', '(4)'))])
    tpl = None
    if any(grade_of(p) == '4' for p in todo):
        import r4
        tpl = r4.templates()
        tpl['seal'] = r4.seal_template(tpl)
    for i, p in enumerate(todo, 1):
        print(f'\rcalques {i}/{len(todo)} {p.stem}   ', end='', flush=True)
        if grade_of(p) == '4':
            decompose_r4(p, tpl)
        else:
            decompose(p, gab)
    print()
