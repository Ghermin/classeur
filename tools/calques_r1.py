"""Calques des R1 de toutes les séries : où va chaque partie de la carte, à la taille des @2x (688 × 960).

    python tools/calques_r1.py [<numéro>…]          # sans numéro : toutes les R1 du catalogue
    python tools/calques_r1.py --planche <numéro>…  # planche de contrôle dans le dossier temporaire
    python tools/calques_r1.py --gabarits …         # refait les gabarits (relevés sur toutes les R1)
    python tools/calques_r1.py --doux               # en douceur (on joue à côté) : priorité basse, 2 processus

Quatre dispositions (js/catalog.js) : personnage (C), action (A), légende (A de catégorie legende : autre cadre, autre
bandeau, la gemme sous le coût), jeton (T : pas de bandeau, le nom dans le texte). Les calques, de bas en haut :
- fond : toute la carte ; il reçoit le holo, que les calques posés dessus cachent là où ils sont (.m.webp en est le
  résultat aplati) ;
- perso : le personnage (ou l'objet), le même pour la R1, la R2 et la R3 (commun : gardé dans le repère de la R3,
  tools/.cache/personnages/commun/, recalé sur chaque rareté) : le masque de la R3 s'il a été édité (tools/detourage.py,
  tools/personnage.py) ; sinon l'union des détourages de la R3 aux textes bouchés et de la R2 ; plus les retouches à
  la main (tools/retouches-perso.json : les pieds que la détection laisse) ; armes, artefacts, objets et techniques
  (OBJETS) : unis à BiRefNet (isnetis ne voit pas l'objet ; demandé le 2026-12-07 : traités comme le personnage) ;
- texte : le rectangle du texte (le voile blanc) et la ligne du bas (marques, numéro, rareté) ;
- contour : le cadre beige tout autour ;
- pv : la goutte des PV (personnage), le coût (action, légende : avec la gemme) ;
- nom : le bandeau du nom (pas sur les jetons) ;
- icones : les icônes du coin (personnage ; les épées croisées entières, l'épée translucide comprise : epee), les pastilles du type de carte (action, légende), le compteur en bas à
  droite (rouleau, bouclier : jetons et certaines actions).
Le cadre, la goutte, le coût, le bandeau, les pastilles, les compteurs et la rareté sont imprimés pareil sur toutes
les cartes d'une disposition : des gabarits relevés une fois pour toutes sur la médiane des cartes (recalées sur le
cadre de Ganyu), posés sur chaque carte d'après le décalage de son cadre (frame_offsets, follow : les cartes ne sont
pas toutes rognées pareil, jusqu'à ~2,5 px). Le cadre est celui de Ganyu, tracé au pixel près (ref_frame ; les
légendes ont le leur). Ce qui change d'une carte à l'autre est cherché sur la carte : le haut, le bas et la largeur du
rectangle du texte, les caractères du numéro, le nombre et la largeur des pastilles, les icônes, le compteur.
Sorties tools/.cache/masques/<carte>(1).<calque>.png (0 à 1), lues par tools/masques.py. Si un gabarit doit changer :
--gabarits (le cadre de Ganyu : supprimer masques/gabarit-r1.cadre.png).
"""
import re
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import personnage as P

CALQUES = ('fond', 'perso', 'texte', 'contour', 'pv', 'nom', 'icones')
DISPOSITIONS = ('personnage', 'action', 'legende', 'jeton')
W, H = P.CARD
REF = 'GCG01B-C001'  # Ganyu : son cadre validé à l'œil (bord intérieur du trait à 31 px de chaque bord)
REF_EDGE = 31
# ce qui n'est que sur certaines cartes, toujours au même endroit : où (x0, y0, x1, y1, repère de Ganyu), un exemple de
# chaque dessin, et à partir de quelle ressemblance de leurs bords une carte a le même (l'énergie, rare, sur une
# illustration chargée : plus bas)
TEMOINS = {'compteur': ((555, 770, 660, 895), {'rouleau': 'GCG01B-T006', 'bouclier-violet': 'GCG01B-T008',
                                               'bouclier-or': 'GCG01B-T022'}, .85),
           'energie': ((30, 110, 150, 215), {'etoile': 'GCG05B-A268', 'hexagone': 'GCG05B-A258'}, .74)}
PAS = {'action': 31, 'legende': 33}  # d'une pastille à la suivante


def out_path(cid, k):
    return P.MASQUES / f'{cid}(1).{k}.png'


def ell(n):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))


def fill(m):
    """Trous bouchés : ce qui n'est pas relié au bord de l'image."""
    m = m.astype(np.uint8)
    f = np.pad(m, 1)
    mask = np.zeros((f.shape[0] + 2, f.shape[1] + 2), np.uint8)
    cv2.floodFill(f, mask, (0, 0), 1)
    return (m | (1 - f[1:-1, 1:-1])).astype(bool)


def fill_small(m, area=600):
    """Seulement les petits trous bouchés (les étoiles des coins dans le cadre), pas l'intérieur qu'il entoure."""
    m = m.astype(np.uint8)
    k, lab, st, _ = cv2.connectedComponentsWithStats(1 - m, connectivity=4)
    small = [i for i in range(1, k) if st[i, 4] < area]
    return m.astype(bool) | np.isin(lab, small)


def biggest(m, n=1):
    k, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8))
    if k < 2:
        return np.zeros_like(m, bool)
    keep = 1 + np.argsort(st[1:, 4])[::-1][:n]
    return np.isin(lab, keep)


def keep_parts(m, ok, connectivity=8):
    """Les morceaux de m pour lesquels ok(x, y, largeur, hauteur, aire) est vrai."""
    k, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=connectivity)
    return np.isin(lab, [i for i in range(1, k) if ok(*st[i])])


def box(x0, y0, x1, y1):
    b = np.zeros((H, W), bool)
    b[y0:y1, x0:x1] = True
    return b


def soft(m, r=1.):
    return cv2.GaussianBlur(m.astype(np.float32), (0, 0), r)


def lum_sat(r1):
    r1 = r1.astype(np.float32)
    return r1.mean(-1), r1.max(-1) - r1.min(-1)


# ------------------------------------------------------------------ les cartes

def cartes():
    """Toutes les R1 du catalogue qui ont leur image @2x, et leur disposition."""
    src = (P.ROOT / 'js' / 'catalog.js').read_text(encoding='utf-8')
    rows = re.findall(r'\["(GCG[^"]*)","[^"]*","[^"]*","([^"]*)","([^"]*)","[^"]*","([^"]*)"\]', src)
    out = {}
    for cid, kind, cat, rar in rows:
        if '1' in rar and P.card(cid, 1).exists():  # raretés : « 1 », « 12 », « 123 », « 1234 »
            out[cid] = 'personnage' if kind == 'personnage' else 'jeton' if kind == 'jeton' else (
                'legende' if cat == 'legende' else 'action')
    return out


def edited_r3(cid):
    """La R3 a un masque du personnage édité (tools/detourage.py) : la R1 le prend (calque perso)."""
    return (P.MASQUES / f'{cid}(3).perso.png').exists() and P.card(cid, 3).exists()


def dessine_r3(cid):
    """Le calque « Personnage » dessiné à la plume sur la R3 dans l'outil des masques (tools/detourage.py ;
    tools/.cache/masques/dessin/<carte>(3).perso.png, 1376 × 1920), à la taille des @2x ; None s'il n'y en a pas.
    Demandé le 2026-12-09 : ce détourage sert aussi aux R1 et R2, recalées sur la R3."""
    f = P.MASQUES / 'dessin' / f'{cid}(3).perso.png'
    if not f.exists() or not P.card(cid, 3).exists():
        return None
    # pas un brouillon (2026-12-11 : les calques relevés d'office par tools/calques_auto.py, ou faits d'un premier jet
    # par Claude, portent la marque « brouillon » ; l'outil des masques la retire quand on les enregistre) : un
    # premier jet ne remplace pas le personnage commun des R1 et R2
    import json
    j = f.with_name(f'{cid}(3).json')
    if j.exists() and json.loads(j.read_text(encoding='utf-8')).get('brouillon'):
        return None
    m = P.load_l(f, P.CARD)
    return m if (m > .5).mean() > .01 else None


def alpha_of(cid):
    return np.asarray(Image.open(P.card(cid, 1)).convert('RGBA').resize(P.CARD, Image.BILINEAR))[..., 3] > 127


# ------------------------------------------------------------------ le cadre de chaque carte par rapport à Ganyu

def _profiles(r1):
    """Luminance moyenne depuis chaque bord (gauche, droite, haut, bas), le long de la partie droite du côté."""
    lum = r1.astype(np.float32).mean(-1)
    return (lum[250:700, :60].mean(0), lum[250:700, ::-1][:, :60].mean(0),
            lum[:60, 220:470].mean(1), lum[::-1][:60, 220:470].mean(1))


_ref_profiles = None


def frame_offsets(r1):
    """De combien le cadre de cette carte est rentré de chaque côté par rapport à Ganyu (au dixième de pixel) : le
    dehors du trait (le beige, puis le début du trait), imprimé pareil sur toutes les cartes, calé sur celui de
    Ganyu. (Le dedans ne sert pas : une illustration plus sombre que le trait le ferait paraître plus large.)"""
    global _ref_profiles
    if _ref_profiles is None:
        _ref_profiles = _profiles(P.rgb(P.card(REF, 1)))
    idx = np.arange(14, 30, dtype=np.float32)
    out = []
    for p, q in zip(_ref_profiles, _profiles(r1)):
        errs = [(((np.interp(idx + s, np.arange(len(q)), q) - p[14:30]) ** 2).mean(), s) for s in np.arange(-5, 5.01, .1)]
        out.append(float(min(errs)[1]))
    return out  # gauche, droite, haut, bas


def _affine(offs):
    ol, orr, ot, ob = offs
    e = REF_EDGE
    sx = (W - 2 * e - ol - orr) / (W - 2 * e)
    sy = (H - 2 * e - ot - ob) / (H - 2 * e)
    return np.float32([[sx, 0, e + ol - e * sx], [0, sy, e + ot - e * sy]])


def follow(m, offs, border=0.):
    """Un calque du gabarit (dans le repère de Ganyu) posé sur cette carte : étiré d'un bord intérieur du cadre à
    l'autre."""
    return cv2.warpAffine(m.astype(np.float32), _affine(offs), (W, H), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=border)


def unfollow(img, offs):
    """L'inverse : la carte ramenée dans le repère de Ganyu."""
    return cv2.warpAffine(img, _affine(offs), (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)


def to_card(offs):
    """Coordonnées du repère de Ganyu → cette carte (x, y)."""
    a = _affine(offs)
    return (lambda x: int(round(a[0, 0] * x + a[0, 2]))), (lambda y: int(round(a[1, 1] * y + a[1, 2])))


# ------------------------------------------------------------------ gabarits

def gabarit_path(k):
    return P.MASQUES / f'gabarit-r1.{k}.png'


def _edge(rows):
    """Premier pixel hors du cadre, depuis le bord, sur chaque rangée ; la médiane."""
    return int(np.median([np.argmin(r) if not r.all() else len(r) for r in rows]))


def straight_frame(f, c=72):
    """Le cadre net : ses quatre côtés droits (le bord intérieur de chaque côté, la médiane le long de sa partie
    droite) ; ses coins (arrondi, encoche, étoile), un seul dessin pour le haut (le coin en haut à droite, en miroir
    à gauche : la goutte cache l'autre) et un pour le bas (la moyenne des deux, en miroir), bord lissé."""
    xl = _edge(f[250:700, :W // 2])
    xr = W - _edge(f[250:700, ::-1][:, :W // 2])
    yt = _edge(f[:H // 2, 220:470].T)
    yb = H - _edge(f[::-1][:H // 2, 220:470].T)
    out = ~box(xl, yt, xr, yb)
    tr = f[:c, W - c:].astype(np.float32)
    bot = (f[H - c:, W - c:].astype(np.float32) + f[H - c:, :c][:, ::-1]) / 2
    tr = cv2.GaussianBlur(tr, (0, 0), .8) > .5
    bot = cv2.GaussianBlur(bot, (0, 0), .8) > .5
    out[:c, W - c:] = tr
    out[:c, :c] = tr[:, ::-1]
    out[H - c:, W - c:] = bot
    out[H - c:, :c] = bot[:, ::-1]
    return out


def snap_frame(r1, f):
    """Le cadre du gabarit calé sur le trait de Ganyu : chaque côté droit va jusqu'au bord intérieur du trait
    (REF_EDGE) ; les coins suivent, décalés d'autant."""
    b = f > .5
    xl, yt = _edge(b[250:700, :W // 2]), _edge(b[:H // 2, 220:470].T)
    xr, yb = _edge(b[250:700, ::-1][:, :W // 2]), _edge(b[::-1][:H // 2, 220:470].T)
    e = REF_EDGE
    out = (~box(e, e, W - e, H - e)).astype(np.float32)
    c = 72
    for (ys, xs, dx, dy) in ((slice(0, c), slice(0, c), e - xl, e - yt), (slice(0, c), slice(W - c, W), xr - e, e - yt),
                             (slice(H - c, H), slice(0, c), e - xl, yb - e), (slice(H - c, H), slice(W - c, W), xr - e, yb - e)):
        moved = cv2.warpAffine(f, np.float32([[1, 0, dx], [0, 1, dy]]), (W, H), borderMode=cv2.BORDER_REPLICATE)
        out[ys, xs] = moved[ys, xs]
    return out


def hug(r1, f, c=72, r=4):
    """Les coins du cadre au pixel près : dans une bande de ±r pixels autour du bord du gabarit, chaque pixel est au
    trait s'il est au moins à mi-chemin de l'illustration qui le borde vers le creux du trait tout proche ;
    l'illustration va jusqu'au trait, d'un seul tenant depuis l'intérieur, le reste est au cadre."""
    img = r1.astype(np.float32)
    m = f > .5
    k = ell(2 * r + 1)
    inner = cv2.erode((~m).astype(np.uint8), k).astype(bool)
    band = cv2.dilate(m.astype(np.uint8), k).astype(bool) & ~cv2.erode(m.astype(np.uint8), k).astype(bool)
    # la couleur du trait : le creux de chaque rangée du côté gauche
    # (le plus sombre des pixels bruns, rouge > vert > bleu : pas un fond sombre bleu ou vert de l'illustration)
    xl = _edge(m[250:700, :W // 2])
    seg = img[250:700, xl - 7:xl + 7]
    brun = (seg[..., 0] > seg[..., 1] + 10) & (seg[..., 1] > seg[..., 2] + 10)
    cols = xl - 7 + np.argmin(np.where(brun, seg.mean(-1), 999), 1)
    line = np.median(img[np.arange(250, 700), cols], 0)
    # la couleur de l'illustration qui borde chaque pixel (moyenne locale de l'intérieur)
    wi = cv2.GaussianBlur(inner.astype(np.float32), (0, 0), 3) + 1e-6
    ill = cv2.GaussianBlur(img * inner[..., None], (0, 0), 3) / wi[..., None]
    # t : où en est chaque pixel entre l'illustration (0) et le trait (1) ; le trait des coins, plus fin, est plus
    # clair que celui des côtés : au trait, au moins à mi-chemin du creux du trait le plus proche
    span = line - ill
    t = ((img - ill) * span).sum(-1) / ((span * span).sum(-1) + 1e-6)
    t = np.where(band, np.clip(t, 0, 1.2), 0).astype(np.float32)
    creux = cv2.dilate(t, ell(7))
    trait = (creux > .35) & (t >= .5 * creux) & (np.linalg.norm(img - line, axis=-1) < 90)
    free = inner | (band & ~trait)
    n, lab = cv2.connectedComponents(free.astype(np.uint8), connectivity=4)
    keep = np.unique(lab[inner])
    traced = fill_small(~np.isin(lab, keep[keep > 0]), 20)
    # sans crochet ni entaille d'un pixel (pixels mêlés trait/illustration dans le creux des encoches)
    traced = cv2.medianBlur(traced.astype(np.uint8) * 255, 3) > 127
    out = m.copy()
    for ys, xs in ((slice(0, c), slice(0, c)), (slice(0, c), slice(W - c, W)), (slice(H - c, H), slice(0, c)),
                   (slice(H - c, H), slice(W - c, W))):
        out[ys, xs] = traced[ys, xs]
    return out


def ref_frame():
    """Le cadre de Ganyu, validé à l'œil (côtés calés sur le trait, coins tracés sur le trait par hug), gardé dans
    masques/gabarit-r1.cadre.png : le même pour toutes les R1 sauf les légendes, posé sur chacune par follow (là où
    l'illustration a la couleur du trait, le tracer carte par carte se tromperait)."""
    path = gabarit_path('cadre')
    if not path.exists():
        r1 = P.rgb(P.card(REF, 1))
        P.save_l(soft(hug(r1, snap_frame(r1, gabarits()['contour'])), .4), path)
    return P.load_l(path, P.CARD)


def _stack(ids):
    """Les cartes ramenées dans le repère de Ganyu."""
    out = np.zeros((len(ids), H, W, 3), np.uint8)
    for i, c in enumerate(ids):
        r1 = P.rgb(P.card(c, 1))
        out[i] = unfollow(r1, frame_offsets(r1))
    return out


def _median(st):
    st = st.astype(np.float32)
    med = np.median(st, 0)
    return med, (np.abs(st - med).sum(-1) < 40).mean(0)


def _parts(near):
    """Sur une médiane : stable (presque toutes les cartes y ont sa couleur), l'illustration (ce qui change, d'un
    seul tenant depuis le centre), le dehors (ce qui touche le bord) et les îlots (dans l'illustration)."""
    stable = cv2.morphologyEx((near > .5).astype(np.uint8), cv2.MORPH_CLOSE, ell(3)).astype(bool)
    _, lab = cv2.connectedComponents((~stable).astype(np.uint8), connectivity=4)
    inner = lab == lab[H // 2, W // 2]
    return stable, inner, ~fill(inner), fill(inner) & ~inner


def gabarits(force=False):
    """Personnages : le cadre (contour, d'où ref_frame), la goutte des PV, le bandeau du nom et la rareté. Relevés
    sur la médiane des R1 de personnage : là où presque toutes les cartes ont la même couleur que la médiane, c'est
    le gabarit ; l'illustration, elle, change d'une carte à l'autre.
    - contour : le reste de la carte, sauf la goutte ; sous la goutte, le coin en haut à droite en miroir ;
    - goutte : en haut à gauche, ce qui diffère du coin d'en face en miroir (sa pointe sur le cadre comprise), au
      pixel près sur les personnages du booster 1 (relevée le 2026-12-06 sur leurs images sans texte, retirées
      depuis : gardée telle quelle, --gabarits ne la refait pas) ;
    - bandeau, rareté : les îlots du gabarit à leur place.
    Gardés dans tools/.cache/masques/gabarit-r1.<calque>.png ; --gabarits les refait."""
    keys = ('contour', 'pv', 'nom', 'rarete')
    if not force and all(gabarit_path(k).exists() for k in keys):
        return {k: P.load_l(gabarit_path(k), P.CARD) for k in keys}
    ids = [c for c, d in cartes().items() if d == 'personnage']
    st = np.stack([np.asarray(Image.open(P.card(c, 1)).convert('RGBA').resize(P.CARD, Image.LANCZOS), np.int16)
                   for c in ids])
    med = np.median(st, 0)
    near = (np.abs(st[..., :3] - med[..., :3]).sum(-1) < 40).mean(0)
    alpha = med[..., 3] > 127
    rgb = med[..., :3]
    # stable : les fentes d'un pixel (contours des chiffres, décalés d'un pixel d'une carte à l'autre) refermées,
    # sinon l'illustration s'infiltre dans la goutte
    stable = cv2.morphologyEx((near > .5).astype(np.uint8), cv2.MORPH_CLOSE, ell(3)).astype(bool)
    _, lab = cv2.connectedComponents((~stable & alpha).astype(np.uint8), connectivity=4)
    raw_inner = lab == lab[H // 2, W // 2]
    inner = fill(raw_inner)
    frame = straight_frame(~inner | ~alpha)
    # la goutte : relevée une fois (2026-12-06, sur les images sans texte du booster 1, retirées depuis) : gardée
    pv = P.load_l(gabarit_path('pv'), P.CARD) > .5
    islands = inner & ~raw_inner & stable
    nom = fill(biggest(islands & box(150, 30, 560, 140)))
    nom = cv2.GaussianBlur(cv2.morphologyEx(nom.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
                           .astype(np.float32), (0, 0), .8) > .5
    lum, sat = rgb.mean(-1), rgb.max(-1) - rgb.min(-1)
    ink = islands & ((lum < 120) | (lum > 215)) & (sat < 60)
    rarete = fill(biggest(fill(ink & box(585, 890, 650, 935))))
    out = {'contour': soft(frame, .5), 'pv': soft(pv, .5), 'nom': soft(nom, .5), 'rarete': soft(rarete, .4)}
    for k, m in out.items():
        P.save_l(m, gabarit_path(k))
    print(f'gabarits des personnages refaits sur {len(ids)} cartes')
    return out


def _smooth(m, r=.7):
    return soft(cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)), r) > .5


def gabarits_cartes(force=False):
    """Actions, légendes, jetons : relevés sur la médiane des cartes de chaque disposition, ramenées dans le repère
    de Ganyu (gabarit-r1.<disposition>.<calque>.png) :
    - action : le coût (l'hexagone et son anneau beige, collé au cadre : ce qui est stable dans le coin, hors du
      cadre de Ganyu ; la couleur et le chiffre changent, bouchés), le bandeau, la première pastille ;
    - légende : son cadre (autres coins), le coût et la gemme, le bandeau (pointu), la première pastille ;
    - ce qui n'est que sur certaines cartes (TEMOINS) : les compteurs en bas à droite (rouleau, boucliers violet et
      doré), l'énergie sous le coût (hexagone gris, étoile dorée) ; chacun relevé sur les cartes qui l'ont (celles
      dont les bords ressemblent à ceux de l'exemple, et le milieu à sa couleur), gabarit-r1.<quoi>-<nom>.png (sa
      médiane, en couleur) et .forme.png (là où ces cartes ont toutes la même couleur ; le chiffre bouché)."""
    keys = [f'{d}.{k}' for d, ks in (('action', ('pv', 'nom', 'pastille')),
                                     ('legende', ('cadre', 'pv', 'nom', 'pastille'))) for k in ks]
    noms = [f'{t}-{n}' for t, (_, ex, _) in TEMOINS.items() for n in ex]
    keys += [f'{n}.forme' for n in noms]
    if not force and all(gabarit_path(k).exists() for k in keys):
        out = {k: P.load_l(gabarit_path(k), P.CARD) for k in keys}
        for n in noms:
            out[n] = np.asarray(Image.open(gabarit_path(n)), np.float32)
        return out
    cs = cartes()
    out = {}
    frame = ref_frame() > .5
    for d in ('action', 'legende'):
        ids = [c for c, x in cs.items() if x == d]
        med, near = _median(_stack(ids))
        stable, inner, outside, islands = _parts(near)
        if d == 'legende':
            cadre = straight_frame(outside)
            out[f'{d}.cadre'] = soft(cadre, .5)
        else:
            cadre = frame
        hors = cv2.dilate(cadre.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        coin = box(0, 0, 200, 260 if d == 'legende' else 170)
        pv = keep_parts(((outside & ~hors) | islands) & coin, lambda x, y, w, h, a: a > 300 and x + w < 160)  # pas le bout du bandeau
        out[f'{d}.pv'] = soft(_smooth(fill(pv)), .5)
        out[f'{d}.nom'] = soft(_smooth(fill(biggest(islands & box(120, 30, 540, 140)))), .5)
        out[f'{d}.pastille'] = soft(_smooth(fill(biggest(islands & box(520, 40, 660, 80)))), .5)
    ids = [c for c, x in cs.items() if x != 'personnage']
    st = _stack(ids)
    for t, ((x0, y0, x1, y1), exemples, seuil) in TEMOINS.items():
        crops = st[:, y0:y1, x0:x1]
        edges = [cv2.Canny(cv2.cvtColor(c, cv2.COLOR_RGB2GRAY), 60, 140) > 0 for c in crops]
        near_edges = [cv2.dilate(e.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) for e in edges]
        h, w = y1 - y0, x1 - x0
        def centre(c, gris):
            """La couleur du milieu : ses pixels colorés (sans le chiffre blanc ni son contour), ou tous pour un
            dessin gris."""
            px = c[h // 4:3 * h // 4, w // 4:3 * w // 4].reshape(-1, 3).astype(np.float32)
            col = px[px.max(1) - px.min(1) > 40]
            return np.median(px if gris or len(col) < 20 else col, 0)
        pris = np.zeros(len(ids), bool)  # chaque carte dans un seul groupe (le premier exemple qui lui ressemble)
        for n, ex in exemples.items():
            i = ids.index(ex)
            sim = np.array([(edges[i] & d).sum() / edges[i].sum() for d in near_edges])
            px = crops[i][h // 4:3 * h // 4, w // 4:3 * w // 4].reshape(-1, 3).astype(np.int16)
            gris = (px.max(1) - px.min(1) > 40).mean() < .2
            same = np.array([np.abs(centre(c, gris) - centre(crops[i], gris)).sum() < 90 for c in crops])
            grp = np.where((sim >= seuil) & same & ~pris)[0]
            pris[grp] = True
            med, near = _median(crops[grp])
            full = np.zeros((H, W, 3), np.uint8)
            full[y0:y1, x0:x1] = med.astype(np.uint8)
            Image.fromarray(full).save(gabarit_path(f'{t}-{n}'))
            m = np.zeros((H, W), bool)
            m[y0:y1, x0:x1] = fill(biggest(near > .6))
            out[f'{t}-{n}.forme'] = soft(_smooth(m), .5)
            out[f'{t}-{n}'] = full.astype(np.float32)
            print(f'{t} {n} : relevé sur {len(grp)} cartes')
    for k in keys:
        P.save_l(out[k], gabarit_path(k))
    return out


# ------------------------------------------------------------------ ce qui change d'une carte à l'autre

def ringed(m, r1, light, frac):
    """Les morceaux de m dont le liseré (~2 px tout autour) est surtout light (cernés de foncé, ou de blanc)."""
    k, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8))
    keep = []
    for i in range(1, k):
        x, y, bw, bh, a = st[i]
        sl = (slice(max(y - 3, 0), y + bh + 3), slice(max(x - 3, 0), x + bw + 3))
        c = lab[sl] == i
        ring = cv2.dilate(c.astype(np.uint8), ell(5)).astype(bool) & ~c
        if light[sl][ring].mean() >= frac:
            keep.append(i)
    return np.isin(lab, keep)


def icons(r1, zone, frame, fx):
    """Les icônes du coin et leurs légendes, blanches cernées de gris foncé. Leur blanc : l'encre blanche neutre
    cernée de foncé, en morceaux de la taille d'une icône (pas un ciel pâle, une forme blanche de l'illustration),
    dans la colonne des icônes. Morceaux réunis, petits trous bouchés,
    gardés en colonne (centrés sur celle des icônes, l'un sous l'autre depuis le haut, pas plus de 45 px d'écart),
    puis leur contour foncé (~2 px)."""
    lum, sat = lum_sat(r1)
    wi = (lum > 170) & (sat < 28) & zone & ~frame
    wi = ringed(keep_parts(wi & box(fx(572), 0, fx(652), H), lambda x, y, w, h, a: a >= 3 and w <= 70 and h <= 70),
                r1, lum < 150, .5)
    g = fill_small(cv2.morphologyEx(wi.astype(np.uint8), cv2.MORPH_CLOSE, ell(5)).astype(bool), 150)
    g = keep_parts(g, lambda x, y, w, h, a: a >= 15)
    # en colonne : groupes (morceaux à moins de ~5 px les uns des autres), centrés sur la colonne, de haut en bas
    k, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(g.astype(np.uint8), ell(9)))
    top, bottom = np.where(zone.any(1))[0][[0, -1]]
    keep, last = [], top
    for i in sorted(range(1, k), key=lambda i: st[i, 1]):
        x, y, bw, bh, a = st[i]
        if not fx(580) <= x + bw / 2 <= fx(645):
            continue
        if y - last > 45:
            break
        keep.append(i)
        last = max(last, y + bh)
    g &= np.isin(lab, keep)
    return cv2.dilate(g.astype(np.uint8), ell(5)).astype(bool) & ~frame


EPEE_REF, EPEE_BOITE, EPEE_SEUIL = 'GCG02B-C022', (588, 170, 655, 236), .65


def epee_gabarit(force=False):
    """L'icône des épées croisées (单手剑) : l'épée de derrière est imprimée en blanc translucide (45 % dans l'icône
    du jeu, UI_Gcg_Tag_Weapon_Sword), où icons() ne voit pas d'encre blanche : le holo passait à travers (relevé le
    2026-12-09, « une sword pas remplie »). Relevée une fois sur Xingqiu R1 (EPEE_REF) : sa forme pleine (blanc et
    contour foncé, trous bouchés) et sa clarté, pour la chercher sur les autres cartes (epee).
    masques/gabarit-r1.epee.png (forme) et gabarit-r1.epee.lum.png."""
    pf, pl = gabarit_path('epee'), gabarit_path('epee.lum')
    if not force and pf.exists() and pl.exists():
        return P.load_l(pf) > .5, P.load_l(pl) * 255
    x0, y0, x1, y1 = EPEE_BOITE
    r1 = P.rgb(P.card(EPEE_REF, 1))[y0:y1, x0:x1]
    lum, sat = lum_sat(r1)
    m = ((lum > 170) & (sat < 28)) | (lum < 110)
    f = biggest(fill(cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, ell(3)).astype(bool)))
    P.save_l(f.astype(np.float32), pf)
    P.save_l(lum / 255, pl)
    return f, lum


def epee(r1, frame):
    """Les épées croisées entières, l'épée translucide comprise, là où la carte les a (corrélation de sa clarté avec
    le gabarit, sur la seule forme, dans la colonne des icônes : 0,72 à 1 sur les 17 personnages à l'épée, au plus
    0,56 pour les autres armes, posées au même endroit) ; rien sinon."""
    f, lum = epee_gabarit()
    m = cv2.dilate(f.astype(np.uint8), ell(3))
    zx, zy = 550, 30
    reg = r1.astype(np.float32).mean(-1)[zy:430, zx:W]
    s = cv2.matchTemplate(reg, lum.astype(np.float32), cv2.TM_CCOEFF_NORMED, mask=m.astype(np.float32))
    s[~np.isfinite(s)] = -1
    _, sc, _, (x, y) = cv2.minMaxLoc(s)
    out = np.zeros((H, W), bool)
    if sc >= EPEE_SEUIL:
        out[zy + y:zy + y + m.shape[0], zx + x:zx + x + m.shape[1]] = m > 0
    return out & ~frame


def text_rect(r1, fx, fy):
    """Le rectangle du texte (le voile blanc) : chaque bord est là où la carte s'éclaircit d'un coup sur toute sa
    longueur (pas l'écart à l'illustration : sur une illustration pâle, le voile en diffère à peine), puis calé sur
    l'ombre foncée d'un pixel qui le borde (comprise, comme sur Ganyu : 40, 636, 647, 890). Son haut change avec la
    longueur du texte, son bas et ses côtés d'une carte à l'autre (à 1 ou 2 px près, sans suivre le cadre) ; il est
    moins large quand un compteur est à sa droite."""
    lum = r1.astype(np.float32).mean(-1)
    xa, xb = fx(60), fx(520)

    def step(prof_in, prof_out, lo, hi):
        """Le pas (du dehors vers le dedans du voile) le plus net, puis le creux de l'ombre à ±3 px."""
        e = lo + int(np.argmax([((prof_in(v) - prof_out(v)) > 6).mean() for v in range(lo, hi)]))
        return e
    y0 = step(lambda y: lum[y + 1:y + 4, xa:xb].mean(0), lambda y: lum[y - 3:y, xa:xb].mean(0), fy(520), fy(860))
    y1 = step(lambda y: lum[y - 3:y, xa:xb].mean(0), lambda y: lum[y + 1:y + 4, xa:xb].mean(0), fy(840), fy(905))
    ya, yb = y0 + 12, y1 - 8
    x1 = step(lambda x: lum[ya:yb, x - 3:x].mean(1), lambda x: lum[ya:yb, x + 1:x + 4].mean(1), fx(500), fx(652))
    x0 = step(lambda x: lum[ya:yb, x + 1:x + 4].mean(1), lambda x: lum[ya:yb, x - 3:x].mean(1), fx(34), fx(60))
    rows, cols = lum[:, xa:xb].mean(1), lum[ya:yb].mean(0)
    dip = lambda prof, e: e - 3 + int(np.argmin(prof[e - 3:e + 4]))
    x0, y0, x1, y1 = dip(cols, x0), dip(rows, y0) - 1, dip(cols, x1) + 1, dip(rows, y1)
    rect = np.zeros((H, W), np.uint8)
    rad = 10
    cv2.rectangle(rect, (x0 + rad, y0), (x1 - rad, y1), 1, -1)
    cv2.rectangle(rect, (x0, y0 + rad), (x1, y1 - rad), 1, -1)
    for cx, cy in ((x0 + rad, y0 + rad), (x1 - rad, y0 + rad), (x0 + rad, y1 - rad), (x1 - rad, y1 - rad)):
        cv2.circle(rect, (cx, cy), rad, 1, -1, cv2.LINE_AA)
    return rect.astype(bool), (x0, y0, x1, y1)


def bottom_line(r1, y_top, fx, fy, rarete, x0=486, x1=604):
    """Les caractères de la ligne du bas entre x0 et x1 (le numéro, par défaut), un par un : gris foncé cernés de
    blanc (leur liseré, ~2 px, en fait partie), seulement les morceaux tout entiers dans la hauteur de la ligne ;
    petits trous bouchés."""
    lum, sat = lum_sat(r1)
    zone = box(fx(x0), y_top + 3, fx(x1), fy(H - REF_EDGE) + 3)
    dark = (lum < 140) & (sat < 70) & zone & ~rarete
    ligne = ringed(keep_parts(dark, lambda x, y, w, h, a: a >= 3 and h <= 18), r1, (lum > 185) & (sat < 60), .4)
    rows = ligne.sum(1).astype(np.float32)
    c = int(np.argmax(np.convolve(rows, np.ones(13), 'same')))
    ligne = keep_parts(ligne, lambda x, y, w, h, a: y >= c - 9 and y + h <= c + 10)
    ligne = cv2.dilate(ligne.astype(np.uint8), ell(5)).astype(bool) & zone & ~rarete
    ligne = fill_small(cv2.morphologyEx(ligne.astype(np.uint8), cv2.MORPH_CLOSE, ell(3)).astype(bool), 40)
    return keep_parts(ligne, lambda x, y, w, h, a: a >= 10)


def marques(force=False):
    """Les marques (©miHoYo ©SHININGSOUL) : imprimées au même endroit sur toutes les cartes (sans suivre le cadre,
    comme le rectangle du texte) ; leurs caractères cherchés sur chaque R1 (bottom_line), gardés là où la plupart
    des cartes les trouvent (un trait de l'illustration sous une carte ne compte pas) : gabarit-r1.marques.png."""
    path = gabarit_path('marques')
    if not force and path.exists():
        return P.load_l(path, P.CARD)
    acc, n = np.zeros((H, W), np.float32), 0
    for cid in cartes():
        r1 = P.rgb(P.card(cid, 1))
        fx, fy = to_card(frame_offsets(r1))
        y1 = text_rect(r1, fx, fy)[1][3]
        acc += bottom_line(r1, y1, lambda x: x, fy, np.zeros((H, W), bool), 50, 262)
        n += 1
    m = _smooth(fill_small(acc / n > .5, 40), .5)
    P.save_l(soft(m, .35), path)
    print(f'marques relevées sur {n} cartes')
    return soft(m, .35)


def pastilles(al, tpl, med, pitch):
    """Les pastilles du type de carte, en haut à droite (dans le repère de Ganyu) : 1 à 3 l'une sous l'autre, calées
    à droite, leur largeur suit le texte. Chacune : là où ses bords haut et bas (le liseré et le trait doré, sans le
    texte) ressemblent à ceux de la première pastille du gabarit, depuis la droite ; son bout gauche est celui du
    gabarit, décalé d'autant."""
    t = tpl > .5
    ys, xs = np.where(t)
    yt, yb, xl, xr = ys.min(), ys.max(), xs.min(), xs.max()
    rows = np.r_[yt:yt + 6, yb - 5:yb + 1]
    full = np.where(t.sum(0) >= t.sum(0).max() - 1)[0]  # la partie droite (pleine hauteur)
    xs0, xs1 = full.min(), full.max()
    lum = lambda im: im.astype(np.float32) @ np.array([.3, .59, .11], np.float32)
    # le profil clair / sombre d'une colonne de la pastille (trait, liseré blanc, fond doré, en haut et en bas), comparé
    # par corrélation : pas par la couleur, qui change assez d'une carte à l'autre (éclairage, agrandissement) pour que
    # des pastilles soient prises à moitié ou pas du tout (vu le 2026-12-07 : Paimon, les armes, les artefacts)
    bord = np.r_[yt:yt + 3, yb - 2:yb + 1]  # le seul bord, pour la longueur : l'icône de certaines (特技) touche les autres

    def match(img, dy, rows=rows):
        ref = lum(med)[rows][:, xs0 + 3:xs1 - 2].mean(1)
        ref = (ref - ref.mean()) / ref.std()
        cols = np.arange(xs1 - 2, xl - 80, -1)
        v = lum(img)[rows + dy][:, cols]
        v -= v.mean(0)
        s = v.std(0)
        ncc = (v * ref[:, None]).mean(0) / (s + 1e-3)
        return cols, (ncc > .6) & (s > 12), ncc  # (s : du contraste, pas un fond uni)

    def left_end(ok, cols):
        gap, end = 0, None
        for x, o in zip(cols, ok):
            if o:
                end, gap = x, 0
            else:
                gap += 1
                if gap > 5:
                    break
        return end
    tl = left_end(*match(med, 0, bord)[1::-1])  # sur le gabarit lui-même
    out = np.zeros((H, W), bool)
    X = np.arange(W)[None, :]
    prev = -pitch
    for k in range(3):
        cand = []
        # chacune à ~pitch px de la précédente ; seule, la première est plus bas (centrée sur la place de deux)
        for dy in (range(-3, 24) if k == 0 else range(prev + pitch - 3, prev + pitch + 4)):
            cols, ok, ncc = match(al, dy)
            cand.append((ok[:20].mean(), ncc[:20].mean(), dy))
        score, _, dy = max(cand)
        if score < .6:
            break
        prev = dy
        # la longueur : à un pixel près en hauteur (une pastille calée d'un pixel trop haut ou bas était prise à moitié)
        ok = np.logical_or.reduce([match(al, dy + e, r)[1] for e in (-1, 0, 1) for r in (rows, bord)])
        end = left_end(ok, cols)
        dx = end - tl
        right = t & (X >= max(tl, end))
        cap = np.roll(t & (X < tl + 1), dx, axis=1)
        band = np.zeros_like(t)
        if dx < 0:
            band[t[:, xs1 - 5]] = True
            band &= (X >= end) & (X <= tl)
        out |= np.roll(right | cap | band, dy, axis=0)
    return out


def temoin(al, g, t):
    """Ce qui n'est que sur certaines cartes (TEMOINS : un compteur, l'énergie), dans le repère de Ganyu : le
    gabarit dont la carte a les couleurs sur presque toute sa forme (le chiffre à part), s'il y en a un."""
    best, out = .5, np.zeros((H, W), np.float32)
    for n in TEMOINS[t][1]:
        f = g[f'{t}-{n}.forme']
        core = cv2.erode((f > .5).astype(np.uint8), ell(5)).astype(bool)
        s = (np.abs(al.astype(np.float32) - g[f'{t}-{n}']).sum(-1) < 40)[core].mean()
        if s > best:
            best, out = s, f
    return out


def banner_score(al, forme, med):
    """La part d'un gabarit (bandeau, coût ; sans son bord) où la carte a la couleur de la médiane des actions : ~0
    sans, plus de 0,3 avec (son texte, son chiffre changent)."""
    core = cv2.erode((forme > .5).astype(np.uint8), ell(5)).astype(bool)
    return (np.abs(al.astype(np.float32) - med).sum(-1) < 40)[core].mean()


OBJETS = ('arme', 'artefact', 'objet', 'technique')  # catégories du catalogue traitées comme le personnage
BIREFNET = P.CACHE / 'personnages' / 'birefnet'  # BiRefNet sur la carte (<carte>(<rareté>).png), là où isnetis rate


def objets():
    """Les cartes (numéros) dont la catégorie est dans OBJETS."""
    src = (P.ROOT / 'js' / 'catalog.js').read_text(encoding='utf-8')
    return {c for c, cat in re.findall(r'\["(GCG[^"]*)","[^"]*","[^"]*","[^"]*","([^"]*)"', src) if cat in OBJETS}


def voile(m):
    """Un détourage raté : isnetis rend alors un voile gris sur toute la carte (beaucoup de pixels à moitié pris, presque
    aucun franchement pris) au lieu d'un masque net, ou prend presque toute la carte (plus de 85 %)."""
    pris = (m > .5).mean()
    return pris > .85 or (pris > .3 and (m > .95).mean() < .5 * pris)


def birefnet(cid, g):
    """BiRefNet sur la carte (gardé dans BIREFNET) : il prend mieux le premier plan qu'isnetis (objets, personnages
    sur un décor chargé). Plusieurs Go par processus : à calculer d'avance dans un seul (precalcul_birefnet)."""
    f = BIREFNET / f'{cid}({g}).png'
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        m = P.birefnet(Image.open(P.card(cid, g)).convert('RGB'))
        Image.fromarray((np.clip(m, 0, 1) * 255).astype(np.uint8)).save(f)
    return P.load_l(f, P.CARD)


def precalcul_birefnet(paires):
    """Calcule ici, l'un après l'autre, les BiRefNet qui manquent (paires (carte, rareté)), avant les processus."""
    manque = [(c, g) for c, g in paires if not (BIREFNET / f'{c}({g}).png').exists()]
    for i, (c, g) in enumerate(manque, 1):
        birefnet(c, g)
        print(f'\rBiRefNet {i}/{len(manque)}', end='', flush=True)
    if manque:
        print()


# ------------------------------------------------------------------ le personnage, le même pour R1, R2 et R3

COMMUN = P.CACHE / 'personnages' / 'commun'  # <carte>.png : le personnage dans le repère de la R3 (sinon R2, sinon R1)
R3_AUTO = P.CACHE / 'personnages' / 'textes-bouches'  # détourages des R3 sur la carte aux textes bouchés (masques.seg_34)
RETOUCHES = Path(__file__).with_name('retouches-perso.json')  # compléments tracés à la main (pieds, semelles…)


def repere(cid):
    """La rareté dans le repère de laquelle le personnage commun est gardé : la R3 (son illustration va jusqu'au bord et
    son détourage voit sous le texte), sinon la R2, sinon la R1."""
    return next(g for g in (3, 2, 1) if P.card(cid, g).exists())


def _zone_perso(cid, g):
    """Où chercher les points pour recaler le personnage de la rareté g : son détourage, élargi (None s'il est raté)."""
    f = R3_AUTO / f'{cid}(3).png' if g == 3 else P.CACHE / 'personnages' / f'{cid}({g}).png'
    if not f.exists():
        return None
    m = P.load_l(f, P.CARD)
    if not .03 < (m > .5).mean() < .85:  # (un détourage un peu flou suffit : il ne sert qu'à choisir les points)
        return None
    return cv2.dilate(((m > .5) * 255).astype(np.uint8), ell(31))


def recale(cid, a, b, m):
    """m (repère de la rareté a) dans le repère de la rareté b, recalé sur le personnage (les points pris dans son
    détourage, sur les deux cartes : l'illustration peut être décalée par rapport au cadre d'une rareté à l'autre) ;
    None si le recalage a échoué (trop peu de points)."""
    if a == b:
        return m
    ra, rb = P.rgb(P.card(cid, a)), P.rgb(P.card(cid, b))
    za, zb = _zone_perso(cid, a), _zone_perso(cid, b)
    h = P.homography(ra, rb, za, zb) if za is not None and zb is not None else np.eye(3)
    s = np.sqrt(abs(np.linalg.det(h[:2, :2])))
    if not (.85 < s < 1.18 and np.abs(h[:2, 2]).max() < 90 and np.abs(h[2, :2]).max() < 1e-3):
        h = np.eye(3)  # aberrant (trop peu de points sur le personnage) : le recalage sur toute la carte
    if np.allclose(h, np.eye(3)):
        h = P.homography(ra, rb)
    return None if np.allclose(h, np.eye(3)) else cv2.warpPerspective(m, h, P.CARD)


def _isnetis(cid, g):
    return P.load_l(P.CACHE / 'personnages' / f'{cid}({g}).png', P.CARD)


def birefnet_r2_requis(cid, dispo):
    """La R2 a besoin de BiRefNet : objets ; actions et légendes dont le détourage isnetis est un voile."""
    return P.card(cid, 2).exists() and (cid in _objets() or (dispo in ('action', 'legende') and voile(_isnetis(cid, 2))))


def perso_r2(cid, dispo, m1):
    """Le personnage vu sur la R2 (m1 : celui de la R1, dans son repère)."""
    m = _isnetis(cid, 2)
    w1 = recale(cid, 1, 2, m1) if not voile(m1) else None
    w1 = w1 if w1 is not None else np.zeros_like(m)
    if cid in _objets():
        # armes, artefacts, objets, techniques : traités comme le personnage (sans effet dessus), BiRefNet les prend
        return np.maximum.reduce([m if not voile(m) else np.zeros_like(m), birefnet(cid, 2), w1])
    pris, pris1 = (m > .5).mean(), (w1 > .5).mean()
    # (ou net mais très au-delà du personnage de la R1 : Paimon et la bulle du décor derrière elle)
    if dispo in ('action', 'legende') and (voile(m) or (pris > .5 and pris > 2 * pris1 + .1)):
        # isnetis a pris tout le décor (l'arche derrière le masque de renard, le tourbillon des résonances) : BiRefNet,
        # qui prend mieux le premier plan, uni au personnage de la R1
        return np.maximum(birefnet(cid, 2), w1)
    return m


def retouches(cid, m, ref):
    """Les compléments donnés à la main (RETOUCHES, repère de la rareté ref, 688 × 960 ; demandé le 2026-12-07 : les
    pieds que la détection laisse) : « remplir », des points [x, y, tolérance] d'où la zone de même couleur est ajoutée ;
    « grabcut », des rectangles [x0, y0, x1, y1] où GrabCut complète le personnage ; « ajouter » / « retirer », des
    polygones [[x, y], …]."""
    import json
    if not RETOUCHES.exists():
        return m
    r = json.loads(RETOUCHES.read_text(encoding='utf-8')).get(cid)
    if not r:
        return m
    m = m.copy()
    rgb = P.rgb(P.card(cid, ref))
    for pt in r.get('remplir', []):
        x, y, tol = (pt + [10])[:3]
        mask = np.zeros((H + 2, W + 2), np.uint8)
        cv2.floodFill(rgb.copy(), mask, (int(x), int(y)), 0, (tol,) * 3, (tol,) * 3, 4 | cv2.FLOODFILL_MASK_ONLY | (255 << 8))
        zone = cv2.dilate(mask[1:-1, 1:-1], ell(5)) > 0  # avec le trait qui la cerne
        m[zone] = 1
    for x0, y0, x1, y1 in r.get('grabcut', []):
        # GrabCut : les couleurs du personnage et du décor apprises sur toute la carte (le masque tel quel), seul ce
        # rectangle peut changer ; ce qu'il y trouve du personnage est ajouté (des jambes sous le texte, des bottes)
        lab = np.where(m > .5, cv2.GC_FGD, cv2.GC_BGD).astype(np.uint8)
        lab[y0:y1, x0:x1] = np.where(m[y0:y1, x0:x1] > .5, cv2.GC_PR_FGD, cv2.GC_PR_BGD)
        cv2.grabCut(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), lab, None, np.zeros((1, 65)), np.zeros((1, 65)), 6,
                    cv2.GC_INIT_WITH_MASK)
        fg = np.isin(lab[y0:y1, x0:x1], (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.float32)
        m[y0:y1, x0:x1] = np.maximum(m[y0:y1, x0:x1], fg)
    for cle, v in (('ajouter', 1), ('retirer', 0)):
        for poly in r.get(cle, []):
            z = np.zeros((H, W), np.uint8)
            cv2.fillPoly(z, [np.int32(poly)], 1)
            m[z > 0] = v
    return m


def commun(cid, dispo, refaire=False):
    """Le personnage de la carte (demandé le 2026-12-07 : le même calque pour la R1, la R2 et la R3), dans le repère de
    la R3 (repere) : le masque de la R3 édité dans l'outil s'il y en a un ; sinon l'union du détourage de la R3 aux
    textes bouchés (les jambes sous le texte) et de celui de la R2 (perso_r2), chacun s'il n'est pas raté ; la R1 seule
    si la carte n'a ni R2 ni R3 ; puis les retouches à la main. Avant tout cela, le calque « Personnage » dessiné sur la
    R3 (dessine_r3), s'il y en a un. Gardé dans COMMUN."""
    f = COMMUN / f'{cid}.png'
    if f.exists() and not refaire:
        return P.load_l(f, P.CARD)
    ref = repere(cid)
    d3 = dessine_r3(cid) if ref == 3 else None
    if d3 is not None:  # le personnage dessiné à la main sur la R3 fait foi, tel quel (sans retouches)
        f.parent.mkdir(parents=True, exist_ok=True)
        P.save_l(d3, f)
        return d3
    m1 = _isnetis(cid, 1)
    if cid in _objets():
        m1 = np.maximum(m1 if not voile(m1) else 0, birefnet(cid, 1))
    if edited_r3(cid):
        m = P.load_l(P.MASQUES / f'{cid}(3).perso.png', P.CARD)
    else:
        parts = []
        if P.card(cid, 2).exists():
            w = recale(cid, 2, ref, perso_r2(cid, dispo, m1))
            if w is not None:
                parts.append(w)
        a3 = R3_AUTO / f'{cid}(3).png'
        if ref == 3 and a3.exists():
            m3 = P.load_l(a3, P.CARD)
            pris, pris1 = (m3 > .5).mean(), (m1 > .5).mean()
            if not voile(m3) and not (dispo in ('action', 'legende') and pris > .5 and pris > 2 * pris1 + .1):
                parts.append(m3)
        if not parts:
            w = recale(cid, 1, ref, m1) if not voile(m1) else None
            parts.append(w if w is not None else np.zeros((H, W), np.float32))
        m = np.maximum.reduce(parts)
    m = retouches(cid, m, ref)
    f.parent.mkdir(parents=True, exist_ok=True)
    P.save_l(m, f)
    return m


def recale_fin(cid, a, b, m):
    """m (repère de la rareté a) dans celui de la rareté b, recalé au pixel près sur l'illustration (ECC affine, sur le
    personnage et autour, au-dessus du texte) ; None s'il échoue ou s'il est aberrant. Pour le personnage dessiné à la
    main (dessine_r3) : recale, sur des points, le décalait de quelques pixels (relevé le 2026-12-09 sur Noëlle R2)."""
    if a == b:
        return m
    gris = lambda g: cv2.GaussianBlur(cv2.cvtColor(P.rgb(P.card(cid, g)), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255, (0, 0), 1.5)
    zone = cv2.dilate((m > .5).astype(np.uint8), np.ones((25, 25), np.uint8))
    zone[int(H * .66):] = 0  # (le texte : sur l'illustration en R3, dans son cadre en R1 / R2)
    try:
        _, w = cv2.findTransformECC(gris(a), gris(b), np.eye(2, 3, dtype=np.float32), cv2.MOTION_AFFINE,
                                    (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 300, 1e-6), zone, 5)
    except cv2.error:
        return None
    s = np.sqrt(abs(np.linalg.det(w[:, :2])))
    if not (.95 < s < 1.05 and np.abs(w[:, 2]).max() < 40):
        return None
    return cv2.warpAffine(m, w, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)


def perso(cid, dispo, g=1, refaire=False):
    """Le calque perso de la rareté g : le personnage commun recalé ; si le recalage échoue, le détourage de la carte.
    Le personnage dessiné sur la R3 est recalé au pixel près (recale_fin)."""
    c = commun(cid, dispo, refaire)
    m = recale_fin(cid, 3, g, c) if dessine_r3(cid) is not None else None
    if m is None:
        m = recale(cid, repere(cid), g, c)
    if m is None:
        m = _isnetis(cid, g)
        if cid in _objets():
            m = np.maximum(m if not voile(m) else 0, birefnet(cid, g))
    return m


# ------------------------------------------------------------------ les calques d'une carte

def layers(cid, dispo):
    r1 = P.rgb(P.card(cid, 1))
    a = alpha_of(cid).astype(np.float32)
    offs = frame_offsets(r1)
    fx, fy = to_card(offs)
    al = unfollow(r1, offs)
    g = gabarits()
    gc = gabarits_cartes()
    cadre_doux = follow(gc['legende.cadre'] if dispo == 'legende' else ref_frame(), offs, 1.)
    cadre = cadre_doux > .5

    rect, (x0, y0, x1, y1) = text_rect(r1, fx, fy)
    rarete = follow(g['rarete'], offs)
    ligne = bottom_line(r1, y1, fx, fy, cv2.dilate((rarete > .3).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool))
    texte = np.maximum.reduce([rect.astype(np.float32), soft(ligne, .35), marques(), rarete])

    zero = np.zeros((H, W), np.float32)
    if dispo == 'personnage':
        pv = follow(g['pv'], offs)
        nom = follow(g['nom'], offs)
        ic = soft(icons(r1, box(fx(560), fy(35), fx(657), fy(420)), cadre, fx) | epee(r1, cadre), .6)
    else:
        # les jetons n'ont (presque) pas de coût ; les invocations ont le bandeau et les pastilles des actions, les autres
        # (états, réactions) leur nom dans le texte
        modele = 'legende' if dispo == 'legende' else 'action'
        bandeau = dispo != 'jeton' or banner_score(al, gc['action.nom'], unfollow_med('action')) > .2
        cout = dispo != 'jeton' or banner_score(al, gc['action.pv'], unfollow_med('action')) > .4  # quelques jetons ont un coût
        pv = np.maximum(follow(gc[f'{modele}.pv'], offs) if cout else zero, follow(temoin(al, gc, 'energie'), offs))
        nom = follow(gc[f'{modele}.nom'], offs) if bandeau else zero
        ic = follow(temoin(al, gc, 'compteur'), offs)
        if bandeau:
            ic = np.maximum(ic, soft(follow(pastilles(al, gc[f'{modele}.pastille'], unfollow_med(modele), PAS[modele]), offs) > .5, .5))
    out = {
        'fond': a,  # toute la carte : les autres calques se posent dessus et y cachent l'effet
        'perso': perso(cid, dispo, 1, refaire=True) * a,
        'texte': texte * a,
        'contour': np.maximum(cadre_doux, 1 - a),
        'pv': pv * a,
        'nom': nom * a,
        'icones': ic * a,
    }
    return out, r1


_meds = {}


def unfollow_med(dispo):
    """La médiane des cartes d'une disposition dans le repère de Ganyu (pour les pastilles), gardée en
    gabarit-r1.<disposition>.mediane.png."""
    if dispo not in _meds:
        f = gabarit_path(f'{dispo}.mediane')
        if not f.exists():
            ids = [c for c, x in cartes().items() if x == dispo]
            Image.fromarray(_median(_stack(ids))[0].astype(np.uint8)).save(f)
        _meds[dispo] = np.asarray(Image.open(f), np.float32)
    return _meds[dispo]


def holo(ls):
    """Où va le holo : le fond, là où rien n'est posé dessus."""
    m = ls['fond'].copy()
    for k in CALQUES[1:]:
        m *= 1 - ls[k]
    return m


def has_layers(cid):
    return all(out_path(cid, k).exists() for k in CALQUES)


def load(cid):
    return {k: P.load_l(out_path(cid, k), P.CARD) for k in CALQUES}


COULEURS = {'fond': (80, 200, 255), 'perso': (255, 80, 200), 'texte': (255, 214, 10), 'contour': (255, 170, 0),
            'pv': (255, 60, 60), 'nom': (120, 255, 120), 'icones': (170, 120, 255)}


def planche(ls, r1):
    tiles = [r1]
    for k in CALQUES:
        t = r1.astype(np.float32) * .45 + np.array(COULEURS[k]) * ls[k][..., None] * .55
        tiles.append(np.clip(t, 0, 255).astype(np.uint8))
    t = r1.astype(np.float32) * .45 + np.array((255, 255, 0)) * holo(ls)[..., None] * .55
    tiles.append(np.clip(t, 0, 255).astype(np.uint8))
    tiles = [cv2.resize(t, (W // 2, H // 2), interpolation=cv2.INTER_AREA) for t in tiles]
    return np.concatenate([np.concatenate(tiles[i:i + 3], 1) for i in (0, 3, 6)], 0)


_objets_cache = None


def _objets():
    global _objets_cache
    if _objets_cache is None:
        _objets_cache = objets()
    return _objets_cache


save = P.save_l  # (écrit avec nouvelles tentatives)


def one(args):
    cid, dispo, sheet = args
    ls, r1 = layers(cid, dispo)
    for k, m in ls.items():
        save(m, out_path(cid, k))
    if sheet:
        import tempfile
        f = Path(tempfile.gettempdir()) / f'{cid}(1).calques.jpg'
        Image.fromarray(planche(ls, r1)).save(f, quality=88)
        return str(f)
    return cid


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    cs = cartes()
    ids = args or sorted(cs)
    gabarits('--gabarits' in sys.argv)
    gabarits_cartes('--gabarits' in sys.argv)
    marques('--gabarits' in sys.argv)
    epee_gabarit('--gabarits' in sys.argv)
    for d in ('action', 'legende'):
        unfollow_med(d)
    doux = '--doux' in sys.argv
    if doux:
        import masques
        masques.gentle()
    precalcul_birefnet([(c, 1) for c in ids if c in _objets()] + [(c, 2) for c in ids if birefnet_r2_requis(c, cs[c])])
    sheet = '--planche' in sys.argv
    jobs = [(c, cs[c], sheet) for c in ids]
    if len(jobs) > 4:
        from multiprocessing import Pool
        with Pool(2 if doux else None) as pool:
            for i, r in enumerate(pool.imap_unordered(one, jobs), 1):
                if i % 100 == 0 or i == len(jobs):
                    print(f'{i}/{len(jobs)}', flush=True)
    else:
        for j in jobs:
            print(one(j))


if __name__ == '__main__':
    main()
