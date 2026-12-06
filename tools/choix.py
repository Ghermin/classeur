"""Étape 1, choix final après revue (2026-12-06) : pour chaque R3 / R4, la version sans texte choisie par l'utilisateur
parmi toutes celles faites (1-sans-texte/choix-versions.tsv : carte, n° de la version sur sa planche, titre,
remarque), posée sur la carte : 1-sans-texte/choix/<carte>.png, que tools/base.py prend avant toute autre.

    python tools/choix.py [<carte>...]          # celles qui manquent
    python tools/choix.py --refaire [<carte>...]

Selon la version choisie :
- scan de la vraie carte : la méthode « scan complet », validée sur Mona R3. Le scan entier, à l'endroit, ses
  couleurs ramenées à celles de la carte (polynôme appris hors des textes), son liseré de bord retiré (MARGE) ; recalé
  sur l'image de référence (la carte sans texte complétée par le scan, <carte>.scan.png), à la taille de la carte, ses
  couleurs raccordées localement à elle (écart lent, couleur par couleur) ; ce qui manque au scan (le dos est cadré
  un peu plus serré : une bande en haut, les coins) pris sur elle, recalée localement le long de la couture, couleurs
  raccordées, fondu sur 24 px (comble). Pas de sceau : le vrai dos n'en a pas.
- Text Remover (ezremove), GPT Image 2.6 Flare, Nano Banana, bruts : l'image entière redessinée, recalée sur la carte
  (homographie, points SIFT hors des textes et du sceau), à sa propre résolution (840, 864 ou 1061 px de large, pas
  réduite à la taille de la carte) ; les bords qu'elle ne couvre pas, le Text Remover (comble).
Tout le montage (recalage, collages, couleurs) se fait avant l'agrandissement : tools/base.py agrandit ensuite l'image
finie, une seule fois, ce qui adoucit aussi les coutures.
- scan sous tous les textes (tools/scans.py sous-textes) : la vraie carte sous toute la zone des textes, avec la
  texture et les couleurs de la carte (<carte>.sous-textes.png, 688 × 960 : agrandie ensuite par tools/base.py).
- montages et essais (v1, v2, v3, essai scan complet de Mona) : l'image choisie, figée au moment de la revue dans
  choix/<carte>.figee.png (ses sources ont changé depuis) ; jamais refaite, seulement retouchée.
Puis RETOUCHES : les remarques de la revue sur les couleurs (fond raccordé à ce qui l'entoure).
Écrit aussi choix/choix.tsv (carte, version, détail du recalage). Demande Pillow, numpy et opencv.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import base as basemod  # noqa: E402
import scans  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
STEP1 = ROOT / 'tools' / '.cache' / 'etapes' / '1-sans-texte'
SRC = STEP1 / 'sources'
OUT = STEP1 / 'choix'
TSV = STEP1 / 'choix-versions.tsv'
SIZE = basemod.SIZE
MARGE = 28  # liseré du bord de la carte scannée retiré du scan (px du scan, 1376 de large)
SEAL = (184 / 1376, 1664 / 1920, 236 / 1376)  # le sceau (centre, rayon), en fraction de la largeur / hauteur
# Remarques de la revue : le fond derrière la goutte des PV et le bandeau du nom (posés depuis GPT Flare) n'a pas la
# couleur du fond autour. Voir retouche.
RETOUCHES = {
    'GCG01B-C007(4)',  # Xiangling : vert différent derrière la goutte et derrière le nom
    'GCG01B-C015(4)',  # Collei : zone sous le bandeau sans les bons verts du fond
}
# Remarques de la 2e revue (2026-12-06), posées sur la version choisie (voir revue2) :
BORD_GAUCHE = {'GCG01B-C006(3)': 7}  # Diluc : liseré du scan resté au bord gauche (2 px clairs, 4 sombres) ; px à 1376
LUNE_FLARE = {'GCG01B-C009(3)'}  # Sara : la lune derrière la goutte, le bandeau et les icônes, prise sur GPT Flare brut
ICONE = {'GCG01B-C012(3)': (360 / 688, 700 / 960, 440 / 688, 760 / 960)}  # Jean : icône des dégâts physiques restée
# sur la jambe (cadre où la chercher, en fraction de la carte) ; remplacée par GPT Flare brut (la carte complétée
# par le scan en garde un trait brun).
# Validation finale (2026-12-06), posée sur la version choisie (voir revue3) :
GOUTTE_FLARE = {'GCG01B-C003(3)', 'GCG01B-C007(3)'}  # Text Remover brut, sa goutte des PV restée : fond de GPT Flare brut
RESTE_ICONE = {  # reste de l'icône des dégâts physiques : cadre (en fraction de la carte) ; trait : ce qui y est plus
    # sombre que le fond autour ; tout : l'ellipse du cadre entière
    'GCG01B-C007(4)': ((780 / 1376, 1545 / 1920, 832 / 1376, 1572 / 1920), 'trait'),  # haut de l'épée, sur la jambe
    'GCG01B-C015(4)': ((768 / 1376, 1482 / 1920, 846 / 1376, 1512 / 1920), 'trait'),  # haut de l'épée, entre les jambes
    'GCG01B-C014(3)': ((878 / 1376, 1414 / 1920, 976 / 1376, 1494 / 1920), 'tout'),  # l'icône entière, jambe (GPT Flare)
}
BANDEAU_NANO = {'GCG01B-C014(4)'}  # Text Remover brut, son bandeau du nom resté : Nano Banana brut
SCAN_ZOOM = {'GCG01B-C016(3)'}  # scan agrandi jusqu'à couvrir toute la carte : rien d'ajouté (voir scan_complet)
CALQUES = ROOT / 'tools' / '.cache' / 'calques'  # <carte>.formes.png : goutte et bandeau
Image.MAX_IMAGE_PIXELS = None


def kind(titre):
    for prefix, k in (('Scan sous tous les textes', 'sous-textes'), ('Scan de la vraie carte', 'scan'), ('Text Remover V2', 'ezremove'),
                      ('GPT Image 2.6 Flare, brut', 'repasse-gpt26'), ('Nano Banana, brut', 'repasse')):
        if titre.startswith(prefix):
            return k
    return 'figée'


def lire():
    rows = [l.split('\t') for l in TSV.read_text(encoding='utf-8').splitlines()[1:] if l.strip()]
    return {r[0]: (r[1], r[2], kind(r[2])) for r in rows}


def rgb(p):
    return np.asarray(Image.open(p).convert('RGB'))


def card_of(stem):
    return rgb(ROOT / 'img' / stem.split('-C')[0] / f'{stem}@2x.webp')


def zone_of(stem, size):
    return cv2.resize(np.asarray(Image.open(STEP1 / f'{stem}.zone.png').convert('L')), size) > 127


def seal_of(size):
    w, h = size
    yy, xx = np.mgrid[:h, :w]
    return ((xx - SEAL[0] * w) ** 2 + (yy - SEAL[1] * h) ** 2) < (SEAL[2] * w) ** 2


def upright(sc, card):
    """Le scan tel que posé sur le scanner : parfois à l'envers."""
    c = cv2.resize(cv2.cvtColor(card, cv2.COLOR_RGB2GRAY), (86, 120), interpolation=cv2.INTER_AREA).astype(np.float32)
    g = cv2.resize(cv2.cvtColor(sc, cv2.COLOR_RGB2GRAY), (86, 120), interpolation=cv2.INTER_AREA).astype(np.float32)
    return np.ascontiguousarray(sc[::-1, ::-1]) if np.abs(g[::-1, ::-1] - c).mean() < np.abs(g - c).mean() else sc


def avoid_mask(stem, size, grow=19):
    return (cv2.dilate((zone_of(stem, size) | seal_of(size)).astype(np.uint8), np.ones((grow, grow), np.uint8)) == 0
            ).astype(np.uint8) * 255


def recale(stem, raw, size=None):
    """Image entière redessinée (Text Remover, GPT, Nano Banana) recalée sur la carte, à sa propre résolution (la
    carte agrandie à la largeur de l'image : rien de son détail n'est perdu avant l'agrandissement de tools/base.py)."""
    card = card_of(stem)
    csize = card.shape[1::-1]
    if size is None:
        k = raw.shape[1] / csize[0]
        size = (round(csize[0] * k), round(csize[1] * k))
    scale = np.diag([size[0] / csize[0], size[1] / csize[1], 1])
    s = cv2.SIFT_create(8000)
    kc, dc = s.detectAndCompute(cv2.cvtColor(card, cv2.COLOR_RGB2GRAY), avoid_mask(stem, csize, 13))
    kr, dr = s.detectAndCompute(cv2.cvtColor(raw, cv2.COLOR_RGB2GRAY), None)
    H, n = scans.homography(kr, dr, kc, dc)
    if H is None:
        raise SystemExit(f'{stem} : recalage impossible')
    H = scale @ H
    out = cv2.warpPerspective(raw, H, size, flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    inside = cv2.warpPerspective(np.full(raw.shape[:2], 255, np.uint8), H, size) > 127
    if not inside.all():  # bords que l'image ne couvre pas (quelques px) : le Text Remover recalé, sinon la carte
        tr = SRC / f'{stem}.ezremove.png'
        fill = (recale(stem, rgb(tr), size)[0] if tr.exists() and not np.array_equal(raw, rgb(tr))
                else cv2.resize(card, size, interpolation=cv2.INTER_CUBIC))
        out = comble(out, cv2.erode(inside.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool), fill, 12)
    # écart à la carte hors des textes, et part de la carte que l'image ne couvre pas
    known = avoid_mask(stem, csize, 13) > 0
    small = cv2.resize(out, csize, interpolation=cv2.INTER_AREA)
    err = np.abs(cv2.GaussianBlur(small.astype(np.float32), (0, 0), 2) -
                 cv2.GaussianBlur(card.astype(np.float32), (0, 0), 2)).mean(-1)[known].mean() / 255
    return out, f'{n} points, {size[0]} × {size[1]}, écart {err:.3f}, hors image {1 - inside.mean():.2%}'


def scan_couleurs(stem):
    """Le scan entier, à l'endroit, aux couleurs de la carte (polynôme appris hors des textes), à sa taille."""
    card = card_of(stem)
    size = card.shape[1::-1]
    zone = zone_of(stem, size)
    sc = upright(rgb(scans.SCANS / f'{stem}.png'), card)
    s = scans.sift()
    avoid = (cv2.dilate(zone.astype(np.uint8), np.ones((9, 9), np.uint8)) == 0).astype(np.uint8) * 255
    ko, do = s.detectAndCompute(cv2.cvtColor(card, cv2.COLOR_RGB2GRAY), avoid)
    small = cv2.resize(sc, size, interpolation=cv2.INTER_AREA)
    ks, ds = s.detectAndCompute(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY), None)
    H, _ = scans.homography(ks, ds, ko, do)
    warped = cv2.warpPerspective(small, H, size, flags=cv2.INTER_CUBIC)
    valid = cv2.erode((cv2.warpPerspective(np.full(small.shape[:2], 255, np.uint8), H, size) > 250).astype(np.uint8),
                      np.ones((13, 13), np.uint8)).astype(bool)
    known = ~cv2.dilate(zone.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool) & valid
    wf = cv2.GaussianBlur(warped.astype(np.float32) / 255, (0, 0), 1.5)
    of = cv2.GaussianBlur(card.astype(np.float32) / 255, (0, 0), 1.5)
    coef, *_ = np.linalg.lstsq(scans.poly(wf[known])[::5], of[known][::5], rcond=None)
    return u8(scans.poly(sc.astype(np.float32) / 255) @ coef)


def u8(x):
    return (np.clip(x, 0, 1) * 255 + .5).astype(np.uint8)


def _align(img, fill, band):
    """fill recalé sur img (ECC affine) d'après les pixels de band ; refusé s'il dérive (plus de 3 % d'échelle ou de
    biais, ou plus de 40 px de déplacement) : sur une bande presque unie, ECC peut partir n'importe où."""
    h, w = img.shape[:2]
    g = lambda a: cv2.GaussianBlur(cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255, (0, 0), 1.5)
    try:
        _, warp = cv2.findTransformECC(g(img), g(fill), np.eye(2, 3, dtype=np.float32), cv2.MOTION_AFFINE,
                                       (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6),
                                       band.astype(np.uint8), 5)
    except cv2.error:
        return fill, None
    if np.abs(warp[:, :2] - np.eye(2)).max() > .03 or np.abs(warp[:, 2]).max() > 40:
        return fill, None
    return cv2.warpAffine(fill, warp, (w, h), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REFLECT), warp


def comble(img, ok, fill, seam, band=None):
    """img là où ok, fill ailleurs : les couleurs de fill décalées sur celles de img dans la bande de img qui borde le
    manque (band, par défaut 4 × seam ; écart lissé, prolongé dans le manque), puis fondu doux sur seam px."""
    if ok.all():
        return img
    dist = cv2.distanceTransform(ok.astype(np.uint8), cv2.DIST_L2, 5)
    if band is None:
        band = ok & (dist < 4 * seam)
    f, fl = img.astype(np.float32) / 255, fill.astype(np.float32) / 255
    lo = lambda a, s_: cv2.GaussianBlur(a, (0, 0), s_)
    off, wo = _nconv(lo(f, 2) - lo(fl, 2), band, seam)
    far, _ = _nconv(lo(f, 2) - lo(fl, 2), band, 4 * seam)
    fl = fl + np.where((wo > .05)[..., None], off, far)
    cover = np.clip(dist / seam, 0, 1)
    cover = (cover * cover * (3 - 2 * cover))[..., None]
    return u8(f * cover + fl * (1 - cover))


def comble_scan(img, ok, sc, Hm, m, rr, ref, thin=16, seam=16):
    """Ce qui manque au scan recalé (img là où ok) : près du bord du scan (moins de thin px), le scan lui-même
    prolongé en miroir (aucun dessin étranger : le sceau de la face reste dehors), ses coins arrondis bouchés depuis
    lui ; plus loin (la bande du haut, quand le dos est cadré plus serré que la face), la carte sans texte (ref)
    recalée localement sur le haut du scan (_align), couleurs raccordées."""
    h, w = img.shape[:2]
    H, W = sc.shape[:2]
    shift = np.array([[1, 0, m], [0, 1, m], [0, 0, 1]], np.float64)  # (le scan sans son liseré)
    hm = Hm @ shift
    inner = np.ascontiguousarray(sc[m:H - m, m:W - m])
    big = (2 * w, 2 * h)
    refl = cv2.resize(cv2.warpPerspective(inner, np.diag([2., 2., 1.]) @ hm, big, flags=cv2.INTER_CUBIC,
                                          borderMode=cv2.BORDER_REFLECT), (w, h), interpolation=cv2.INTER_AREA)
    corner = cv2.warpPerspective(255 - np.ascontiguousarray(rr[m:H - m, m:W - m]), hm, (w, h),
                                 flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT) > 0
    corner = cv2.dilate(corner.astype(np.uint8), np.ones((5, 5), np.uint8))
    refl = cv2.inpaint(refl, corner, 5, cv2.INPAINT_TELEA)
    dist_gap = cv2.distanceTransform((~ok).astype(np.uint8), cv2.DIST_L2, 5)  # (profondeur dans le manque)
    deep = ~ok & (dist_gap > thin)
    c = 3 * thin  # (les coins : jamais la face, son sceau est en bas à gauche)
    for ys, xs in ((slice(0, c), slice(0, c)), (slice(0, c), slice(w - c, w)), (slice(h - c, h), slice(0, c)),
                   (slice(h - c, h), slice(w - c, w))):
        deep[ys, xs] = False
    out = np.where(ok[..., None], img, refl)
    note = ''
    if deep.any():
        ys = np.where(deep.any(1))[0]
        reach = cv2.dilate(deep.astype(np.uint8), _ell(thin + 4 * seam)).astype(bool)
        band = ok & reach
        rows = np.zeros((h, w), bool)
        rows[max(0, ys.min() - 4 * seam):min(h, ys.max() + thin + 4 * seam + 1)] = True
        aligned, warp = _align(img, ref, band & rows)
        note = '' if warp is None else f', bande recalée de {np.hypot(*warp[:, 2]):.1f} px'
        ok2 = ~deep
        out = comble(out, ok2, aligned, seam, band=band & rows)
    cover = np.clip(cv2.distanceTransform(ok.astype(np.uint8), cv2.DIST_L2, 5) / 4, 0, 1)[..., None]
    return u8((img * cover + out * (1 - cover)) / 255), note


def scan_complet(stem):
    """Le scan (aux couleurs de la carte) recalé sur la carte sans texte complétée par le scan (<carte>.scan.png),
    à la taille de la carte, couleurs raccordées localement à elle ; ce qui manque au scan pris sur elle (voir
    comble). Pas encore agrandi : tools/base.py le fait, une seule fois, sur l'image finie."""
    card = card_of(stem)
    size = card.shape[1::-1]
    ref = cv2.resize(rgb(STEP1 / f'{stem}.scan.png'), size, interpolation=cv2.INTER_AREA)
    zone = zone_of(stem, size)
    seal = seal_of(size)
    sc = scan_couleurs(stem)
    h, w = sc.shape[:2]
    r, m = 64, MARGE  # coins arrondis du scan (fond du scanner), et son liseré (bord de la carte scannée), exclus
    rr = np.zeros((h, w), np.uint8)
    cv2.rectangle(rr, (m + r, m), (w - m - r, h - m), 255, -1)
    cv2.rectangle(rr, (m, m + r), (w - m, h - m - r), 255, -1)
    for cx, cy in ((m + r, m + r), (w - m - r, m + r), (m + r, h - m - r), (w - m - r, h - m - r)):
        cv2.circle(rr, (cx, cy), r, 255, -1)
    g = lambda a: cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
    avoid = cv2.dilate((zone | seal).astype(np.uint8), np.ones((9, 9), np.uint8)) == 0
    s = cv2.SIFT_create(8000)
    kb, db = s.detectAndCompute(g(ref), avoid.astype(np.uint8) * 255)
    ks, ds = s.detectAndCompute(g(sc), rr)
    good = [a for a, b in cv2.BFMatcher().knnMatch(ds, db, k=2) if a.distance < .75 * b.distance]
    Hm, inl = cv2.findHomography(np.float32([ks[q.queryIdx].pt for q in good]),
                                 np.float32([kb[q.trainIdx].pt for q in good]), cv2.RANSAC, 2.0)
    # recalé à 2 × la carte puis réduit (moyenne des pixels : pas de crénelage)
    big = cv2.warpPerspective(sc, np.diag([2., 2., 1.]) @ Hm, (2 * size[0], 2 * size[1]), flags=cv2.INTER_CUBIC)
    warped = cv2.resize(big, size, interpolation=cv2.INTER_AREA)
    valid = cv2.warpPerspective(rr, Hm, size, flags=cv2.INTER_NEAREST) > 127
    valid = cv2.erode(valid.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    # couleurs raccordées localement (écart lent entre la référence et le scan, couleur par couleur)
    of, wf = ref.astype(np.float32) / 255, warped.astype(np.float32) / 255
    known_b = ~cv2.dilate((zone | seal).astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool) & valid
    known = known_b.astype(np.float32)
    lo = lambda a, s_: cv2.GaussianBlur(a, (0, 0), s_)
    diff = (lo(of, 1.5) - lo(wf, 1.5)) * known[..., None]
    slow = lo(diff, 20) / np.maximum(lo(known, 20), 1e-3)[..., None]
    far = lo(diff, 60) / np.maximum(lo(known, 60), 1e-3)[..., None]
    slow = np.where(lo(known, 20)[..., None] > .05, slow, far)
    sample = wf[known_b][::max(1, int(known_b.sum()) // 20000)].astype(np.float32)
    _, _, centers = cv2.kmeans(sample, 10, None, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3), 3,
                               cv2.KMEANS_PP_CENTERS)
    wk_all = np.exp(-((lo(wf, 1)[..., None, :] - centers) ** 2).sum(-1) / (2 * .06 ** 2))
    wk_all /= wk_all.sum(-1, keepdims=True) + 1e-6
    cnum, cden = np.zeros_like(wf), np.zeros(zone.shape, np.float32)
    for k in range(len(centers)):
        wk = wk_all[..., k]
        cnum += wk[..., None] * lo(diff * wk[..., None], 20)
        cden += wk * lo(known * wk, 20)
    trust = np.clip(cden / .02, 0, 1)[..., None]
    mapped = np.clip(wf + trust * cnum / np.maximum(cden, 1e-6)[..., None] + (1 - trust) * slow, 0, 1)
    err = np.abs(lo(of, 1.5) - lo(mapped, 1.5)).mean(-1)[known_b].mean()
    if stem in SCAN_ZOOM:  # le plus grand cadre (aux proportions de la carte) tout entier dans le scan, agrandi
        k, x0, y0 = _cadre_plein(valid)
        corr = cv2.resize(mapped - wf, (2 * size[0], 2 * size[1]), interpolation=cv2.INTER_CUBIC)
        Z = np.float32([[k, 0, -2 * k * x0], [0, k, -2 * k * y0]])
        big = cv2.warpAffine(np.clip(big.astype(np.float32) / 255 + corr, 0, 1), Z, (2 * size[0], 2 * size[1]),
                             flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        return (u8(cv2.resize(big, size, interpolation=cv2.INTER_AREA)),
                f'{int(inl.sum())} points, écart {err:.3f}, scan agrandi × {k:.3f} (rien d\'ajouté)')
    merged, note = comble_scan(u8(mapped), valid, sc, Hm, m, rr, ref)
    return merged, f'{int(inl.sum())} points, écart {err:.3f}, hors du scan {1 - valid.mean():.2%}{note}'


def _cadre_plein(valid):
    """Le plus petit agrandissement k (et le coin x0, y0 du cadre de w / k × h / k px gardé, le plus près du centre)
    tel que tout le cadre soit dans valid."""
    h, w = valid.shape
    integ = cv2.integral((~valid).astype(np.uint8)).astype(np.int64)
    for k in np.arange(1, 1.4, .002):
        rw, rh = int(np.ceil(w / k)), int(np.ceil(h / k))
        bad = integ[rh:, rw:] - integ[:-rh, rw:] - integ[rh:, :-rw] + integ[:-rh, :-rw]
        ys, xs = np.nonzero(bad == 0)
        if len(ys):
            i = np.argmin((xs - (w - rw) / 2) ** 2 + (ys - (h - rh) / 2) ** 2)
            return w / rw, int(xs[i]), int(ys[i])
    raise SystemExit('scan trop petit pour couvrir la carte')


def _ell(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)


def _poly_fit(lab, mask, deg=3):
    """Dégradé lisse (polynôme du 3e degré en x, y, par canal) ajusté sur les pixels donnés."""
    h, w = mask.shape
    yy, xx = np.mgrid[:h, :w]
    terms = [(xx / w) ** i * (yy / h) ** j for i in range(deg + 1) for j in range(deg + 1 - i)]
    coef, *_ = np.linalg.lstsq(np.stack([t[mask] for t in terms], 1), lab[mask], rcond=None)
    return (np.stack(terms, -1) @ coef).astype(np.float32)


def _nconv(x, m, s):
    m = m.astype(np.float32)
    d = cv2.GaussianBlur(m, (0, 0), s)
    return cv2.GaussianBlur(x * m[..., None], (0, 0), s) / np.maximum(d, 1e-4)[..., None], d


def revue2(stem, a):
    """Les remarques de la 2e revue : bord gauche refait en miroir (BORD_GAUCHE) ; lune prise sur GPT Flare brut
    recalé, dans les formes du haut (goutte, bandeau, icônes) élargies de 40 px, couleurs raccordées, fondu sur 16 px
    (LUNE_FLARE) ; icône restée effacée : là où l'image garde encore l'icône de la carte (même dessin à moins de
    40 / 255 près, sur fond clair différent de l'icône dorée), avec son contour, élargie de 4 px, GPT Flare brut
    recalé, couleurs raccordées (ICONE)."""
    h, w = a.shape[:2]
    if stem in BORD_GAUCHE:
        n = round(BORD_GAUCHE[stem] * w / 1376)
        a = a.copy()
        a[:, :n] = a[:, 2 * n:n:-1]
    if stem in LUNE_FLARE:
        fl, _ = recale(stem, rgb(SRC / f'{stem}.repasse-gpt26.png'), (w, h))
        zone = zone_of(stem, (w, h))
        zone[int(h * .45):] = False
        zone = cv2.dilate(zone.astype(np.uint8), _ell(round(40 * w / 688))).astype(bool)
        a = comble(a, ~zone, fl, round(16 * w / 688))
    if stem in ICONE:
        x0, y0, x1, y1 = (round(v * s_) for v, s_ in zip(ICONE[stem], (w, h, w, h)))
        card = cv2.resize(card_of(stem), (w, h), interpolation=cv2.INTER_AREA).astype(int)
        box = np.zeros((h, w), bool)
        box[y0:y1, x0:x1] = True
        same = (np.abs(a.astype(int) - card).max(-1) < 40) & box
        gold = (card[..., 0] - card[..., 2] > 30) & box  # (l'icône est dorée, le pantalon blanc bleuté)
        ref, _ = recale(stem, rgb(SRC / f'{stem}.repasse-gpt26.png'), (w, h))
        # l'icône entière (contour brun compris) : ce qui diffère de Flare et touche le doré
        cand = ((np.abs(a.astype(int) - ref.astype(int)).max(-1) > 20) & box) | (same & gold)
        _, cc = cv2.connectedComponents(cand.astype(np.uint8))
        keep = np.isin(cc, np.unique(cc[same & gold])) & (cc > 0)
        icon = cv2.dilate(keep.astype(np.uint8), _ell(round(4 * w / 688))).astype(bool)
        a = comble(a, ~icon, ref, 3)
    return a


def revue3(stem, a):
    """Les remarques de la validation finale : bandeau du nom resté sur le Text Remover brut, remplacé par Nano
    Banana brut recalé dans sa forme élargie de 8 px, couleurs raccordées, fondu sur 6 px (BANDEAU_NANO) ; goutte des PV restée sur le Text Remover brut, remplacée par GPT Flare
    brut recalé dans sa forme (calque formes, la forme en haut à gauche) élargie de 10 px, couleurs raccordées, fondu
    sur 8 px (GOUTTE_FLARE) ; reste d'une icône (RESTE_ICONE) : dans son cadre, ce qui est plus sombre que le fond
    autour (trait du contour), élargi de 3 px, ou l'icône entière (ellipse du cadre), rebouché par LaMa (puis lissé, filtre médian, pour l'icône entière)."""
    h, w = a.shape[:2]
    px = lambda v: max(1, round(v * w / 688))
    if stem in GOUTTE_FLARE:
        shapes = cv2.resize(np.asarray(Image.open(CALQUES / f'{stem}.formes.png').convert('L')), (w, h)) > 127
        n, cc, st, cen = cv2.connectedComponentsWithStats(shapes.astype(np.uint8))
        i = 1 + int(np.argmin(cen[1:, 0] + cen[1:, 1]))  # (la goutte : en haut à gauche)
        drop = cv2.dilate((cc == i).astype(np.uint8), _ell(px(10))).astype(bool)
        fl, _ = recale(stem, rgb(SRC / f'{stem}.repasse-gpt26.png'), (w, h))
        a = comble(a, ~drop, fl, px(8))
    if stem in BANDEAU_NANO:
        shapes = cv2.resize(np.asarray(Image.open(CALQUES / f'{stem}.formes.png').convert('L')), (w, h)) > 127
        n, cc, st, cen = cv2.connectedComponentsWithStats(shapes.astype(np.uint8))
        i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_WIDTH]))  # (le bandeau : la forme la plus large)
        band = cv2.dilate((cc == i).astype(np.uint8), _ell(px(8))).astype(bool)
        nb, _ = recale(stem, rgb(SRC / f'{stem}.repasse.png'), (w, h))
        a = comble(a, ~band, nb, px(6))
    if stem in RESTE_ICONE:
        import sans_texte
        cadre, mode = RESTE_ICONE[stem]
        x0, y0, x1, y1 = (round(v * s_) for v, s_ in zip(cadre, (w, h, w, h)))
        f = a.astype(np.float32)
        m = np.zeros((h, w), np.uint8)
        if mode == 'tout':
            cv2.ellipse(m, ((x0 + x1) // 2, (y0 + y1) // 2), ((x1 - x0) // 2, (y1 - y0) // 2), 0, 0, 360, 1, -1)
        else:
            lum = f.mean(-1)
            m[y0:y1, x0:x1] = (lum < cv2.GaussianBlur(lum, (0, 0), px(5)) - 6)[y0:y1, x0:x1]
            m = cv2.dilate(m, _ell(px(3)))
        m = m.astype(np.float32)
        m = cv2.GaussianBlur(m, (0, 0), 1)
        a = u8(sans_texte.lama(f / 255, m))
        if mode == 'tout':  # (LaMa y laisse un grain marbré : lissé, les contours gardés)
            a = u8((a * (1 - m[..., None]) + cv2.medianBlur(a, 2 * px(3) + 1) * m[..., None]) / 255)
    return a


def retouche(stem, a, grow=14):
    """Les remarques de la 2e revue (revue2) et de la validation finale (revue3), puis le fond derrière la goutte et le bandeau (leurs formes, élargies) ramené à celui d'autour : un dégradé lisse
    est ajusté sur le fond autour (Lab ; pixels proches de sa couleur, sur 90 px) ; dans la forme, l'écart entre ce
    dégradé et les pixels de fond (vus de près, 6 px) est ajouté à tout ce qui n'est pas loin du fond (la tige qui
    passe derrière garde son dessin ; les cheveux, sombres, ne bougent pas), fondu sur les bords."""
    a = revue3(stem, revue2(stem, a))
    if stem not in RETOUCHES:
        return a
    h, w = a.shape[:2]
    lab = cv2.cvtColor(a.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    lab2 = cv2.GaussianBlur(lab, (0, 0), 2)
    shapes = cv2.resize(np.asarray(Image.open(CALQUES / f'{stem}.formes.png').convert('L')), (w, h)) > 127
    out = lab.copy()
    n, cc = cv2.connectedComponents(cv2.dilate(shapes.astype(np.uint8), _ell(grow)))
    for i in range(1, n):
        r = cc == i
        around = cv2.dilate(r.astype(np.uint8), _ell(90)).astype(bool) & ~r
        med = np.median(lab2[around], 0)
        bg = around & (np.sqrt(((lab2 - med) ** 2).sum(-1)) < 18)
        model = _poly_fit(lab2, bg)
        bg = around & (np.sqrt(((lab2 - model) ** 2).sum(-1)) < 8)
        model = _poly_fit(lab2, bg)
        de = np.sqrt(((lab2 - model) ** 2).sum(-1))
        near, wn = _nconv(lab2, r & (de < 12), 6)
        far, _ = _nconv(lab2, r & (de < 12), 18)
        inside = np.where((wn > .08)[..., None], near, far)
        off = cv2.GaussianBlur(np.where(r[..., None], model - inside, 0).astype(np.float32), (0, 0), 3)
        out += off * (cv2.GaussianBlur(r.astype(np.float32), (0, 0), 4) * np.clip((30 - de) / 12, 0, 1))[..., None]
    return u8(cv2.cvtColor(out, cv2.COLOR_LAB2RGB))


def main(args):
    redo = '--refaire' in args
    wanted = [a for a in args if not a.startswith('--')]
    choix = lire()
    OUT.mkdir(exist_ok=True)
    notes = {}
    todo = [s for s in sorted(choix) if (not wanted or s in wanted)]
    scan_cards = [s for s in todo if choix[s][2] == 'scan' and (redo or not (OUT / f'{s}.png').exists())]
    for s in scan_cards:
        out, notes[s] = scan_complet(s)
        Image.fromarray(retouche(s, out)).save(OUT / f'{s}.png', optimize=True)
        print(f'{s} scan complet : {notes[s]}', flush=True)
    for s in todo:
        n, titre, k = choix[s]
        p = OUT / f'{s}.png'
        if k in ('ezremove', 'repasse-gpt26', 'repasse') and (redo or not p.exists()):
            out, notes[s] = recale(s, rgb(SRC / f'{s}.{k}.png'))
            Image.fromarray(retouche(s, out)).save(p, optimize=True)
            print(f'{s} {k} : {notes[s]}', flush=True)
        elif k == 'sous-textes' and (redo or not p.exists()):
            f = STEP1 / f'{s}.sous-textes.png'
            if not f.exists():
                scans.sous_textes(s)
            Image.fromarray(retouche(s, rgb(f))).save(p, optimize=True)
            notes[s] = 'scan sous tous les textes (scans.py sous-textes)'
            print(f'{s} : {notes[s]}', flush=True)
        elif k == 'figée' and (redo or not p.exists()):
            f = OUT / f'{s}.figee.png'
            if not f.exists():
                print(f'{s} : version figée absente de choix/ ({titre})')
                continue
            Image.fromarray(retouche(s, rgb(f))).save(p, optimize=True)
            notes[s] = 'version figée' + (', retouchée' if s in RETOUCHES else '')
            print(f'{s} : {notes[s]}', flush=True)
    old = {}
    if (OUT / 'choix.tsv').exists():
        old = {l.split('\t')[0]: l.split('\t')[2] for l in (OUT / 'choix.tsv').read_text(encoding='utf-8').splitlines()[1:]}
    (OUT / 'choix.tsv').write_text('carte\tversion\tdétail\n' + ''.join(
        f'{s}\t{choix[s][0]} {choix[s][2] if choix[s][2] != "figée" else choix[s][1].split(" :")[0]}\t'
        f'{notes.get(s, old.get(s, ""))}\n' for s in sorted(choix)), encoding='utf-8')


if __name__ == '__main__':
    main(sys.argv[1:])
