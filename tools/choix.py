"""Étape 1, choix final après revue (2026-12-06) : pour chaque R3 / R4, la version sans texte choisie par l'utilisateur
parmi toutes celles faites (1-sans-texte/choix-versions.tsv : carte, n° de la version sur sa planche, titre,
remarque), posée sur la carte : 1-sans-texte/choix/<carte>.png, que tools/base.py prend avant toute autre.

    python tools/choix.py [<carte>...]          # celles qui manquent
    python tools/choix.py --refaire [<carte>...]

Selon la version choisie :
- scan de la vraie carte : la méthode « scan complet », validée sur Mona R3. Le scan entier, à l'endroit, ses
  couleurs ramenées à celles de la carte (polynôme appris hors des textes), réduit à 688 × 960 et agrandi ×4
  (realesrgan-x4plus-anime, couleurs vues de loin recalées) ; recalé sur l'image de référence (la carte sans texte
  complétée par le scan, <carte>.scan.png, agrandie comme dans tools/base.py), ses couleurs raccordées localement à
  elle (écart lent, couleur par couleur) ; ce qui manque au scan (coins arrondis, bords) pris sur elle avec une
  couture de 48 px. 1376 × 1920, gardée telle quelle par tools/base.py. Pas de sceau : le vrai dos n'en a pas.
- Text Remover (ezremove), GPT Image 2.6 Flare, Nano Banana, bruts : l'image entière redessinée, recalée sur la carte
  (homographie, points SIFT hors des textes et du sceau), à sa propre résolution (840, 864 ou 1061 px de large, pas
  réduite à la taille de la carte) ; agrandie ensuite par tools/base.py.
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
SEAL = (184 / 1376, 1664 / 1920, 236 / 1376)  # le sceau (centre, rayon), en fraction de la largeur / hauteur
# Remarques de la revue : le fond derrière la goutte des PV et le bandeau du nom (posés depuis GPT Flare) n'a pas la
# couleur du fond autour. Voir retouche.
RETOUCHES = {
    'GCG01B-C007(4)',  # Xiangling : vert différent derrière la goutte et derrière le nom
    'GCG01B-C015(4)',  # Collei : zone sous le bandeau sans les bons verts du fond
}
CALQUES = ROOT / 'tools' / '.cache' / 'calques'  # <carte>.formes.png : goutte et bandeau
Image.MAX_IMAGE_PIXELS = None


def kind(titre):
    for prefix, k in (('Scan de la vraie carte', 'scan'), ('Text Remover V2', 'ezremove'),
                      ('GPT Image 2.6 Flare', 'repasse-gpt26'), ('Nano Banana', 'repasse')):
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
        cover = np.clip(cv2.distanceTransform(inside.astype(np.uint8), cv2.DIST_L2, 5) / 6, 0, 1)[..., None]
        out = (out * cover + fill * (1 - cover) + .5).astype(np.uint8)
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


def agrandi(images):
    """Réduites à 688 × 960 puis agrandies comme dans tools/base.py (×4 anime, couleurs vues de loin recalées)."""
    small = [np.asarray(Image.fromarray(a).resize((688, 960), Image.LANCZOS)) for a in images]
    return [basemod.lock_colors(b, s) for b, s in zip(basemod.upscale(basemod.ART, small), small)]


def scan_complet(stem, sc, ref):
    """Le scan (agrandi, aux couleurs de la carte) recalé sur l'image de référence, couleurs raccordées localement,
    ce qui lui manque pris sur elle (voir l'en-tête)."""
    H_, W_ = ref.shape[:2]
    zone = zone_of(stem, SIZE)
    seal = seal_of(SIZE)
    h, w = sc.shape[:2]
    r = 64  # coins arrondis du scan (fond du scanner) exclus
    rr = np.zeros((h, w), np.uint8)
    cv2.rectangle(rr, (r, 0), (w - r, h), 255, -1)
    cv2.rectangle(rr, (0, r), (w, h - r), 255, -1)
    for cx, cy in ((r, r), (w - r, r), (r, h - r), (w - r, h - r)):
        cv2.circle(rr, (cx, cy), r, 255, -1)
    rr = cv2.erode(rr, np.ones((9, 9), np.uint8))
    g = lambda a: cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
    avoid = cv2.dilate((zone | seal).astype(np.uint8), np.ones((19, 19), np.uint8)) == 0
    s = cv2.SIFT_create(8000)
    kb, db = s.detectAndCompute(g(ref), avoid.astype(np.uint8) * 255)
    ks, ds = s.detectAndCompute(g(sc), rr)
    good = [a for a, b in cv2.BFMatcher().knnMatch(ds, db, k=2) if a.distance < .75 * b.distance]
    Hm, inl = cv2.findHomography(np.float32([ks[m.queryIdx].pt for m in good]),
                                 np.float32([kb[m.trainIdx].pt for m in good]), cv2.RANSAC, 3.0)
    warped = cv2.warpPerspective(sc, Hm, SIZE, flags=cv2.INTER_CUBIC)
    valid = cv2.warpPerspective(rr, Hm, SIZE, flags=cv2.INTER_NEAREST) > 127
    valid = cv2.erode(valid.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    # couleurs raccordées localement (écart lent entre la référence et le scan, couleur par couleur)
    of, wf = ref.astype(np.float32) / 255, warped.astype(np.float32) / 255
    known_b = ~cv2.dilate((zone | seal).astype(np.uint8), np.ones((13, 13), np.uint8)).astype(bool) & valid
    known = known_b.astype(np.float32)
    lo = lambda a, s_: cv2.GaussianBlur(a, (0, 0), s_)
    diff = (lo(of, 3) - lo(wf, 3)) * known[..., None]
    slow = lo(diff, 40) / np.maximum(lo(known, 40), 1e-3)[..., None]
    far = lo(diff, 120) / np.maximum(lo(known, 120), 1e-3)[..., None]
    slow = np.where(lo(known, 40)[..., None] > .05, slow, far)
    sample = wf[known_b][::max(1, int(known_b.sum()) // 20000)].astype(np.float32)
    _, _, centers = cv2.kmeans(sample, 10, None, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3), 3,
                               cv2.KMEANS_PP_CENTERS)
    wk_all = np.exp(-((lo(wf, 2)[..., None, :] - centers) ** 2).sum(-1) / (2 * .06 ** 2))
    wk_all /= wk_all.sum(-1, keepdims=True) + 1e-6
    cnum, cden = np.zeros_like(wf), np.zeros(zone.shape, np.float32)
    for k in range(len(centers)):
        wk = wk_all[..., k]
        cnum += wk[..., None] * lo(diff * wk[..., None], 40)
        cden += wk * lo(known * wk, 40)
    trust = np.clip(cden / .02, 0, 1)[..., None]
    mapped = np.clip(wf + trust * cnum / np.maximum(cden, 1e-6)[..., None] + (1 - trust) * slow, 0, 1)
    err = np.abs(lo(of, 3) - lo(mapped, 3)).mean(-1)[known_b].mean()
    # ce qui manque, pris sur la référence (couture de 48 px, fondu doux)
    cover = np.clip(cv2.distanceTransform(valid.astype(np.uint8), cv2.DIST_L2, 5) / 48, 0, 1)
    cover = (cover * cover * (3 - 2 * cover))[..., None]
    merged = u8(mapped * cover + of * (1 - cover))
    return merged, f'{int(inl.sum())} points, écart {err:.3f}, pris sur la référence {1 - valid.mean():.2%}'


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


def retouche(stem, a, grow=14):
    """Le fond derrière la goutte et le bandeau (leurs formes, élargies) ramené à celui d'autour : un dégradé lisse
    est ajusté sur le fond autour (Lab ; pixels proches de sa couleur, sur 90 px) ; dans la forme, l'écart entre ce
    dégradé et les pixels de fond (vus de près, 6 px) est ajouté à tout ce qui n'est pas loin du fond (la tige qui
    passe derrière garde son dessin ; les cheveux, sombres, ne bougent pas), fondu sur les bords."""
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
    if scan_cards:
        refs = agrandi([rgb(STEP1 / f'{s}.scan.png') for s in scan_cards])  # (= leur image de base d'avant le choix)
        scs = agrandi([scan_couleurs(s) for s in scan_cards])
        for s, sc, ref in zip(scan_cards, scs, refs):
            out, notes[s] = scan_complet(s, sc, ref)
            Image.fromarray(retouche(s, out)).save(OUT / f'{s}.png', optimize=True)
            print(f'{s} scan complet : {notes[s]}', flush=True)
    for s in todo:
        n, titre, k = choix[s]
        p = OUT / f'{s}.png'
        if k in ('ezremove', 'repasse-gpt26', 'repasse') and (redo or not p.exists()):
            out, notes[s] = recale(s, rgb(SRC / f'{s}.{k}.png'))
            Image.fromarray(retouche(s, out)).save(p, optimize=True)
            print(f'{s} {k} : {notes[s]}', flush=True)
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
