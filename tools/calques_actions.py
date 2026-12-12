"""Calques relevés d'office, en premier jet, pour les R3 d'action et d'accessoire : événements, compagnons, résonances,
légendes, techniques, invocations (demandé le 2026-12-12 : « les r3 actions et accessoires doivent aussi avoir des
effets, tu peux les traiter également, donc leurs calques avec "le centre de l'attention / sujet de la carte", le
décor, les effets, la seule différence est qu'ils n'ont pas de gravure »).

    python tools/calques_actions.py [<carte>…] [--planche <dossier>] [--procs N]

Comme tools/calques_auto.py pour les personnages : pour chaque carte, un fichier <carte>(3).json marqué « brouillon »
et un PNG par calque dans tools/.cache/masques/dessin/ (le dossier de l'outil des masques), du dessous au dessus :

  « Decor back (effets : <style>) »  c2    les grandes formes claires du décor (flammes, eau, vapeur, lumière…) :
                                           texturées dans leur couleur, au style de l'élément de la carte ; sans
                                           élément (toutes sauf les résonances), au style que donne leur teinte
  « Decor back (étincelles) »        c3    les petites formes claires (étoiles, éclats, bulles) : elles brillent
  « Personnage »                     perso le sujet de la carte, le centre de l'attention (un personnage, un objet,
                                           un emblème) : le détourage automatique de la carte (isnetis + BiRefNet,
                                           tools/personnage.auto), sans ce qui est imprimé par-dessus. Le nom du calque
                                           reste « Personnage » : c'est celui que les outils reconnaissent.

et les réglages du holo dans tools/amazing_auto.json (lus par tools/amazing_faces.py), avec `sans_gravure` : ni gravure
du fond, ni tissu sur le sujet ; le fond garde le reflet des R1.

Les promos (GCG-PR…) n'ont pas de R2 dont reprendre les calques du texte, du nom et des icônes
(tools/calques_r34.py) : leurs six calques sont relevés ici sur la carte, dans tools/.cache/masques/<carte>(3).<calque>.png
(calques_promo : nom et coût au gabarit des R3, étiquettes, sablier ou bouclier, lignes de texte et hexagone de la
rareté ; fond ; perso : le sujet), comme ceux des cartes de boosters : tools/masques.py les publie.

Un fichier sans la marque « brouillon » (enregistré dans l'outil des masques) n'est jamais réécrit.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import calques_auto as CA  # noqa: E402

MASQUES, W, H = CA.MASQUES, CA.W, CA.H
STYLES = {e['style']: e for e in CA.ELEMENTS.values()}
# les promos en pleine illustration : ni bandeau du nom, ni étiquettes, ni pastille (seulement la ligne du bas)
PLEINES = {'GCG-PR009', 'GCG-PR010', 'GCG-PR017', 'GCG-PR024'}


def catalogue():
    """Les cartes d'action et les jetons qui ont une R3 : numéro → (nom, sorte, élément)."""
    s = (ROOT / 'js' / 'catalog.js').read_text(encoding='utf-8')
    return {c: (n, sub, e) for c, n, sub, e, g in
            re.findall(r'\["(GCG[^"]*)","([^"]*)","[^"]*","(?:action|jeton)","([^"]*)","([^"]*)","(\d+)"\]', s)
            if '3' in g and (ROOT / 'img' / c.split('-')[0] / f'{c}(3)@2x.webp').exists()}


def image(cid):
    f = cv2.imdecode(np.fromfile(str(ROOT / 'img' / cid.split('-')[0] / f'{cid}(3)@2x.webp'), np.uint8), cv2.IMREAD_COLOR)
    return cv2.resize(f, (W, H), interpolation=cv2.INTER_CUBIC)


def sauve_l(m, p):
    cv2.imencode('.png', cv2.resize((np.clip(m, 0, 1) * 255).astype(np.uint8), (W // 2, H // 2), interpolation=cv2.INTER_AREA))[1].tofile(str(p))


_gab = None


def gabarits():
    """Où sont imprimés le bandeau du nom, le coût et le sablier sur les R3 : la moyenne des calques de huit R3 du
    booster 1 (repris de leur R2 par tools/calques_r34.py) ; les promos sont imprimées au même endroit (vérifié le
    2026-12-12 sur les 28 : bandeau, coût de PR025 et PR030, sablier ou bouclier en bas à droite)."""
    global _gab
    if _gab is None:
        bo = [f'GCG01B-A0{n}(3)' for n in range(48, 56)]
        moy = lambda k: (np.mean([CA.calque(c, k) for c in bo], 0) > .5).astype(np.uint8)
        nom, pv, ic = moy('nom'), moy('pv'), moy('icones')
        # (le sablier : celui de Paimon, GCG01B-A048 ; les autres compagnons du booster 1 n'en ont pas)
        sablier = (CA.calque('GCG01B-A048(3)', 'icones') > .5).astype(np.uint8)
        sablier[:int(.6 * H)] = 0
        # (les étiquettes : une seule, au milieu, comme GCG02B-A076, ou deux, comme Paimon)
        haut = lambda c: np.where(np.arange(H)[:, None] < .6 * H, CA.calque(c, 'icones') > .5, False).astype(np.uint8)
        _gab = dict(nom=nom, pv=pv, sablier=sablier, etiquette1=haut('GCG02B-A076(3)'), etiquette2=haut('GCG01B-A048(3)'))
    return _gab


def calques_promo(cid):
    """Ce qui est imprimé sur une promo, chacun dans son calque comme sur les cartes de boosters (demandé le
    2026-12-12 : « vérifie que les cartes actions ont bien la nameplate, le chiffre d'action en haut à gauche, la
    rareté, et les éléments d'interface bien dans leurs layers ») : nom (le bandeau), pv (le coût, s'il y en a un),
    icones (les étiquettes à droite du bandeau, le sablier ou le bouclier du bas à droite), texte (les lignes de
    texte, la ligne du bas, l'hexagone de la rareté)."""
    stem = f'{cid}(3)'
    import masques as M
    f = image(cid)
    g = gabarits()
    lignes = (M.text_lines(Image.fromarray(f[..., ::-1])) > .25).astype(np.uint8)
    lab = CA.lab_de(f, 1.0)
    L, a, b = lab[..., 0], lab[..., 1] - 128, lab[..., 2] - 128
    nom, icones, pv = (np.zeros((H, W), np.uint8) for _ in range(3))
    if cid not in PLEINES:
        # le bandeau du nom : au gabarit des R3 (il est imprimé au même endroit)
        nom = cv2.dilate(g['nom'], CA.rond(2))
        # les étiquettes à droite du bandeau : au contour de celles des cartes de boosters, imprimées au même endroit
        # (demandé le 2026-12-12 : « attention à bien suivre le contour du minitexte en haut à droite pour le
        # calque » ; relevées sur la carte par leur couleur crème, c'étaient leurs lettres qui sortaient, pas leur
        # forme). Une étiquette ou deux : le gabarit que la carte remplit d'or et de blanc (le bon : plus de 80 %,
        # l'autre : moins de 60 %, mesuré sur les 28 promos).
        occupe = ((L > 110) & (L < 215) & (b > 18) & (a > -4) & (a < 26)) | ((L > 215) & (np.hypot(a, b) < 22))
        e = max((g['etiquette1'], g['etiquette2']), key=lambda m: occupe[m > 0].mean())
        if occupe[e > 0].mean() > .75:
            icones |= e
        # le sablier (beige, au gabarit) ou le bouclier (mauve) du bas à droite, s'il y en a un
        dans = g['sablier'] > 0
        beige = (L > 105) & (L < 200) & (b > 10) & (b < 38) & (a > -2) & (a < 16)
        blanc = (L > 225) & (np.hypot(a, b) < 14)   # (son chiffre blanc : un fond jaune ou orangé n'en a pas)
        mauve = (L > 105) & (L < 190) & (b < -8) & (a > 4)
        ys, xs = np.nonzero(dans)
        bx0, bx1, by0, by1 = xs.min() - 14, xs.max() + 14, ys.min() - 14, ys.max() + 14
        if beige[dans].mean() > .35 and blanc[dans].mean() > .06:
            icones |= cv2.dilate(g['sablier'], CA.rond(2))
        elif mauve[dans].mean() > .3:
            # (le bouclier : sa forme mauve dans la boîte du sablier ; son chiffre blanc est dedans : les trous
            # bouchés ; élargi de son trait sombre)
            m = np.zeros((H, W), np.uint8)
            m[by0:by1, bx0:bx1] = mauve[by0:by1, bx0:bx1]
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
            n2, lbl2, st2, _ = cv2.connectedComponentsWithStats(m, 8)
            if n2 > 1:
                k = max(range(1, n2), key=lambda j: st2[j][4])
                icones |= cv2.dilate(CA.plein(lbl2 == k), CA.rond(7))
        # le coût en haut à gauche, au gabarit, s'il y en a un : un hexagone clair (doré ou argenté)
        if (L > 195)[g['pv'] > 0].mean() > .3:
            pv = cv2.dilate(g['pv'], CA.rond(2))
    # le texte : ses lignes sous le milieu de la carte, la ligne du bas, et l'hexagone de la rareté (celui des dorures)
    # (une promo pleine carte n'a ni texte ni ligne du bas : le détecteur y prenait des objets du dessin)
    texte = np.zeros_like(lignes) if cid in PLEINES else lignes.copy()
    texte[:int(.5 * H)] = 0
    texte = cv2.dilate(texte, np.ones((9, 9), np.uint8))
    dor = ROOT / 'img' / cid.split('-')[0] / 'holo' / f'{stem}.dorure.webp'
    if dor.exists():
        d = cv2.imdecode(np.fromfile(str(dor), np.uint8), cv2.IMREAD_UNCHANGED)
        d = cv2.resize(d[..., 3] if d.ndim == 3 and d.shape[2] == 4 else d if d.ndim == 2 else d[..., 0], (W, H))
        hexa = (d > 80).astype(np.uint8)
        hexa[:int(.935 * H)], hexa[:, :int(.8 * W)] = 0, 0
        if hexa.any():
            coque = np.zeros((H, W), np.uint8)
            cv2.fillConvexPoly(coque, cv2.convexHull(cv2.findNonZero(hexa)), 1)
            texte |= cv2.dilate(coque, CA.rond(4))
    texte = cv2.GaussianBlur(texte.astype(np.float32), (0, 0), 1.2)
    for k, m in (('texte', texte), ('nom', nom), ('pv', pv), ('icones', icones)):
        sauve_l(m.astype(np.float32), MASQUES / f'{stem}.{k}.png')


def style_par_teinte(f, m):
    """Le style du décor d'une carte sans élément : celui de l'élément dont le décor a la teinte."""
    if m.sum() < 400:
        return 'vent'
    lab = cv2.cvtColor(f, cv2.COLOR_BGR2LAB).astype(np.float32)[m > 0]
    a, b = lab[:, 1] - 128, lab[:, 2] - 128
    vif = np.hypot(a, b) > 18
    if vif.mean() < .25:
        return 'glace' if np.median(lab[:, 0]) > 215 else 'vent'   # blanc franc : givre ; pâle : vapeur, vent
    t = np.degrees(np.arctan2(np.median(b[vif]), np.median(a[vif]))) % 360
    for borne, style in ((75, 'feu'), (112, 'cristal'), (175, 'feuille'), (232, 'vent'), (292, 'eau'), (345, 'foudre')):
        if t < borne:
            return style
    return 'feu'


def releve(cid, cat):
    stem = f'{cid}(3)'
    nom, sorte, element = cat[cid]
    f = image(cid)
    lab = CA.lab_de(f)
    auto = MASQUES / f'{stem}.auto.png'
    perso = (cv2.imdecode(np.fromfile(str(auto), np.uint8), cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)
    perso = cv2.resize(perso, (W, H), interpolation=cv2.INTER_NEAREST)
    texte = CA.calque(stem, 'texte')
    bloc = cv2.morphologyEx((texte > .3).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((81, 81), np.uint8))
    autres = np.maximum.reduce([CA.calque(stem, k) for k in ('pv', 'nom', 'icones')])
    imprime = (cv2.dilate(bloc, np.ones((25, 25), np.uint8)) | cv2.dilate((np.maximum(autres, texte) > .2).astype(np.uint8), np.ones((13, 13), np.uint8)))
    # le sujet : pas ce qui est imprimé par-dessus (le détourage prend parfois le bandeau du nom, le coût, une
    # étiquette), sans les miettes, les petits trous bouchés
    perso = perso & (1 - cv2.dilate((autres > .2).astype(np.uint8), np.ones((9, 9), np.uint8)))
    perso = CA.composantes(cv2.morphologyEx(perso, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)), lambda st: st[4] >= 3000)
    perso = perso | CA.composantes(CA.plein(perso) & (1 - perso), lambda st: st[4] < 400)
    sous = cv2.dilate(bloc, np.ones((31, 31), np.uint8))
    lisse = cv2.morphologyEx(cv2.morphologyEx(perso, cv2.MORPH_CLOSE, CA.rond(14)), cv2.MORPH_OPEN, CA.rond(11))
    perso = np.where(sous > 0, lisse, perso).astype(np.uint8)
    part = float(perso.mean())
    secours = ''
    if part < .012:
        # rien de détouré : le sujet des R1 à R3 (calque « perso » des masques) s'il y en a un, sinon rien
        p3 = (CA.calque(stem, 'perso') > .5).astype(np.uint8) & (1 - cv2.dilate((autres > .2).astype(np.uint8), np.ones((9, 9), np.uint8)))
        p3 = CA.composantes(cv2.morphologyEx(p3, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)), lambda st: st[4] >= 3000)
        if p3.mean() > .012:
            perso, secours = p3, 'calque perso'
        else:
            secours = 'sans sujet'
    decor = CA.decor_clair(f, lab, perso, imprime)
    grand = CA.composantes(decor, lambda st: st[4] >= 6000)
    petit = decor & (1 - grand)
    style = CA.ELEMENTS[element]['style'] if element in CA.ELEMENTS else style_par_teinte(f, grand if grand.any() else decor)
    info = dict(carte=cid, sorte=sorte, element=element, style=style, sujet=round(float(perso.mean()), 3),
                effets=int(grand.sum()), etincelles=int(petit.sum()))
    if secours:
        info['secours'] = secours
    return dict(stem=stem, f=f, perso=perso, grand=grand, petit=petit, style=style, info=info)


def reglages(d):
    v = dict(r=3, sans_gravure=True, passepoil=False, peau_traits=True, contour_hors_bloc=True,
             texture=dict(style=d['style'], calques=['c2']), petits=dict(aire=6000, rond=.45, boules=700, force=.6),
             visage=[0, 0, 1, 1], sourcils=[0, 0, 1, 1])
    if STYLES[d['style']].get('courant'):
        v['courant'] = True
    return v


def apercu(d):
    im = d['f'].astype(np.float32) * .55 + 20
    for m, bgr in ((d['grand'], (255, 60, 255)), (d['petit'], (60, 230, 255))):
        w = (m > 0)[..., None] * .6
        im = im * (1 - w) + np.float32(bgr) * w
    im = np.clip(im, 0, 255).astype(np.uint8)
    cv2.drawContours(im, cv2.findContours(d['perso'], cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0], -1, (255, 255, 255), 3)
    im = cv2.resize(im, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    cv2.putText(im, f"{d['stem'][3:]} {d['style']}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, .42, (255, 255, 255), 1, cv2.LINE_AA)
    return im


def fais(cid, cat, planche):
    stem = f'{cid}(3)'
    if not CA.brouillon(stem):
        return {}
    d = releve(cid, cat)
    if d['info'].get('secours') == 'sans sujet':
        print(stem, 'SANS SUJET : pas de calques', flush=True)
        return {}
    nom_style = STYLES[d['style']]['nom']
    CA.ecrit(d, [('c2', f'Decor back (effets : {nom_style})', '#9dff6b', d['grand'], .9),
                 ('c3', 'Decor back (étincelles)', '#ffd84f', d['petit'], .9),
                 ('perso', 'Personnage', '#4fd8ff', d['perso'], 1.2)])
    if cid.startswith('GCG-PR'):
        # une promo : ses calques « fond » et « perso » aussi, pour que tools/masques.py publie ses six calques
        # comme ceux des cartes de boosters (vue « Masques », texte reposé par-dessus le holo)
        sauve_l(np.ones((H, W), np.float32), MASQUES / f'{stem}.fond.png')
        sauve_l(d['perso'].astype(np.float32), MASQUES / f'{stem}.perso.png')
    if planche:
        cv2.imencode('.jpg', apercu(d), [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(str(Path(planche) / f'{stem}.jpg'))
    print(stem, json.dumps(d['info'], ensure_ascii=False), flush=True)
    return {f'{cid}#3': reglages(d)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cartes', nargs='*', help='numéros de carte ; toutes les R3 d\'action et d\'accessoire par défaut')
    ap.add_argument('--planche', help="dossier où écrire un aperçu par carte")
    ap.add_argument('--procs', type=int, default=8)
    args = ap.parse_args()
    cat = catalogue()
    voulu = [c for c in (args.cartes or list(cat)) if c in cat]
    if args.planche:
        Path(args.planche).mkdir(parents=True, exist_ok=True)
    # d'abord, à la suite (les modèles ne se chargent qu'une fois) : ce qui est imprimé sur les promos, puis le
    # détourage automatique de chaque carte (celui de la page s'il existe : personnages/textes-bouches/)
    import personnage as P
    for c in voulu:
        if c.startswith('GCG-PR') and CA.brouillon(f'{c}(3)'):
            calques_promo(c)
        if not (MASQUES / f'{c}(3).auto.png').exists():
            # (pas P.auto : il refait le détourage de la page dès que l'image de la carte est plus récente que lui,
            # ce qui arrive dans une copie fraîche du dépôt ; un détourage de la page qui existe est repris tel quel)
            import masques as M
            page = M.PERSONS_34 / f'{c}(3).png'
            if not page.exists():
                M.seg_34(P.source(f'{c}(3)'), page)
            P.save_l(P.load_l(page, P.SIZE), MASQUES / f'{c}(3).auto.png')
            print('détourage', c, flush=True)
    from concurrent.futures import ProcessPoolExecutor
    tout = json.loads(CA.REGLAGES.read_text('utf-8')) if CA.REGLAGES.exists() else {}
    with ProcessPoolExecutor(max(1, min(args.procs, len(voulu)))) as ex:
        for s in ex.map(fais, voulu, [cat] * len(voulu), [args.planche] * len(voulu)):
            tout.update(s)
    lignes = [f'{json.dumps(k)}:{json.dumps(v, ensure_ascii=False, separators=(",", ":"))}' for k, v in sorted(tout.items())]
    CA.REGLAGES.write_text('{\n' + ',\n'.join(lignes) + '\n}\n', 'utf-8')


if __name__ == '__main__':
    main()
