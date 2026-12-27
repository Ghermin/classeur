"""Holo « amazing » des autres R3/R4, d'après le scan de leur face (demandé le 2026-12-08, à la suite de Noëlle R4).

Même rendu et mêmes masques que tools/amazing.py (dont il reprend les fonctions), mais sans rien de propre à une carte :
  1. gravure : relevée sur la FACE scannée à 1200 dpi (c'est là que la gravure est bien placée ; sur le dos, la même
     gravure est décalée de plusieurs millimètres : 77 px sur Keqing), en pleine résolution, par le débruitage spectral
     adaptatif d'amazing.py (debruite). Deux passes : le fond (bande serrée autour de sa période, mesurée sur le scan ;
     grandes fenêtres : la gravure y est faible, sous la toile de la face) et le personnage (bande large : chaque
     vêtement a la sienne). Quand le dos de la carte est scanné (l'illustration sans texte, où la gravure est nette),
     sa gravure est recalée sur celle de la face (corrélation, puis affine par blocs) et la remplace là où le recalage
     est sûr ; sinon la face seule. Sa force suit ce que le scan montre : pas de gravure là où il n'en montre pas ;
  2. personnage : le calque « perso » de l'éditeur de calques (tools/.cache/masques/), en attendant les masques
     dessinés à la main ; ce qui est imprimé par-dessus (texte, goutte, nom, icônes) : ses autres calques ;
  3. contour : une ligne fine et lisse sur le trait sombre imprimé au bord du personnage (contour_fin) ;
  4. traits intérieurs : crêtes sombres de la face ; arêtes : les traits clairs imprimés (éclairs, arêtes des cubes,
     méduses… : traits_clairs), à la place de l'arête des cristaux de Noëlle.

Sorties : comme amazing.py (img/<série>/holo/<carte>(4).<nom>.webp) ; affiche la ligne à reporter dans AMAZING
(js/app.js) : la couleur dominante de la carte, et la même, claire. Intermédiaires dans tools/.cache/amazing/.

    python tools/amazing_faces.py [carte…] [--refaire]

Les scans restent dans ~/Pictures/Numérisations (jamais dans un dépôt).
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import amazing as am
import lineart
import effets_elements
import textures_scene

W, H, N = am.W, am.H, am.NATIF
FACES = 'Numérisation_20261208 (3).png'  # cinq R4 de face
DOS = 'Numérisation_20261205 (7).png'    # trois dos de R4
FACES_R3A = 'Numérisation_20261208 (4).png'  # cinq R3 de face (booster 1)
FACES_R3B = 'Numérisation_20261209.png'      # sept R3 de face (booster 2)
# (« Numérisation_20261205 (5) » et « (6) », dix-huit dos du booster 1 : pas ceux des R3, d'autres exemplaires, sans leur
# gravure ; plus utilisés depuis le 2026-12-22, voir docs/holo-cartes.md)
DOS_C = 'Numérisation_20261209 (2).png'      # neuf dos debout (2026-12-09)
DOS2_C = 'Numérisation_20261209 (3).png'     # huit dos couchés d'un quart de tour (2026-12-09 : les traits verticaux)
DOS2_D = 'Numérisation_20261209 (4).png'     # huit autres dos couchés (2026-12-09)
MARGE = 60
# la carte dans chaque scan (x0, y0, x1, y1) ; rareté
# par carte : le visage (x0, y0, x1, y1 ; pas de gravure dessus, ses traits allégés) et ses sourcils (leurs traits
# encore plus légers ; demandé le 2026-12-09 sur Xingqiu)
PLIS = .35  # l'éclat des plis des vêtements, discret (« pas trop shiny »)
SCINTILLE = .85  # l'éclat des lignes brillantes sous un calque « Scintille… »
DECOR_TRACE = {}  # le décor tel que tracé (évidé), par carte : calques_dessin le remplit
# (ces réglages sont rangés par clé de CARTES : « <carte> » pour la rareté qu'elle y a, « <carte>#4 » pour l'autre)
CHEVRONS = {'GCG02B-C022', 'GCG02B-C022#4'}  # fond en chevrons, relevé sur la face (le ciel de Xingqiu R3 ; R4 : le même)
# tissu dessiné (sergé), pas relevé : vêtements sans gravure nette sur le scan ; Chongyun R3 : demandé le 2026-12-11
TISSAGE = {'GCG02B-C022', 'GCG02B-C022#4', 'GCG01B-C002', 'GCG01B-C002#4', 'GCG01B-C001', 'GCG01B-C001#4', 'GCG01B-C008', 'GCG01B-C008#3', 'GCG01B-C003', 'GCG01B-C003#4'}
FORCE_TISSU = .5  # la texture tissu du personnage, quand la carte a ses calques (« pas trop de brillance dessus »)
# lineart par la texture (essai demandé le 2026-12-10 sur Xingqiu R3, comme son épée, puis le même jour sur toutes
# les R3 et R4 « amazing ») : contour et traits intérieurs ne sont plus tracés dans leur couleur ; sur leur bande, la
# texture de dessous brille à plein ; LINEART_CREUX : le niveau entre ses lignes (l'épée : ,75)
LINEART_CREUX = .55
# fond en mosaïque de petits secteurs rayés, redessiné au propre (essayé sur Chongyun R3 le 2026-12-11, « base-toi sur
# ce qu'on a fait sur Xingqiu et Noëlle », puis remplacé le même jour par la maille de flocons, `maille_flocons` de
# VISAGES ; gardé pour les R3 du booster 1 qui ont ce labyrinthe : C006, C013, C015) : mosaique_nette
MOSAIQUE = set()
# ce que calques_dessin range à part dans les calques de décor (par carte et rareté) : `fantome` (les talismans, texture
# fantomatique), `petits` (flocons et boules de neige d'un calque en glace : seulement brillants), `boules`
DECOR_PLUS = {}
# les cartes dont l'utilisateur a réglé le lineart lui-même (Xingqiu, Chongyun R3 ; Noëlle a ses outils) gardent le leur ;
# toutes les autres prennent les traits en courbes de tools/lineart.py (demandé le 2026-12-26 : « corriger tous les
# linearts pour qu'ils soient bien clean sans boule boucles / superpositions et coupures »)
LINEART_GARDE = {'GCG02B-C022', 'GCG02B-C022#4', 'GCG01B-C002'}
BRILLANCE_DOREE = {'GCG02B-C022', 'GCG02B-C022#4'}  # un calque « Brillance… » ne brille que sur son or (le nœud de Xingqiu R3)
VISAGES = {
    # Chongyun R3 (2026-12-11) : visage sous la frange, cou à peine visible ; cheveux bleu pâle ; plis : le manteau
    # (2026-12-11 : « texture de glace sur le décor front, texture tissu sur ses vêtements, gravures flocons dans le
    # background, contour léger sur les contours d'arbres ») livre : pas de tissu sur la carte de glace qu'il tient ;
    # main : sa main levée et son bandage ; glace : les calques de décor en texture de glace ; flocons : gravés dans le
    # fond ; contour_decor : un contour léger au bord de ces calques (force)
    # (le même jour, « base-toi sur ce qu'on a fait sur Xingqiu et Noëlle » : peau, comme les calques « Sans texture »
    # de Xingqiu : le cou, le poing à la ceinture, la jambe sous le short, le doigt et le pouce de la main levée, sans
    # tissu ni traits ; dorure_zones : le bracelet, l'ornement doré du tablier et le short doré (dorure_pale : jusqu'à son reflet crème et sous le texte), de l'or en plaques,
    # remplis comme les dorures ; cheveux_pleins : ses cheveux bleu
    # pâle, presque blancs par endroits, n'ont de tissu nulle part dans leur rectangle ; passepoil : pas de passepoil
    # bleu ciel, pris en tirets sur ce costume tout bordé de bleu pâle)
    # (puis, toujours le 2026-12-11 : « un petit effet de contouring léger au niveau des arbres, pour les faire
    # ressortir un peu du background ; dans le décor au niveau des talismans, et dans le talisman qu'il tient dans sa
    # main, je ne veux pas de texture glace, mais plutôt une texture "fantomatique" ; pour les flocons, juste du
    # shiny ; pour la glace qui passe devant et derrière Chongyun, texture glace/frost ; pour le background, je veux
    # bien une gravure comme Noëlle mais avec des flocons sans trop de détails, mais bien l'effet de texture comme les
    # hexagones de Noëlle ; et pour les petites boules de neige on mettra juste du shiny tranquilou ; effet de dorures
    # sur ses vêtements dorés, comme les dorures de Xingqiu » : contour_decor (force et largeur de la bande au bord du
    # calque) et decor_force (la brillance du calque lui-même, atténuée : son contour ressort) ; maille_flocons : le
    # fond, une maille d'hexagones à flocons, à la place de la mosaïque du scan et des flocons gravés au hasard)
    # (2026-12-12, « son fond hexagonal n'est pas terrible, trouve une texture convenable ? » : d'abord cristal_neige,
    # un seul grand cristal de neige derrière lui, à la place de la maille de flocons ; puis, le même jour, « essaye
    # texture stalactites peut etre ? » : stalactites, des pointes de glace qui pendent du haut de la carte ; de même
    # sur sa R4 ; `cristal_neige=dict(anneau=150)` remet le cristal)
    # (2026-12-27, « il faut un effet de stalactite mais subtil, un peu comme des cristaux de glace, là c'est des
    # grosses lignes brouillons » : les stalactites retirées, R3 et R4 ; le fond est la scène « cristaux » de
    # tools/textures_scenes.json ; `stalactites=dict()` les remet, la clé passe avant la scène)
    'GCG01B-C002': dict(visage=(620, 420, 850, 600), sourcils=(640, 435, 845, 470), plis=700,
                        peau=[(645, 545, 760, 615), (548, 950, 645, 1090), (702, 1772, 848, 1872), (962, 410, 1002, 510), (920, 530, 962, 600)],
                        dorure_zones=[(430, 905, 548, 1070), (700, 1005, 905, 1495), (640, 1590, 960, 1800)],
                        dorure_pale=[(600, 1590, 980, 1810)],
                        cheveux=(500, 200, 900, 560), cheveux_pleins=True, passepoil=False, main=(930, 540, 1045, 660),
                        livre=[(970, 265), (1000, 295), (1045, 350), (1040, 415), (1005, 520), (960, 520), (945, 415), (948, 340)],
                        # (retouches du 2026-12-11, voir plus haut) glace : la glace de devant (c1) et de derrière (c2) ;
                        # fantome : par calque, un point dans chaque talisman du décor, fantome_livre : celui qu'il tient (la lueur de leur bord, et la vague de l'appli) ;
                        # petits : dans les calques en glace, les pièces rondes de moins de `aire` px (flocons, boules
                        # de neige) brillent seulement, celles de moins de `boules` px (boules de neige) à `force`
                        glace=('c1', 'c2'), fantome=dict(c1=[(64, 825), (266, 764), (346, 1056), (126, 1878)], c4=[(196, 428), (925, 1145)]),
                        fantome_livre=True, petits=dict(aire=7000, rond=.5, boules=900, force=.55),
                        contour_decor={'c3': dict(force=.75, large=3.5)}, decor_force={'c3': .45}),
    # Chongyun R4 (2026-12-11 : les mêmes effets que sa R3, sur une autre illustration ; calques : un premier jet relevé
    # sur l'image, mêmes noms et même ordre que ceux de la R3). peau : le cou, les doigts levés, le poing à la
    # ceinture, la jambe ; dorure_zones : tout l'or sous la ceinture (bande du milieu, ornements du tablier, galons,
    # revers de la botte, bracelet), et les nuages du pan du manteau ; fantome : les talismans vifs (c1) et ceux du
    # fond, pâles (c4) ; la pointe de glace qu'il tient est dans « Décor front », en glace ; petits : rond à 0,4 (des
    # flocons à moitié cachés) ; visage_poly, peau_poly : son visage et son poing, d'une peau presque blanche que la
    # couleur ne reconnaît pas, en polygones
    'GCG01B-C002#4': dict(visage=(570, 425, 790, 585), sourcils=(600, 428, 790, 455), plis=560,
                          visage_poly=[(572, 478), (600, 445), (660, 432), (730, 438), (792, 455), (795, 495), (772, 530), (742, 558), (715, 568), (690, 565), (650, 545), (615, 530), (580, 522)],
                          peau_poly=[[(930, 940), (960, 930), (1005, 935), (1010, 960), (995, 975), (940, 972)]],
                          peau=[(680, 530, 760, 600), (800, 210, 850, 300), (920, 925, 1015, 1020), (890, 1690, 1030, 1920)],
                          dorure_zones=[(800, 925, 920, 1060), (690, 885, 750, 965), (520, 1020, 700, 1210), (705, 1040, 800, 1260), (790, 1250, 845, 1476),
                                        (480, 1240, 545, 1330), (420, 1320, 490, 1400), (330, 1390, 520, 1670), (640, 1470, 700, 1660),
                                        (930, 1440, 1120, 1710)],
                          cheveux=(440, 210, 815, 530), cheveux_pleins=True, passepoil=False, main=(795, 210, 860, 305),
                          glace=('c1', 'c2'), fantome=dict(c1=[(238, 530), (400, 830), (150, 1000), (1150, 850)], c4=[(322, 300), (1218, 515), (1012, 615)]),
                          petits=dict(aire=7000, rond=.4, boules=900, force=.55),
                          contour_decor={'c3': dict(force=.75, large=3.5)}, decor_force={'c3': .45}),
    # Ganyu R3 et R4 (2026-12-11 : calques relevés d'office, premier jet ; la logique de Chongyun) : « Nenuphars » (c3)
    # comme ses arbres (contour léger, brillance atténuée) ; « Decor back » (c2), les volutes de givre et le lotus de
    # glace, en glace ; « Décor front » (c1) : l'orbe (un rond : il brille en entier), les flocons, les lotus jaunes ;
    # « Sans texture (cheveux, cornes) » ; visage en polygone (peau très claire) ; peau : l'épaule ; dorure_zones : le
    # col ou la clochette, les ornements de la taille et des jambes, l'or de l'arc ; fond en maille de flocons
    # (2026-12-12 : personnage repris sous le texte, jambes, chaussures, pans du manteau, arc entier ; dorure_zones
    # étendues à l'or qui s'y trouve : pompon, sangles des chaussures, ornement de la jambe repliée, bas de l'arc)
    # (2026-12-12, « Oui, devant » : le grand arc de glace qui croise ses jambes, sorti de « Decor back » et rangé
    # au-dessus du personnage, « Glace devant (arc) » (c6), en glace lui aussi : il passe sur les jambes)
    'GCG01B-C001': dict(visage=(510, 425, 725, 615), sourcils=(520, 430, 700, 480),
                        visage_poly=[(515, 450), (560, 430), (640, 440), (710, 480), (720, 540), (690, 580), (640, 605), (590, 610), (555, 590), (525, 540)],
                        peau=[(670, 670, 810, 900)], cheveux=(440, 205, 940, 660), passepoil=False,
                        dorure_zones=[(460, 620, 620, 780), (380, 880, 760, 1310), (1060, 480, 1210, 870), (1000, 1030, 1170, 1520),
                                      (755, 1270, 830, 1360), (838, 1780, 900, 1915), (860, 1590, 960, 1645)],
                        glace=('c2', 'c6'), petits=dict(aire=7000, rond=.4, boules=900, force=.55),
                        gravure=dict(style='glace'), contour_decor={'c3': dict(force=.6, large=3.0)}, decor_force={'c3': .4}),
    'GCG01B-C001#4': dict(visage=(680, 430, 890, 610), sourcils=(690, 440, 880, 470),
                          visage_poly=[(690, 470), (760, 440), (860, 440), (885, 480), (880, 540), (850, 580), (800, 605), (770, 600), (725, 570), (700, 530)],
                          peau=[(860, 630, 965, 780)], cheveux=(590, 215, 1040, 640), passepoil=False,
                          dorure_zones=[(560, 620, 830, 720), (480, 760, 835, 1360), (1090, 1200, 1270, 1420), (890, 1300, 1090, 1720),
                                        (540, 1690, 600, 1900), (318, 1780, 360, 1920)],
                          glace=('c2', 'c6'), petits=dict(aire=7000, rond=.4, boules=900, force=.55),
                          gravure=dict(style='glace'), contour_decor={'c3': dict(force=.6, large=3.0)}, decor_force={'c3': .4}),
    # Ayaka R3 et R4 (2026-12-12, « tu peux enchainer sur ayaka » : ses calques relevés d'office repris par Claude,
    # premier jet ; réglages d'office gardés : visage, sourcils, cheveux). R3 : pas de glace sur cette illustration ;
    # « Décor front (pétales) » (c1) : les pétales, seulement brillants. R4 : « Decor back (glace) » (c2), les grands
    # arcs de glace et la traînée du bas, et « Glace devant (arc) » (c7), la pointe d'arc qui passe devant la jupe,
    # en glace ; « Décor front (pétales) » (c1) : pétales, étoile, flocon ; dorure_zones : la coiffe, les galons du col, des manches et des
    # gants, l'emblème, la tassette, la spirale et l'ourlet de la jupe, l'éventail (R4)
    'GCG01B-C003': dict(visage=(504, 436, 681, 597), sourcils=(510, 455, 675, 493), cheveux=(420, 304, 764, 648),
                        visage_poly=[(673, 445), (681, 499), (659, 573), (594, 597), (576, 596), (553, 586), (519, 551), (504, 515), (508, 491), (564, 456), (608, 436), (666, 440)],
                        passepoil=False, peau_traits=True, contour_hors_bloc=True, gravure=dict(style='glace'),
                        dorure_zones=[(440, 215, 700, 345), (690, 560, 1000, 850), (550, 725, 670, 850), (350, 770, 500, 900), (1090, 880, 1180, 940),
                                      (910, 935, 1230, 1170), (440, 1090, 1030, 1420)]),
    'GCG01B-C003#4': dict(visage=(633, 464, 807, 613), sourcils=(639, 481, 801, 517), cheveux=(550, 328, 890, 668),
                          visage_poly=[(807, 519), (792, 566), (751, 599), (697, 613), (654, 569), (633, 513), (633, 503), (667, 465), (727, 464), (760, 469), (804, 492)],
                          passepoil=False, peau_traits=True, contour_hors_bloc=True, glace=('c2', 'c7'), gravure=dict(style='glace'),
                          dorure_zones=[(580, 225, 860, 345), (800, 560, 1030, 780), (415, 575, 660, 880), (690, 700, 810, 790), (1185, 480, 1260, 580),
                                        (240, 860, 305, 915), (20, 760, 290, 1050), (350, 1040, 1250, 1420)]),
    # Keqing R4 et R3 (2026-12-11 : calques relevés d'office, premier jet ; le thème est la foudre) : `foudre`, les
    # calques de décor en foudre (« Décor front » c1 : les éclairs ; « Decor back » c2 : les arcs d'énergie) : texturés
    # en lignes brisées et filaments, parcourus par le courant (« v ») ; fond en maille d'éclairs ; la lame de la R4 en
    # calque « Scintille » ; cheveux en calque « Sans texture » ; visage en polygone (peau très claire)
    'GCG01B-C008': dict(visage=(640, 400, 860, 610), sourcils=(650, 430, 850, 470),
                        visage_poly=[(655, 470), (700, 440), (790, 440), (850, 470), (845, 530), (800, 585), (760, 605), (720, 590), (670, 540)],
                        peau=[(750, 690, 900, 870), (940, 640, 1040, 720)], cheveux=(500, 240, 880, 640), passepoil=False,
                        dorure_zones=[(700, 235, 845, 402), (530, 330, 610, 410), (800, 545, 860, 625), (585, 680, 715, 775), (685, 860, 765, 945), (540, 1030, 640, 1110), (595, 1130, 640, 1190), (620, 1000, 880, 1335), (880, 870, 1050, 1240), (1050, 870, 1130, 970), (1080, 970, 1150, 1080), (1000, 480, 1055, 530), (800, 1290, 870, 1425)],
                        foudre=('c1', 'c2'), gravure_scan=True,
                        # (2026-12-27 : « essaye de faire de la même façon pour les layers de la r4 ») ses calques et ses réglages
                        # suivent ceux de sa R3 ; cheveux et peau ne sont plus des calques mais des zones sans tissu
                        dorure_garde=True, sans_dorure=[(765, 1425, 845, 1495)], foudre_pleine=True, sous_texte=True, force_fond=.6,
                        scintille_devant=True,  # (2026-12-27) l'épée passe au-dessus de la foudre de devant
                        # (calques de l'utilisateur, 2026-12-27) comme sur la R3 : tissage sur le violet foncé seulement
                        tissus=('serge', None, 'serge', None, None, None),
                        contour_decor={'c3': dict(force=.6, large=3.0)}, decor_force={'c3': .4},
                        sans_tissu=[[(381, 951), (390, 951), (425, 924), (429, 914), (421, 907), (451, 884), (460, 841), (445, 832), (459, 824), (472, 833), (461, 877), (467, 878), (488, 853), (495, 857), (609, 774), (579, 710), (574, 710), (574, 717), (584, 740), (556, 727), (530, 702), (489, 770), (494, 770), (508, 751), (543, 769), (596, 765), (601, 771), (593, 777), (493, 781), (484, 774), (456, 811), (450, 803), (439, 801), (475, 753), (475, 749), (467, 748), (462, 707), (476, 638), (484, 701), (492, 721), (490, 729), (497, 727), (527, 686), (514, 668), (506, 646), (504, 597), (522, 518), (530, 500), (538, 495), (550, 464), (569, 465), (573, 469), (575, 492), (597, 529), (608, 531), (633, 563), (656, 578), (665, 575), (657, 544), (666, 534), (666, 527), (657, 515), (655, 490), (663, 477), (683, 470), (692, 481), (720, 474), (727, 482), (726, 499), (730, 502), (742, 498), (761, 500), (778, 490), (791, 471), (798, 471), (809, 486), (804, 505), (805, 547), (815, 546), (839, 505), (879, 520), (915, 523), (988, 485), (1019, 474), (1056, 467), (1087, 473), (1115, 496), (1119, 506), (1113, 538), (1090, 567), (1089, 575), (1106, 577), (1130, 566), (1136, 576), (1130, 623), (1116, 651), (1099, 667), (1075, 677), (1077, 685), (1086, 686), (1108, 681), (1136, 664), (1173, 618), (1192, 573), (1203, 517), (1202, 485), (1210, 475), (1233, 508), (1240, 543), (1248, 543), (1249, 509), (1229, 453), (1221, 449), (1200, 451), (1193, 415), (1161, 393), (1151, 369), (1132, 348), (1116, 347), (1093, 353), (1022, 394), (1008, 350), (1000, 339), (991, 339), (991, 364), (984, 391), (954, 439), (932, 454), (878, 454), (855, 438), (850, 398), (839, 389), (817, 350), (798, 327), (768, 308), (765, 292), (751, 277), (741, 277), (729, 293), (677, 288), (637, 299), (583, 260), (560, 253), (551, 279), (546, 329), (531, 341), (531, 348), (542, 353), (565, 353), (573, 330), (581, 321), (587, 321), (601, 335), (606, 348), (569, 402), (546, 391), (530, 370), (517, 372), (507, 426), (498, 430), (475, 484), (374, 647), (348, 707), (340, 749), (342, 785), (361, 827), (376, 882), (394, 920)], [(750, 263), (749, 269), (775, 289), (803, 318), (823, 347), (830, 349), (819, 319), (813, 274), (803, 243), (789, 242)], [(917, 689), (896, 687), (889, 680), (872, 687), (850, 742), (826, 780), (826, 789), (818, 790), (785, 771), (770, 772), (769, 780), (779, 793), (765, 813), (751, 822), (751, 828), (808, 851), (867, 862), (889, 815), (890, 796), (898, 788), (917, 716)], [(1008, 657), (960, 654), (956, 658), (958, 675), (943, 689), (942, 706), (956, 707), (961, 714), (968, 714), (976, 701), (1006, 692), (1011, 668)], [(674, 576), (676, 584), (687, 593), (689, 603), (719, 607), (730, 602), (728, 595), (682, 575)], [(865, 587), (872, 598), (870, 615), (878, 615), (890, 605), (922, 625), (936, 624), (947, 633), (963, 625), (981, 628), (988, 621), (990, 584), (986, 578), (972, 579), (954, 568), (933, 573), (941, 568), (941, 562), (924, 553), (915, 556), (909, 549), (872, 564)]]),
    'GCG01B-C008#3': dict(visage=(720, 400, 950, 615), sourcils=(730, 420, 940, 460),
                          # (2026-12-27) tissus : par couleur de vêtement, de la plus sombre à la plus claire : le tissage seulement
                          # sur le violet foncé (le plus sombre du corsage et les gants ; les pans de la robe, la manche, la traîne) ;
                          # rien sur les collants, la doublure bleue, les manchettes et les voiles clairs
                          tissus=('serge', None, 'serge', None, None, None),
                          visage_poly=[(735, 460), (790, 425), (900, 430), (945, 470), (940, 530), (890, 585), (835, 610), (790, 590), (745, 535)],
                          peau=[(640, 600, 760, 720), (500, 880, 700, 1200), (1020, 620, 1150, 1030), (760, 560, 850, 620)], cheveux=(590, 210, 1000, 640), passepoil=False,
                          # (2026-12-27 : « ajoute les dorures sur ses vetements » : tout l'or relevé est gardé, `dorure_garde`)
                          dorure_zones=[(810, 220, 1000, 430), (630, 290, 700, 350), (540, 620, 695, 770), (900, 600, 1060, 730), (700, 800, 945, 1010), (690, 1000, 1110, 1425), (110, 1040, 300, 1400), (640, 1030, 900, 1170)],
                          dorure_garde=True, sans_dorure=[(770, 1428, 840, 1492)],
                          foudre=('c1', 'c2'), gravure=dict(style='foudre'),
                          # calques de l'utilisateur (2026-12-27) : « Montagnes » (c3), contour léger et brillance atténuée,
                          # comme les arbres de Chongyun ; `sans_tissu` : ce qui n'est pas du tissu dans son « Personnage »
                          # (les cheveux, l'épée dans son dos, la garde de celle qu'elle tient), sans toucher à ses calques
                          contour_decor={'c3': dict(force=.6, large=3.0)}, decor_force={'c3': .4},
                          # (2026-12-27) foudre_pleine : ses éclairs sont tracés avec leur aura, la brillance suit la clarté
                          # imprimée dedans (le clair brille, l'aura non ; ni bordure ni double contour) ; sous_texte : les effets passent sous le texte, reposé par-dessus ;
                          # force_fond : la gravure du ciel moins visible
                          foudre_pleine=True, sous_texte=True, force_fond=.75,
                          sans_tissu=[[(948, 259), (939, 253), (932, 254), (901, 271), (877, 248), (841, 228), (836, 230), (841, 233), (837, 242), (831, 238), (831, 245), (867, 282), (807, 265), (766, 270), (736, 236), (702, 215), (698, 200), (673, 198), (665, 201), (614, 280), (572, 400), (557, 432), (513, 493), (488, 512), (450, 531), (341, 568), (312, 582), (263, 616), (203, 670), (172, 681), (111, 727), (86, 755), (83, 782), (90, 805), (113, 828), (148, 850), (198, 860), (276, 863), (290, 867), (306, 878), (308, 887), (304, 899), (298, 906), (284, 912), (230, 914), (200, 906), (191, 911), (196, 922), (226, 939), (260, 945), (296, 943), (329, 931), (373, 907), (389, 894), (389, 887), (375, 871), (332, 838), (311, 784), (340, 792), (374, 791), (390, 795), (435, 789), (434, 803), (437, 806), (439, 801), (453, 799), (455, 780), (452, 774), (522, 707), (545, 670), (558, 634), (563, 582), (600, 525), (623, 453), (625, 458), (635, 463), (633, 469), (640, 469), (650, 486), (650, 478), (665, 490), (666, 479), (687, 526), (719, 566), (696, 550), (732, 590), (736, 585), (745, 596), (748, 590), (769, 595), (771, 592), (747, 573), (743, 565), (748, 553), (729, 533), (731, 525), (751, 529), (757, 524), (741, 512), (737, 503), (738, 475), (728, 467), (724, 454), (726, 442), (758, 429), (767, 434), (767, 439), (755, 447), (775, 450), (786, 445), (803, 460), (802, 478), (820, 472), (833, 461), (838, 463), (834, 474), (846, 476), (849, 474), (847, 466), (865, 449), (874, 449), (872, 439), (882, 419), (887, 417), (894, 432), (899, 486), (881, 539), (864, 560), (851, 559), (799, 590), (797, 613), (802, 619), (824, 620), (823, 631), (832, 637), (842, 638), (841, 658), (877, 672), (882, 671), (898, 618), (912, 620), (921, 640), (934, 640), (937, 645), (940, 642), (939, 627), (929, 608), (927, 561), (930, 545), (947, 517), (957, 490), (962, 464), (962, 413), (957, 409), (955, 415), (945, 413), (934, 404), (929, 390), (930, 370), (926, 355), (913, 329), (892, 300), (896, 290), (905, 290), (932, 329), (934, 342), (943, 347), (944, 332), (946, 335), (953, 326)],
                                      [(635, 395), (660, 480), (575, 635), (540, 740), (515, 825), (475, 835), (490, 875), (445, 945), (385, 962), (440, 780), (445, 780), (560, 600)],
                                      [(240, 1195), (285, 1098), (338, 1148), (298, 1262), (345, 1250), (338, 1385), (252, 1390)]]),
    'GCG02B-C022': dict(visage=(740, 390, 920, 610), sourcils=(765, 395, 915, 462), peau=[(670, 430, 765, 640)], plis=570, sol=1420,
                        # pas de tissu (TISSAGE) : les cheveux (le bleu sombre dans ce rectangle), le livre, la main
                        cheveux=(590, 220, 1010, 580), livre=[(860, 520), (1080, 455), (1140, 600), (1120, 700), (960, 770), (870, 640)],
                        main=(880, 680, 1010, 940),
                        sans_dorure=[(215, 860, 330, 1140), (440, 1240, 535, 1300)], plastron=(650, 690, 800, 1010)),  # peau : le cou ; plis : sous les cheveux ; sans_dorure : la breloque de la manche, deux pièces du galon de l'ourlet ; plastron : le jabot blanc et ses brandebourgs, sans traits
    # Xingqiu R4 (2026-12-10) : une autre illustration ; les sourcils sont sous la frange (son bord), pas de livre ; sol :
    # là où la brume et la mer commencent
    'GCG02B-C022#4': dict(visage=(650, 380, 860, 600), sourcils=(680, 425, 840, 452), peau=[(690, 560, 790, 635)], plis=600, sol=1300,
                          cheveux=(500, 230, 940, 570), plastron=(690, 730, 870, 1010),
                          # dorures : les nuages de la cape (épais) remplis, les galons fins sur le bleu marine relevés ;
                          # ondes : l'ovale dessiné dans l'eau à ses pieds (ajusté sur ses arcs : centre, demi-axes, angle)
                          dorure_max=40, dorure_fine=True, dorure_relative=True, galons=6, bijou_or=True,
                          # la lame (pour son contour, sans calque Scintille) : son axe et sa demi-largeur, mesurés sur
                          # l'ancien calque ; son contour plus large (9 px) et plus brillant
                          lame=dict(centre=(87.6, 857.4), axe=(.7225, .6914), demi=62, fin=190),
                          contour_lame=3, eclat_lame=1.0, clarte_lame=235,
                          sans_effet=(318, 995, 420, 1095),  # le pommeau
                          ondes=dict(centre=(666, 1756), axes=(709, 220), angle=5.0, periode=350.0)),
}

CARTES = {
    # Keqing R4 et R3 (demandé le 2026-12-11 : « essaye de faire Keqing R3 et 4, en te basant sur nos fonctionnements et
    # en gardant en tête que le thème c'est la foudre ici, pour les effets et textures ») : sur des calques, fond et
    # tissu dessinés, sans relire les scans (`periode` : 5,3 px, mesurée sur ses scans au premier passage ; ses scans,
    # gardés ici pour mémoire : `scans`)
    'GCG01B-C008': dict(r=4, depuis='GCG01B-C008', periode=5.3,
                        scans=dict(face=(FACES, (3488, 5096, 6560, 9336)), dos=(DOS, (4920, 7256, 7960, 11472)), dos2=(DOS2_C, (4983, 6870, 9275, 9956)))),
    'GCG01B-C008#3': dict(r=3, depuis='GCG01B-C008', periode=5.3),
    'GCG01B-C018': dict(r=4, face=(FACES, (3432, 568, 6488, 4800)), dos=(DOS, (4800, 1912, 7896, 6168)), dos2=(DOS2_C, (4894, 10135, 9165, 13206))),
    'GCG02B-C023': dict(r=4, face=(FACES, (3432, 9552, 6544, 13776)), dos=(DOS_C, (0, 827, 3094, 5089)), dos2=(DOS2_C, (393, 3500, 4662, 6586))),
    'GCG02B-C035': dict(r=4, face=(FACES, (192, 9528, 3304, 13720)), dos2=(DOS2_D, (4707, 591, 9058, 3737))),
    # R3 scannées de face (demandé le 2026-12-09 : « le même process que pour Noëlle ») ; avec leur dos (l'illustration
    # des R1 à R3 sans texte) quand il est scanné. Cartes repérées dans les scans et reconnues par SIFT
    'GCG01B-C002': dict(r=3, face=(FACES_R3A, (3575, 4982, 6662, 9236)), dos=(DOS_C, (3232, 680, 6296, 4900)), dos2=(DOS2_C, (5051, 3540, 9342, 6630))),
    'GCG01B-C006': dict(r=3, face=(FACES_R3A, (288, 5023, 3369, 9269)), dos=(DOS_C, (6520, 664, 9544, 4864)), dos2=(DOS2_C, (4946, 179, 9204, 3246))),
    'GCG01B-C013': dict(r=3, face=(FACES_R3A, (3483, 9431, 6641, 13711)), dos=(DOS_C, (0, 5256, 3072, 9496)), dos2=(DOS2_C, (291, 6791, 4585, 9939))),
    'GCG01B-C015': dict(r=3, face=(FACES_R3A, (3570, 585, 6674, 4828)), dos=(DOS_C, (3168, 5144, 6248, 9376)), dos2=(DOS2_C, (365, 215, 4697, 3327))),
    'GCG01B-C018#3': dict(r=3, face=(FACES_R3A, (210, 9473, 3291, 13705)), dos=(DOS_C, (3232, 9584, 6336, 13816)), dos2=(DOS2_D, (299, 10595, 4545, 13636))),
    'GCG02B-C019': dict(r=3, face=(FACES_R3B, (3441, 9363, 6544, 13607)), dos2=(DOS2_D, (4823, 7222, 9110, 10342))),
    'GCG02B-C022': dict(r=3, face=(FACES_R3B, (143, 9448, 3220, 13672)), dos=(DOS_C, (53, 9612, 3141, 13861)), dos2=(DOS2_C, (421, 10219, 4693, 13283))),
    'GCG02B-C023#3': dict(r=3, face=(FACES_R3B, (6447, 4983, 9554, 9245)), dos2=(DOS2_D, (4729, 3827, 9055, 7025))),
    'GCG02B-C024': dict(r=3, face=(FACES_R3B, (3357, 686, 6407, 4891)), dos2=(DOS2_D, (4747, 10566, 9011, 13628))),
    'GCG02B-C025': dict(r=3, face=(FACES_R3B, (3345, 5006, 6410, 9239)), dos2=(DOS2_D, (326, 711, 4586, 3774))),
    'GCG02B-C031': dict(r=3, face=(FACES_R3B, (106, 4961, 3216, 9269)), dos2=(DOS2_D, (263, 7271, 4619, 10414))),
    'GCG02B-C033': dict(r=3, face=(FACES_R3B, (6605, 9311, 9693, 13548)), dos2=(DOS2_D, (351, 4047, 4656, 7175))),
    # sans scan (demandé le 2026-12-10, Xingqiu R4 : l'utilisateur n'a pas la carte) : les textures de la carte
    # `depuis` (sa R3) : le ciel en rayons, relevé sur sa face, et la période de sa gravure ; le tissu est dessiné
    'GCG02B-C022#4': dict(r=4, depuis='GCG02B-C022'),
    # Chongyun R4 (demandé le 2026-12-11 : « essaye de reproduire les mêmes effets sur la R4 de Chong ») : ni scan ni
    # calques de l'utilisateur ; ses calques sont un premier jet relevé sur l'image (à corriger dans l'outil des
    # masques). `periode` : le pas de la gravure de sa R3, sans relire ses scans (absents de ce PC) ; fond et tissu
    # sont dessinés (maille_flocons, TISSAGE)
    'GCG01B-C002#4': dict(r=4, depuis='GCG01B-C002', periode=5.8),
    # Ganyu R3 et R4 (demandé le 2026-12-11 : « essaye de faire Ganyu aussi dans ce cas, je te laisse gérer des
    # calques selon la logique ») : ni scan ni calques de l'utilisateur, comme Chongyun R4 ; `periode` : le pas de la
    # gravure des R3 du booster 1 (celui de Chongyun) ; fond et tissu dessinés
    'GCG01B-C001': dict(r=3, depuis='GCG01B-C002', periode=5.8),
    'GCG01B-C001#4': dict(r=4, depuis='GCG01B-C002', periode=5.8),
    # Ayaka R3 et R4 (demandé le 2026-12-12 : « tu peux enchainer sur ayaka ») : de même, calques repris par Claude
    'GCG01B-C003': dict(r=3, depuis='GCG01B-C002', periode=5.8),
    'GCG01B-C003#4': dict(r=4, depuis='GCG01B-C002', periode=5.8),
}


# Les cartes relevées d'office (demandé le 2026-12-11 : « passe un peu sur tous les personnages R3 et R4 et essaye de
# faire correctement des layers calques […] et tu peux déjà leur appliquer des textures et effets shiny ») : leurs
# calques sont un premier jet de tools/calques_auto.py, qui écrit aussi leurs réglages dans tools/amazing_auto.json
# (clé « <carte>#<r> » : visage, sourcils, texture du décor et maille du fond d'après l'élément de la carte). Ni scan
# ni relevé : fond et tissu dessinés (`periode`), comme Chongyun R4. Une carte réglée à la main (dans VISAGES) garde
# ses réglages ; une carte faite avant d'après ses scans, sans calques, passe aux calques (ses anciens masques restent
# dans l'historique git).
AUTO = {}


def scans_ici(e):
    """Les scans d'une entrée de CARTES (les siens, ou ceux gardés pour mémoire sous `scans`), s'ils sont tous sur ce
    PC ; sinon {} (2026-12-19, « update les textures que tu peux avec nos scans » : les cartes passées aux calques sur
    l'autre PC, sans leurs scans, relisent la vraie gravure du fond sur ce PC, où les scans sont)."""
    s = {c: e[c] for c in ('face', 'dos', 'dos2') if c in e} or dict(e.get('scans', {}))
    if 'face' not in s or not all((am.SCAN.parent / v[0]).exists() for v in s.values()):
        return {}
    return s


def charge_auto():
    p = Path(__file__).with_name('amazing_auto.json')
    if not p.exists():
        return
    for k, v in json.loads(p.read_text(encoding='utf-8')).items():
        carte, r = k.split('#')[0], int(v['r'])
        deja = [c for c, e in CARTES.items() if c.split('#')[0] == carte and e['r'] == r]
        if any(c in VISAGES for c in deja) or not (am.ROOT / 'tools' / '.cache' / 'masques' / 'dessin' / f'{carte}({r}).json').exists():
            continue
        scans = {}
        for c in deja:
            scans = scans or scans_ici(CARTES[c])
            del CARTES[c]
        # (avec ses scans sur ce PC : la gravure du fond relue sur eux, et plus la copie gardée du premier passage)
        CARTES[k] = dict(r=r, **scans) if scans and v.get('gravure_scan') else dict(r=r, depuis=carte, periode=v.get('periode', 5.8))
        # (2026-12-26 : `dorure_zones` d'office remplissait des boîtes entières de texture, les pâtés rectangulaires du
        # lineart ; et depuis que le bas des personnages et leur peau sont tracés à la main, le contour passe sous le
        # texte comme sur Noëlle et Xingqiu, et la peau n'a plus de traits)
        passe = {'r', 'periode', 'dorure_zones'} | ({'contour_hors_bloc', 'peau_traits'} if re.search(r'-C\d', k) else set())
        VISAGES[k] = {a: (tuple(b) if a in ('visage', 'sourcils', 'cheveux') else b) for a, b in v.items() if a not in passe}
        TISSAGE.add(k)
        AUTO[k] = v


charge_auto()
# de même pour une carte réglée à la main dont les scans étaient gardés pour mémoire (Keqing R4)
for _k, _e in list(CARTES.items()):
    if 'scans' in _e and VISAGES.get(_k, {}).get('gravure_scan') and scans_ici(_e):
        CARTES[_k] = dict(r=_e['r'], **scans_ici(_e))


def SANS_GRAVURE():
    """La carte n'a pas de gravure (`sans_gravure` de VISAGES : les R3 d'action et d'accessoire, relevées par
    tools/calques_actions.py ; demandé le 2026-12-12) : ni gravure du fond, ni tissu sur le sujet ; « n » dans AMAZING."""
    return bool(VISAGES.get(CLE, {}).get('sans_gravure'))


def style_decor():
    """La texture du décor texturé de la carte : glace, foudre, eau (les épées d'eau de Xingqiu, par défaut), ou le
    style de l'élément d'une carte relevée d'office (`texture` de VISAGES : feu, vent, cristal, feuille)."""
    v = VISAGES.get(CLE, {})
    if v.get('glace'):
        return 'glace'
    if v.get('foudre'):
        return 'foudre'
    return (v.get('texture') or {}).get('style', 'eau')


CLE = None


def brillants():
    """La carte porte les effets brillants des éléments (tools/effets_elements.py, 2026-12-22) : toutes, sauf Xingqiu et
    Chongyun, qui ont les leurs, réglés avec l'utilisateur."""
    return CLE is not None and CLE.split('#')[0] not in ('GCG02B-C022', 'GCG01B-C002') and not SANS_GRAVURE()


def cache(nom):
    # les R3 à part (C018 et C023 ont aussi leur R4 dans la table : même numéro, autre image)
    return am.CACHE / (f'{am.CARTE}.{nom}' if am.RARETE == 4 else f'{am.CARTE}({am.RARETE}).{nom}')


def scan_natif(cote):
    """Un scan recalé sur la face : en 1376 × 1920 (BGR) et son passe-bande en pleine résolution (× NATIF)."""
    nom, (x0, y0, x1, y1) = CARTES[CLE][cote]
    # le dos couché : redressé d'un quart de tour (sa tête vers la droite sur le scan) avant d'être recalé
    scan, hf = am.homographie(am.SCAN.parent / nom, (x0 - MARGE, y0 - MARGE, x1 + MARGE, y1 + MARGE), 1 if cote == 'dos2' else 0)
    g = cv2.cvtColor(scan, cv2.COLOR_BGR2GRAY).astype(np.float32)
    bp = cv2.GaussianBlur(g, (0, 0), 1.0) - cv2.GaussianBlur(g, (0, 0), 10)
    bn = cv2.warpPerspective(bp, np.diag([N, N, 1.0]) @ hf, (int(W * N), int(H * N)), flags=cv2.INTER_LINEAR)
    reg = cv2.warpPerspective(cv2.GaussianBlur(scan, (0, 0), 1.0), hf, (W, H), flags=cv2.INTER_LINEAR)
    return reg, bn


def sur_carte(reg, marge):
    """Ce qui est sur la carte dans un scan recalé, comme am.carte, mais le blanc du scanner n'est cherché qu'au bord
    (24 px, relié au bord : les coins arrondis) : ailleurs, un clair peu coloré est l'illustration (2026-12-22 : le ciel
    et les arbres d'Amber R3, les pâles de Diona et de Baizhu R3 y perdaient leur gravure, en trous carrés)."""
    hsv = cv2.cvtColor(reg, cv2.COLOR_BGR2HSV)
    blanc = ((hsv[..., 2] >= 200) & (hsv[..., 1] <= 40)).astype(np.uint8)
    blanc[24:-24, 24:-24] = 0
    _, lbl = cv2.connectedComponents(blanc, connectivity=8)
    bord = np.unique(np.concatenate([lbl[0], lbl[-1], lbl[:, 0], lbl[:, -1]]))
    m = (~np.isin(lbl, bord[bord > 0])).astype(np.uint8)
    m[:2], m[-2:], m[:, :2], m[:, -2:] = 0, 0, 0, 0
    return cv2.erode(m, np.ones((2 * marge + 1, 2 * marge + 1), np.uint8)).astype(np.float32)


def poids_de(f, reg, imprime, marge):
    """Ce qui compte pour la gravure : ni les traits du dessin, ni le bord de la carte, ni ce qui est imprimé dessus."""
    gf = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)
    bords = np.maximum(am.grad(gf, 2.0), am.grad(cv2.cvtColor(reg, cv2.COLOR_BGR2GRAY).astype(np.float32), 2.5))
    p = cv2.erode(np.exp(-(bords / 40.0) ** 2), np.ones((5, 5))).astype(np.float32) * sur_carte(reg, marge)
    return p * (1 - imprime)


def periode_fond(bn, zone):
    """Période (px, repère 1376) de la gravure du fond et netteté de son pic : le maximum du spectre moyen de ses
    fenêtres, rapporté à son fond lissé, entre 4,5 et 12 px (la trame d'impression et la toile de la face, à 3,2 px,
    sont plus fines ; les harmoniques de la toile, sur les axes, sont écartées)."""
    n = 256
    fen = np.outer(np.hanning(n), np.hanning(n))
    P, k = np.zeros((n, n)), 0
    for y in range(0, bn.shape[0] - n, 128):
        for x in range(0, bn.shape[1] - n, 128):
            if zone[y:y + n, x:x + n].mean() > .9:
                t = bn[y:y + n, x:x + n]
                P += np.abs(np.fft.fft2((t - t.mean()) * fen)) ** 2
                k += 1
    if k < 8:
        return am.PERIODE, 0.
    fy, fx = np.fft.fftfreq(n)[:, None], np.fft.fftfreq(n)[None]
    r = np.hypot(fx, fy)
    axes = np.minimum(np.abs(fx), np.abs(fy)) < r * .1 + 1e-9
    lisse = np.fft.ifftshift(cv2.GaussianBlur(np.fft.fftshift(P).astype(np.float32), (0, 0), 20))
    per = np.arange(4.5, 12.01, .25)
    prof = [float((P / (lisse + 1e-6))[(r >= 1 / ((p + .25) * N)) & (r < 1 / ((p - .25) * N)) & ~axes].mean()) for p in per]
    print('  spectre du fond :', ' '.join(f'{p:g}:{v:.2f}' for p, v in zip(per[::2], prof[::2])))
    return float(per[int(np.argmax(prof))]), float(max(prof) / np.median(prof))


def periode_de(tex, zone):
    """Période (px) des traits d'une gravure débruitée (bande serrée) : le maximum de son spectre."""
    F = np.abs(np.fft.fft2(tex * zone)) ** 2
    r = np.hypot(np.fft.fftfreq(H)[:, None], np.fft.fftfreq(W)[None])
    per = np.arange(4.5, 9.01, .1)
    return float(per[int(np.argmax([F[(r >= 1 / (p + .1)) & (r < 1 / (p - .1))].sum() for p in per]))])


def textures(cote, f, imprime, fond, refaire, bande=None):
    """Gravure d'un scan (repère 1376 × 1920) : passe large (personnage), passe serrée (fond : autour de sa période si
    son pic est net, ou de celle du dos, donnée par bande ; sinon de 4,5 à 9 px), poids, scan recalé, bande."""
    fichiers = [cache(f'{cote}2.png'), cache(f'{cote}2.large.npy'), cache(f'{cote}2.fond.npy')]
    if all(p.exists() for p in fichiers) and not refaire:
        reg = cv2.imread(str(fichiers[0]))
        large, serre = (np.load(p).astype(np.float32) for p in fichiers[1:])
        return reg, large, serre, poids_de(f, reg, imprime, 6), tuple(np.load(cache(f'{cote}2.bande.npy')))
    reg, bn = scan_natif(cote)
    poids = poids_de(f, reg, imprime, 6)
    pn = cv2.resize(poids, bn.shape[::-1], interpolation=cv2.INTER_LINEAR)
    lam, net = periode_fond(bn, cv2.resize(fond * (poids > .5), bn.shape[::-1]))
    if net > 2:
        bande = (lam * .8, lam * 1.3)
    bande = bande or (4.5, 9.0)
    print(f'  {cote} : période du fond {lam:g} px (pic × {net:.1f}) ; bande {bande[0]:.1f} à {bande[1]:.1f} px')
    bas = lambda z: cv2.resize(z, (W, H), interpolation=cv2.INTER_AREA)
    large = bas(am.debruite(bn, pn))
    serre = bas(am.debruite(bn, pn, n=192, pas=48, pmin=bande[0], pmax=bande[1], k=2.5))
    am.CACHE.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(fichiers[0]), reg)
    np.save(fichiers[1], large.astype(np.float16))
    np.save(fichiers[2], serre.astype(np.float16))
    np.save(cache(f'{cote}2.bande.npy'), np.float32(bande))
    return reg, large, serre, poids, bande


def deux_dos(f, fond, refaire, bande, larged, serred, pd):
    """Le dos scanné aussi couché (demandé le 2026-12-09, comme pour Noëlle) : la lumière du scanner ne montre bien que
    les traits gravés en travers de sa course (debout : horizontaux et obliques ; couché : verticaux). En chaque endroit,
    la gravure vient de celui des deux qui la montre le plus nettement (choix net : mêlés, deux relevés décalés d'une
    fraction de trait s'annuleraient), à la force de l'autre."""
    _, larg2, serr2, pd2, _ = textures('dos2', f, np.zeros((H, W), np.float32), fond, refaire, bande)
    zone = (pd > .5) & (pd2 > .5)
    force = lambda t: np.sqrt(cv2.GaussianBlur(t * t, (0, 0), 15))
    def choix(a, b):
        fa, fb = force(a), force(b)
        ka, kb = fa / (np.median(fa[zone]) + 1e-6), fb / (np.median(fb[zone]) + 1e-6)
        k = cv2.GaussianBlur(np.clip(.5 + 12 * (kb - ka) / (ka + kb + 1e-6), 0, 1), (0, 0), 1.0) * (pd2 > .5)
        r = np.median(fa[zone]) / (np.median(fb[zone]) + 1e-6)
        return a * (1 - k) + b * r * k, k
    larged, kl = choix(larged, larg2)
    serred, ks = choix(serred, serr2)
    print(f'  dos couché le plus net sur {(ks > .5)[zone].mean():.0%} du fond et {(kl > .5)[zone].mean():.0%} pour le personnage')
    return larged, serred, np.maximum(pd, pd2 * ks)


def recale_dos(tf, td, pf, pd):
    """La gravure du dos recalée sur celle de la face : la même, décalée (mesuré : 77 px sur Keqing). Décalage global par
    corrélation, puis une transformation affine ajustée sur les décalages de blocs. Rend l'affine (dos → face) et la
    corrélation locale (lissée) entre la face et le dos recalé, ou None si aucun pic net."""
    norme = lambda a: a / (a.std() + 1e-6)
    x = np.fft.fftshift(np.real(np.fft.ifft2(np.fft.fft2(norme(tf * pf)) * np.conj(np.fft.fft2(norme(td * pd))))))
    cy, cx = np.unravel_index(np.argmax(x), x.shape)
    dx, dy = int(cx - W // 2), int(cy - H // 2)
    net = float(x.max() / np.sort(x.ravel())[-200])
    print(f'  dos sur face : décalage ({dx}, {dy}) px, pic × {net:.2f}')
    if net < 1.3:
        return None, None
    # par grandes tuiles : le pic de corrélation autour du décalage global (au dixième de px), puis une similitude
    # (la gravure peut être très légèrement tournée : 0,1° font 3 px, une demi-période, d'un bout à l'autre)
    n, r, src, dst = 384, 8, [], []
    fen = np.outer(np.hanning(n), np.hanning(n)).astype(np.float32)
    for y in range(0, H - n + 1, n // 2):
        for x0 in range(0, W - n + 1, n // 2):
            ys, xs = y - dy, x0 - dx  # dans le dos
            if not (0 <= ys <= H - n and 0 <= xs <= W - n) or pf[y:y + n, x0:x0 + n].mean() < .3:
                continue
            a = tf[y:y + n, x0:x0 + n] * pf[y:y + n, x0:x0 + n] * fen
            b = td[ys:ys + n, xs:xs + n] * pd[ys:ys + n, xs:xs + n] * fen
            c = np.fft.fftshift(np.real(np.fft.ifft2(np.fft.fft2(a) * np.conj(np.fft.fft2(b)))))
            v = c[n // 2 - r:n // 2 + r + 1, n // 2 - r:n // 2 + r + 1]
            j, i = np.unravel_index(np.argmax(v), v.shape)
            if v.max() < 5 * c.std() or not (0 < i < 2 * r and 0 < j < 2 * r):
                continue
            sub = lambda m1, m0, p1: .5 * (m1 - p1) / (m1 - 2 * m0 + p1 - 1e-9)
            ex, ey = i - r + sub(v[j, i - 1], v[j, i], v[j, i + 1]), j - r + sub(v[j - 1, i], v[j, i], v[j + 1, i])
            src.append((xs + n / 2, ys + n / 2))
            dst.append((x0 + n / 2 + ex, y + n / 2 + ey))
    m = np.float32([[1, 0, dx], [0, 1, dy]])
    if len(src) >= 6:
        m2, inl = cv2.estimateAffinePartial2D(np.float32(src), np.float32(dst), method=cv2.RANSAC, ransacReprojThreshold=1.2)
        ech = float(np.hypot(m2[0, 0], m2[1, 0])) if m2 is not None else 0
        if m2 is not None and inl.sum() >= max(6, len(src) / 2) and abs(ech - 1) < .004:
            m = m2.astype(np.float32)
            print(f'  similitude sur {int(inl.sum())} tuiles sur {len(src)} : échelle {ech:.4f}, '
                  f'rotation {np.degrees(np.arctan2(m[1, 0], m[0, 0])):.3f}°, décalage ({m[0, 2]:.1f}, {m[1, 2]:.1f})')
        else:
            print(f'  similitude refusée ({len(src)} tuiles) : décalage simple')
    else:
        print(f'  {len(src)} tuiles seulement : décalage simple')
    tda = cv2.warpAffine(td, m, (W, H), flags=cv2.INTER_LINEAR)
    lis = lambda a: cv2.GaussianBlur(a, (0, 0), 30)
    tfp = tf * pf
    corr = lis(tfp * tda) / (np.sqrt(lis(tfp * tfp) * lis(tda * tda * (pf > 0))) + 1e-6)
    return m, corr


def traits_clairs(f, libre):
    """Les traits clairs imprimés (éclairs de Keqing, arêtes des cubes, lames du champignon, méduses et volutes de
    Kokomi ; demandé le 2026-12-08, comme l'arête des cristaux de Noëlle) : le trait lui-même, sur toute son épaisseur,
    pas refait. Une crête claire étroite, nettement plus claire que ses alentours (le bord d'un aplat clair ne compte
    pas : il reste clair une fois flouté), d'au moins 45 px de long ; pas sur la peau (le tour du visage)."""
    lf, teinte, chroma = am.lab(f, .6)
    fin = np.maximum(am.cretes(255 - lf, 1.0), am.cretes(255 - lf, 1.6))
    large = cv2.GaussianBlur(lf, (0, 0), 4)
    peau = ((teinte > 10) & (teinte < 80) & (chroma > 6) & (chroma < 30) & (large > 200)).astype(np.uint8)
    peau = cv2.dilate(am.composantes(cv2.morphologyEx(peau, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8)), lambda st: st[4] > 1500),
                      np.ones((25, 25), np.uint8))
    ar = ((fin > 14) & (lf > 205) & (lf - large > 14) & (libre > .5) & (peau == 0)).astype(np.uint8)
    ar = am.composantes(cv2.morphologyEx(ar, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)), lambda st: max(st[2], st[3]) >= 45)
    m = np.clip((lf - large - 6) / 12, 0, 1) * cv2.dilate(ar, np.ones((5, 5), np.uint8)) * libre * (peau == 0)
    return cv2.GaussianBlur(m.astype(np.float32), (0, 0), .6)


def couleurs(f, libre):
    """Couleur dominante de la carte (la teinte la plus présente parmi ses couleurs vives) et la même, claire."""
    lab = cv2.cvtColor(cv2.GaussianBlur(f, (0, 0), 2), cv2.COLOR_BGR2LAB).astype(np.float32)
    a, b = lab[..., 1] - 128, lab[..., 2] - 128
    chroma, teinte = np.hypot(a, b), np.degrees(np.arctan2(b, a)) % 360
    ok = (chroma > 22) & (lab[..., 0] > 70) & (libre > .5)
    h, _ = np.histogram(teinte[ok], bins=36, range=(0, 360), weights=chroma[ok])
    h = h + np.roll(h, 1) + np.roll(h, -1)
    t0 = (np.argmax(h) + .5) * 10
    sel = ok & (np.abs((teinte - t0 + 180) % 360 - 180) < 20)
    j = np.median(f[sel].reshape(-1, 3), axis=0)[::-1]
    c = np.percentile(f[sel].reshape(-1, 3), 85, axis=0)[::-1]
    hexa = lambda v: '#' + ''.join(f'{int(x):02x}' for x in v)
    return hexa(j), hexa(c)


def peau_dans(f, zone, r):
    """La peau dans un rectangle donné à la main (VISAGES, « peau » : le cou de Xingqiu, demandé le 2026-12-09 : « shine
    à retirer du visage ici »), avec un critère de peau plus large que celui de am.visage (claire ou dans l'ombre, chaude) : pas de texture
    dessus, comme le visage."""
    l = cv2.cvtColor(cv2.GaussianBlur(f, (0, 0), 1.2), cv2.COLOR_BGR2LAB).astype(np.float32)
    x0, y0, x1, y1 = r
    m = np.zeros((H, W), np.uint8)
    # l'ombre de la peau aussi (sous l'oreille) : plus sombre, toujours chaude (ni le bleu des cheveux ni le blanc du col)
    m[y0:y1, x0:x1] = ((l[..., 0] > 150) & (l[..., 2] - 128 > 4) & (l[..., 1] - 128 < 22))[y0:y1, x0:x1]
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    return cv2.GaussianBlur((m & (zone > 0)).astype(np.float32), (0, 0), 2)


def imprime_dessus():
    """Ce qui est imprimé par-dessus l'illustration et la cache (0 à 1) : la goutte des PV, les icônes et le nom. Sur une
    R4, le bandeau du nom est transparent, seuls son cadre et ses lettres sont dorés (demandé le 2026-12-23 : « sous les
    nameplates des r4 on doit voir la texture et les effets de carte, car son fond est transparent il n'y a que le
    contour qui est doré […] comme noelle ») : l'or seul (le masque de tools/dorures.py) cache ce qui passe dessous."""
    nom = am.calque('nom')
    q = am.ROOT / 'img' / am.CARTE[:6] / 'holo' / f'{am.CARTE}({am.RARETE}).dorure.webp'
    if str(am.RARETE) == '4' and q.exists():
        d = cv2.imdecode(np.fromfile(str(q), np.uint8), cv2.IMREAD_UNCHANGED)
        d = d[..., 3] if d.ndim == 3 and d.shape[2] == 4 else d if d.ndim == 2 else d[..., 0]
        nom = np.minimum(cv2.dilate((nom > .02).astype(np.float32), np.ones((25, 25), np.uint8)), cv2.resize(d, (W, H)).astype(np.float32) / 255)
    else:
        # la plaque d'une R3, au ras de son bord (relevé le 2026-12-27 sur Keqing R3 : « il y a une bordure étrange autour
        # de la nameplate » : le bord flou du calque, élargi puis doublé, laissait 5 à 8 px sans gravure tout autour, sur
        # toutes les R3) ; ses deux pointes, que le calque coupe, sont prolongées de 5 px à l'horizontale
        net = np.clip((nom - .4) / .2, 0, 1)
        pointes = cv2.dilate(net, np.ones((1, 11), np.uint8))
        ys = np.flatnonzero(net.max(1) > .5)
        if len(ys):
            m = (ys[0] + ys[-1]) // 2
            pointes[:m - 14] = 0
            pointes[m + 15:] = 0
            net = np.maximum(net, pointes)
        return np.maximum(cv2.dilate(np.maximum(am.calque('pv'), am.calque('icones')), np.ones((5, 5))), net / 2 + (net > .99) / 2)
    return cv2.dilate(np.maximum.reduce([am.calque('pv'), nom, am.calque('icones')]), np.ones((5, 5)))


def sans_texte(f, perso, dessus, dessous):
    """L'illustration sous le texte, reconstituée pour le calcul des effets (jamais publiée ; demandé le 2026-12-27 sur
    Keqing R3 : « tu peux prolonger les effets même derrière le texte comme il repasse devant après ») : sous les lettres
    et leur liseré (`texte.webp` de tools/texte_encre.py), chaque calque dessiné est prolongé par ses propres couleurs,
    prises de plus en plus loin ; rien ne bave d'un calque sur l'autre."""
    q = am.ROOT / 'img' / am.CARTE[:6] / 'holo' / f'{am.CARTE}({am.RARETE}).texte.webp'
    if not q.exists():
        return f
    t = cv2.imdecode(np.fromfile(str(q), np.uint8), cv2.IMREAD_UNCHANGED)[..., 3]
    t = cv2.dilate((cv2.resize(t, (W, H)) > 40).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))  # (le halo blanc des lettres compris)
    effets_elements.SOUS_TEXTE['t'] = t
    y0 = max(int(np.flatnonzero(t.any(1))[0]) - 200, 0)
    ou = np.where(dessus > 0, 3, np.where(perso > 0, 2, np.where(dessous > 0, 1, 0)))[y0:]
    src, tz, out = f[y0:].astype(np.float32), t[y0:], f.copy()
    res = src.copy()
    for i in range(4):
        z = ou == i
        reste = z & (tz > 0)
        ok = (z & (tz == 0)).astype(np.float32)
        for s in (3, 6, 12, 25, 50, 100):
            if not reste.any():
                break
            p = cv2.GaussianBlur(ok, (0, 0), s)
            c = cv2.GaussianBlur(src * ok[..., None], (0, 0), s) / (p[..., None] + 1e-6)
            ici = reste & (p > .12 if s < 100 else p > 1e-4)
            res[ici] = c[ici]
            reste &= ~ici
    doux = cv2.GaussianBlur(res, (0, 0), 2)
    out[y0:] = np.clip(np.where(tz[..., None] > 0, doux, src), 0, 255).astype(np.uint8)
    return out


def calques_dessin():
    """Les calques dessinés à la main dans l'outil des masques (tools/.cache/masques/dessin/<carte>(<r>).json et un
    PNG par calque ; demandé le 2026-12-09 sur Xingqiu R3 : « branche mes calques sur le holo »), comme pour Noëlle :
    (personnage, décor rangé au-dessus de lui, décor rangé au-dessous, brillance) en uint8, ou None s'il n'y a pas de
    calque « Personnage ». L'ordre du fichier va du dessous au dessus. Brillance : les calques dont le nom commence par
    « Brillance » (demandé le 2026-12-09 : le nœud de Xingqiu ; plus rien n'est détecté quand la carte a ses calques,
    ce qui doit briller se dessine) ; sans traits : ceux dont le nom commence par « Sans traits » (pas de traits
    intérieurs dessous : le nuage doré du manteau de Xingqiu) ; sans texture : ceux dont le nom commence par « Sans
    texture » (pas de texture tissu dessous : mains, épée, livre… ; rien n'est détecté, demandé le 2026-12-09) ;
    scintille : « Scintille… » (une texture de lignes brillantes dedans : l'épée de Xingqiu) ; tous hors des décors."""
    d = am.ROOT / 'tools' / '.cache' / 'masques' / 'dessin'
    j = d / f'{am.CARTE}({am.RARETE}).json'
    if not j.exists():
        return None
    calques = json.loads(j.read_text(encoding='utf-8'))['calques']
    nom = lambda c: c.get('nom', '').strip().lower()
    brille = {c['id'] for c in calques if nom(c).startswith('brillance')}
    sans = {c['id'] for c in calques if nom(c).startswith('sans trait')}
    sans_tex = {c['id'] for c in calques if nom(c).startswith('sans texture')}
    scint = {c['id'] for c in calques if nom(c).startswith('scintill')}
    # un décor nommé « Décor texturé… » (demandé le 2026-12-10 sur Xingqiu R4 : ses épées d'eau, du décor qui prend
    # une texture bleue) : un décor comme les autres, mais texturé dans sa couleur (decor-texture) plutôt que brillant
    # comme les cristaux
    # (ou un calque d'épées d'eau, nommé ainsi par l'utilisateur : « Epee eau front », « Epees eau fond »)
    import unicodedata
    plat = lambda c: ''.join(ch for ch in unicodedata.normalize('NFD', nom(c)) if not unicodedata.combining(ch)).replace("d'", '')
    textur = {c['id'] for c in calques if plat(c).startswith('decor textur') or re.match(r'epees? +eau', plat(c))}
    # (et les calques de décor en glace de VISAGES : texturés comme l'eau, mais en glace, demandé le 2026-12-11)
    textur |= set(VISAGES.get(CLE, {}).get('glace', ())) & {c['id'] for c in calques}
    # (et ceux en foudre : Keqing, 2026-12-11)
    textur |= set(VISAGES.get(CLE, {}).get('foudre', ())) & {c['id'] for c in calques}
    # (et ceux d'une carte relevée d'office, dans le style de son élément : `texture` de VISAGES)
    textur |= set((VISAGES.get(CLE, {}).get('texture') or {}).get('calques', ())) & {c['id'] for c in calques}
    # (les calques de traits « Contour… » et « Gravure… » ne sont pas du décor : lus à part, par traces_dessines)
    traits_d = {c['id'] for c in calques if plat(c).startswith(('contour', 'gravure'))}
    ids = [c['id'] for c in calques if c['id'] not in brille | sans | sans_tex | scint | traits_d]

    def lit(i):
        q = d / f'{am.CARTE}({am.RARETE}).{i}.png'
        if not q.exists():
            return np.zeros((H, W), np.uint8)
        m = cv2.imdecode(np.fromfile(str(q), np.uint8), cv2.IMREAD_GRAYSCALE)
        return (cv2.resize(m, (W, H), interpolation=cv2.INTER_LINEAR) > 127).astype(np.uint8)
    if 'perso' not in ids or not lit('perso').any():
        return None
    k = ids.index('perso')
    perso = lit('perso')
    # un décor évidé (demandé le 2026-12-10 sur Xingqiu R4 : les bulles en anneaux, le bord seul brille) : il brille
    # comme tracé (DECOR_TRACE), mais il cache ce qu'il couvre comme s'il était plein (sur la carte, la bulle est
    # opaque : ni contour ni texture du personnage ou du fond dans son trou)
    def plein(m):
        z = np.pad(m, 1)
        cv2.floodFill(z, None, (0, 0), 2)
        return (z[1:-1, 1:-1] != 2).astype(np.uint8)
    dessus, dessous = np.zeros_like(perso), np.zeros_like(perso)
    trace_dessus, trace_dessous = np.zeros_like(perso), np.zeros_like(perso)
    for i in ids[k + 1:]:
        m = lit(i)
        trace_dessus |= m
        dessus |= plein(m)
    for i in ids[:k]:
        m = lit(i)
        trace_dessous |= m
        dessous |= plein(m)
    # (dans le trou d'un décor de devant, rien ne brille, pas même le décor de derrière : la bulle le cache)
    DECOR_TRACE[(am.CARTE, am.RARETE)] = trace_dessus | (trace_dessous & (1 - dessus))
    brillance, sans_traits = np.zeros_like(perso), np.zeros_like(perso)
    for i in brille:
        brillance |= lit(i)
    for i in sans:
        sans_traits |= lit(i)
    sans_texture = np.zeros_like(perso)
    for i in sans_tex:
        sans_texture |= lit(i)
    scintille = np.zeros_like(perso)
    for i in scint:
        scintille |= lit(i)
    texture_decor = np.zeros_like(perso)
    for i in textur:
        texture_decor |= lit(i)
    if VISAGES.get(CLE, {}).get('scintille_devant') and scintille.any():
        # l'épée passe au-dessus du décor de devant (Keqing R4, 2026-12-27 : « l'épée de Keqing doit passer au-dessus
        # de la foudre ») : le calque de foudre, tracé de part et d'autre de la lame, mordait de 2 ou 3 px sur son
        # bord ; rangé au-dessus du personnage, il effaçait là le contour de l'épée, qui semblait passer dessous. Le
        # décor s'arrête à 4 px de la lame : ni texture, ni lueur, ni bord de foudre sur elle, et son contour est entier
        lame = cv2.dilate(scintille, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        dessus, trace_dessus, texture_decor = dessus & (1 - lame), trace_dessus & (1 - lame), texture_decor & (1 - lame)
        DECOR_TRACE[(am.CARTE, am.RARETE)] = DECOR_TRACE[(am.CARTE, am.RARETE)] & (1 - lame)
    # pièce par pièce (Chongyun R3, demandé le 2026-12-11) : les talismans (`fantome` de VISAGES : par calque de
    # décor, un point dans chacun) sont du décor texturé, sans glace (la lueur de leur bord, fantome) ; dans un calque en
    # glace, les petites pièces rondes (`petits` : flocons, boules de neige) ne sont pas texturées : elles brillent
    # seulement, comme le décor
    v = VISAGES.get(CLE, {})
    fant, petit, boules = np.zeros_like(perso), np.zeros_like(perso), np.zeros_like(perso)
    if v.get('fantome') or v.get('petits'):
        regle = v.get('petits')
        for i in ids:
            if i == 'perso':
                continue
            pts = np.zeros_like(perso)
            for x, y in v.get('fantome', {}).get(i, ()):
                cv2.circle(pts, (int(x), int(y)), 8, 1, -1)
            n, lbl, st, _ = cv2.connectedComponentsWithStats(lit(i), 8)
            for k in range(1, n):
                m = lbl == k
                if pts[m].any():
                    fant[m] = 1
                elif regle and i in textur and st[k][4] < regle['aire']:
                    c = max(cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)
                    if st[k][4] / (np.pi * cv2.minEnclosingCircle(c)[1] ** 2 + 1e-6) > regle['rond']:
                        petit[m] = 1
                        if st[k][4] < regle['boules']:
                            boules[m] = 1
        texture_decor = (texture_decor & (1 - petit)) | fant
        print(f"  décor : {cv2.connectedComponents(fant, connectivity=8)[0] - 1} talisman(s), {cv2.connectedComponents(petit & (1 - boules), connectivity=8)[0] - 1} flocon(s), {cv2.connectedComponents(boules, connectivity=8)[0] - 1} boule(s) de neige")
    # (les cheveux, « Sans texture (cheveux…) » : sans tissu comme la peau, mais ils gardent leurs traits)
    cheveux_st = np.zeros_like(perso)
    for c in calques:
        if c['id'] in sans_tex and 'cheveux' in nom(c):
            cheveux_st |= lit(c['id'])
    DECOR_PLUS[(am.CARTE, am.RARETE)] = dict(fantome=fant, petits=petit, boules=boules, cheveux=cheveux_st)
    return perso, dessus, dessous & (perso == 0), brillance, sans_traits, sans_texture, scintille, texture_decor


def trace_objet(o, img, epaisseur):
    """Un tracé de plume de l'outil des masques (points [x, y, poignée d'entrée dx dy, poignée de sortie dx dy],
    segments droits ou courbes de Bézier) dessiné en trait d'`epaisseur` px, lissé, dans img (W × H, float)."""
    pts = o.get('pts') or []
    if len(pts) < 2:
        return
    seq = list(zip(pts, pts[1:])) + ([(pts[-1], pts[0])] if o.get('closed') else [])
    ligne = []
    for a, b in seq:
        a = list(a) + [0] * (6 - len(a))
        b = list(b) + [0] * (6 - len(b))
        p0, p3 = np.array(a[:2], float), np.array(b[:2], float)
        if a[4] or a[5] or b[2] or b[3]:
            p1, p2 = p0 + np.array(a[4:6], float), p3 + np.array(b[2:4], float)
            t = np.linspace(0, 1, max(8, int(np.hypot(*(p3 - p0)) / 2)))[:, None]
            q = (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t ** 2 * p2 + t ** 3 * p3
        else:
            q = np.stack([p0, p3])
        ligne.extend(q if not ligne else q[1:])
    sx, sy = W / 1376, H / 1920
    q = np.round(np.array(ligne) * [sx * 4, sy * 4]).astype(np.int32)
    m = np.zeros((H, W), np.uint8)
    cv2.polylines(m, [q], False, 255, max(1, int(round(epaisseur))), lineType=cv2.LINE_AA, shift=2)
    np.maximum(img, m.astype(np.float32) / 255, out=img)


def traces_dessines():
    """Les traits tracés à la main (demandé le 2026-12-10 sur Xingqiu R4 : « est-ce que tu veux que je trace les traits
    de contour, puis de gravure pour l'épée, dans l'éditeur ? ») : les calques nommés « Contour… » et « Gravure… », lus
    dans le JSON de l'outil (un tracé ouvert n'est pas dans le PNG du calque, qui ne garde que les formes fermées).
    Rend (contour, gravure, zones de gravure) : les tracés de « Contour » en traits de 3 px (le contour lumineux, à la
    place du contour trouvé tout près) ; ceux de « Gravure » en traits de 1,6 px (des lignes de gravure brillantes, à
    la place des rayures automatiques de la lame), et ses formes fermées assez larges en zones à rayer comme
    « Scintille »."""
    d = am.ROOT / 'tools' / '.cache' / 'masques' / 'dessin'
    j = d / f'{am.CARTE}({am.RARETE}).json'
    cont, grav, zones = (np.zeros((H, W), np.float32) for _ in range(3))
    if not j.exists():
        return cont, grav, zones
    import unicodedata
    for c in json.loads(j.read_text(encoding='utf-8'))['calques']:
        n = ''.join(ch for ch in unicodedata.normalize('NFD', c.get('nom', '').strip().lower()) if not unicodedata.combining(ch))
        if not n.startswith(('contour', 'gravure')):
            continue
        for o in c.get('objs', []):
            if o.get('t') != 'path' or o.get('add') is False:
                continue
            if n.startswith('contour'):
                trace_objet(o, cont, 3)
                continue
            if o.get('closed') and len(o.get('pts', [])) >= 3:
                continue  # une forme fermée : une zone à rayer, lue dans le PNG du calque (l'outil la remplit)
            trace_objet(o, grav, 1.6)
        if n.startswith('gravure'):
            q = d / f'{am.CARTE}({am.RARETE}).{c["id"]}.png'
            if q.exists():
                m = cv2.imdecode(np.fromfile(str(q), np.uint8), cv2.IMREAD_GRAYSCALE)
                np.maximum(zones, (cv2.resize(m, (W, H), interpolation=cv2.INTER_LINEAR) > 127).astype(np.float32), out=zones)
    return cont, grav, zones


def couleur_contour(f, ct, tr, perso, libre):
    """La couleur du lineart (contour-couleur) quand le personnage est dessiné : celle du trait imprimé, comme Noëlle ;
    mais là où le tracé suit un bord sans trait d'encre (relevé le 2026-12-09 : l'épée et le livre de Xingqiu « pas
    contourés de partout » : le contour y prenait la couleur de l'objet lui-même et s'y fondait), la même teinte
    assombrie, au plus 62 % de la clarté de ce qu'il borde (5 à 10 px dedans)."""
    c_ct = am.couleur_trait(f, ct * libre).astype(np.float32)
    c_tr = am.couleur_trait(f, tr * libre).astype(np.float32)
    g = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)[..., 2].astype(np.float32)
    d = cv2.distanceTransform(perso.astype(np.uint8), cv2.DIST_L2, 5)
    anneau = ((d >= 5) & (d < 10)).astype(np.float32)
    v_in = cv2.GaussianBlur(g * anneau, (0, 0), 8) / (cv2.GaussianBlur(anneau, (0, 0), 8) + 1e-4)
    v_col = cv2.cvtColor(np.clip(c_ct, 0, 255).astype(np.uint8), cv2.COLOR_BGR2HSV)[..., 2].astype(np.float32)
    k = np.clip(.62 * (64 + .6 * v_in) / (v_col + 1e-3), .45, 1)[..., None]
    c_ct = c_ct * k
    wc, wt = cv2.GaussianBlur(ct, (0, 0), 3), cv2.GaussianBlur(tr, (0, 0), 3)
    a = (wc / (wc + wt + 1e-4))[..., None]
    print(f'  contour assombri (sans trait d’encre) sur {(k[..., 0][ct > .5] < .9).mean():.0%} de sa longueur')
    return np.clip(c_ct * a + c_tr * (1 - a), 0, 255).astype(np.uint8)


def ciel_de(f, dans_perso, sans_decor, bas=1420):
    """Le ciel d'une carte au fond en rayons (Xingqiu R3) : le fond vert pâle (b* > −6 ; la mer, la brume et les
    poissons du bas sont bleus), d'un seul tenant avec le haut de la carte (ou très grand), trous refermés, pas sous la
    base des montagnes (`bas`, adouci)."""
    lab = cv2.cvtColor(cv2.GaussianBlur(f, (0, 0), 3), cv2.COLOR_BGR2LAB).astype(np.float32)
    cand = ((lab[..., 2] - 128 > -6) & (dans_perso < .5) & (sans_decor > .5)).astype(np.uint8)
    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    n, lbl, st, _ = cv2.connectedComponentsWithStats(cand, 8)
    garde = np.array([i > 0 and (st[i, 1] < 5 or st[i, 4] > 200000) for i in range(n)])
    ciel = cv2.morphologyEx(garde[lbl].astype(np.uint8), cv2.MORPH_CLOSE, np.ones((41, 41), np.uint8)).astype(np.float32)
    yy = np.arange(H, dtype=np.float32)[:, None]
    return cv2.GaussianBlur(ciel, (0, 0), 3) * np.clip((bas - yy) / 60, 0, 1)


RAYONS_DROITS = 150.0


def phase_des_rayons(lab, vp, periode=700.0, graine=3):
    """Où en est la lumière dans chaque rayon (demandé le 2026-12-09 : « l'effet de lumière descendant juste sur les
    rayons de la texture, comme si la lumière descendait de ces rayons ») : la distance au point de fuite, rapportée à
    `periode` (px, repère 1376 × 1920), plus un décalage tiré au hasard pour chaque colonne de chevrons (morceau d'un
    seul sens) ; modulo 1. Dans l'appli, la lumière est là où cette phase vaut le niveau mené par le mouvement : elle
    descend chaque rayon, pas au même endroit d'une colonne à l'autre."""
    rng = np.random.default_rng(graine)
    dec = np.zeros(lab.shape, np.float32)
    for k in np.unique(lab):
        if k < 0:
            continue
        n, cc = cv2.connectedComponents((lab == k).astype(np.uint8), connectivity=4)
        off = rng.random(n).astype(np.float32)
        m = cc > 0
        dec[m] = off[cc[m]]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    return np.mod(np.hypot(xx - vp[0], yy - vp[1]) / periode + dec, 1)


def sauve_rayons(ph):
    """La phase des rayons en gris opaque, sans perte et sans lissage (au plus proche : un lissage mêlerait 0,99 et
    0,01 en un faux 0,5 aux recommencements) : img/<série>/holo/<carte>(<rareté>).rayons.webp."""
    d = am.ROOT / 'img' / am.CARTE.split('-')[0] / 'holo'
    from PIL import Image
    p = d / f'{am.CARTE}({am.RARETE}).rayons.webp'
    a = cv2.resize((ph * 255 + .5).clip(0, 255).astype(np.uint8), (W // 2, H // 2), interpolation=cv2.INTER_NEAREST)
    Image.fromarray(a).convert('RGB').save(p, lossless=True, quality=100, method=5)
    am.petit(p)
    print(p.relative_to(am.ROOT), f'{p.stat().st_size // 1024} Ko')


def point_de_fuite(tex, poids):
    """Le point d'où partent les colonnes du ciel (relevé le 2026-12-09 sur Xingqiu R3 : « ils doivent pas tomber
    droit, la ligne de fuite est probablement quelque part en haut à droite ») : le sens des rayures (tenseur), l'axe
    local des colonnes (moyenne des deux côtés du chevron), le côté de chaque pixel ; les bords des colonnes, là où le
    côté change, ont chacun leur direction : le point qui s'accorde le mieux avec elles (recherche sur une grille, puis
    plus fine ; écart plafonné à 25° : les bords mal relevés ne l'emportent pas). Xingqiu : ~(1400, −1100), en haut à
    droite hors de la carte, 14° d'écart moyen contre 29° pour des colonnes verticales."""
    gx, gy = cv2.Sobel(tex, cv2.CV_32F, 1, 0), cv2.Sobel(tex, cv2.CV_32F, 0, 1)
    J = [cv2.GaussianBlur(a * poids, (0, 0), 4) for a in (gx * gx, gy * gy, gx * gy)]
    th = .5 * np.arctan2(2 * J[2], J[0] - J[1])
    coh = np.sqrt((J[0] - J[1]) ** 2 + 4 * J[2] ** 2) / (J[0] + J[1] + 1e-9)
    w = ((coh > .5) & (poids > .5)).astype(np.float32)
    c2, s2 = cv2.GaussianBlur(np.cos(2 * th) * w, (0, 0), 30), cv2.GaussianBlur(np.sin(2 * th) * w, (0, 0), 30)
    axe = .5 * np.arctan2(s2, c2)
    sd = cv2.GaussianBlur(np.sign(np.angle(np.exp(2j * (th - axe)))) * w, (0, 0), 3)
    bx, by = cv2.Sobel(sd, cv2.CV_32F, 1, 0), cv2.Sobel(sd, cv2.CV_32F, 0, 1)
    Jb = [cv2.GaussianBlur(a, (0, 0), 12) for a in (bx * bx, by * by, bx * by)]
    T = (.5 * np.arctan2(2 * Jb[2], Jb[0] - Jb[1]) + np.pi / 2)[::10, ::10]
    cb = np.sqrt((Jb[0] - Jb[1]) ** 2 + 4 * Jb[2] ** 2) / (Jb[0] + Jb[1] + 1e-9)
    Wt = (cb * (cb > .5) * np.sqrt(Jb[0] + Jb[1]) * (poids > .5))[::10, ::10]
    ys, xs = np.mgrid[0:H:10, 0:W:10]
    def ecart(vx, vy):
        d = np.angle(np.exp(2j * (np.arctan2(ys - vy, xs - vx) - T))) / 2
        return float((Wt * np.minimum(d * d, np.radians(25) ** 2)).sum() / Wt.sum())
    _, vx, vy = min((ecart(x, y), x, y) for y in range(-6000, 201, 100) for x in range(-3000, 4401, 100))
    _, vx, vy = min((ecart(x, y), x, y) for y in range(vy - 100, vy + 101, 10) for x in range(vx - 100, vx + 101, 10))
    d = np.angle(np.exp(2j * (np.arctan2(ys - vy, xs - vx) - T))) / 2
    print(f'  ciel : point de fuite des colonnes ({vx}, {vy}), écart moyen {np.degrees(np.sqrt((Wt * d * d).sum() / Wt.sum())):.0f}°')
    return float(vx), float(vy)


def le_long_des_rayons(im, vp, sig_r=40.0, sig_a=2.5):
    """Lisse une image le long des rayons partis de vp (en coordonnées polaires autour de lui : les rayons y sont
    verticaux), un peu en travers."""
    vx, vy = vp
    coins = np.array([[0, 0], [W, 0], [0, H], [W, H]], np.float32)
    r = np.hypot(coins[:, 0] - vx, coins[:, 1] - vy)
    a = np.arctan2(coins[:, 1] - vy, coins[:, 0] - vx)
    r0, r1 = max(r.min() - 50, 1), r.max() + 50
    a0, a1 = a.min() - .02, a.max() + .02
    R = (r0 + r1) / 2
    na, nr = int((a1 - a0) * R) + 1, int(r1 - r0) + 1
    aa, rr = np.meshgrid(np.linspace(a0, a1, na, dtype=np.float32), np.linspace(r0, r1, nr, dtype=np.float32))
    pol = cv2.remap(im, (vx + rr * np.cos(aa)).astype(np.float32), (vy + rr * np.sin(aa)).astype(np.float32), cv2.INTER_LINEAR)
    pol = cv2.GaussianBlur(pol, (0, 0), sigmaX=sig_a, sigmaY=sig_r)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ra = np.arctan2(yy - vy, xx - vx)
    rd = np.hypot(xx - vx, yy - vy)
    return cv2.remap(pol, ((ra - a0) / (a1 - a0) * (na - 1)).astype(np.float32), (rd - r0).astype(np.float32), cv2.INTER_LINEAR)


def comble_rayons(lab, vp):
    """Les trous d'une carte d'étiquettes (−1) comblés le long des rayons partis de vp (Xingqiu R4, 2026-12-10 : son ciel
    vient de la R3, où le personnage, ailleurs, laissait des trous ; comblés par la plus proche, ils faisaient des
    plaques au lieu de colonnes droites) : en coordonnées polaires autour de vp, chaque trou prend l'étiquette la plus
    proche sur son rayon ; ce qui reste (un rayon sans rien) garde −1."""
    vx, vy = vp
    coins = np.array([[0, 0], [W, 0], [0, H], [W, H]], np.float32)
    r = np.hypot(coins[:, 0] - vx, coins[:, 1] - vy)
    a = np.arctan2(coins[:, 1] - vy, coins[:, 0] - vx)
    r0, r1 = max(r.min() - 50, 1), r.max() + 50
    a0, a1 = a.min() - .02, a.max() + .02
    na, nr = int((a1 - a0) * (r0 + r1) / 2) + 1, int(r1 - r0) + 1
    aa, rr = np.meshgrid(np.linspace(a0, a1, na, dtype=np.float32), np.linspace(r0, r1, nr, dtype=np.float32))
    pol = cv2.remap((lab + 1).astype(np.float32), (vx + rr * np.cos(aa)).astype(np.float32), (vy + rr * np.sin(aa)).astype(np.float32),
                    cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    ok = pol > 0
    i = np.arange(nr)[:, None]
    av = np.maximum.accumulate(np.where(ok, i, -10 ** 6), 0)
    ap = np.minimum.accumulate(np.where(ok, i, 10 ** 6)[::-1], 0)[::-1]
    src = np.where(i - av <= ap - i, av, ap)
    tient = (src >= 0) & (src < nr)
    plein = np.where(tient, np.take_along_axis(pol, np.clip(src, 0, nr - 1), 0), 0)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ra = np.arctan2(yy - vy, xx - vx)
    rd = np.hypot(xx - vx, yy - vy)
    dos = cv2.remap(plein.astype(np.float32), ((ra - a0) / (a1 - a0) * (na - 1)).astype(np.float32), (rd - r0).astype(np.float32), cv2.INTER_NEAREST)
    return np.where(lab < 0, np.rint(dos).astype(np.int32) - 1, lab)


def chevrons(tex, poids, lam, rayons=False):
    """Le fond gravé en chevrons du ciel de Xingqiu R3, relevé sur la face et redessiné au propre (comme la maille de
    Noëlle R3, `maille_nette` : des lignes droites, nettes, plutôt que la phase du scan, ondulée et cassée aux joints).
    Mesuré le 2026-12-09 (tenseur de structure, σ 4 px, sur le ciel) : des colonnes de 30 à 40 px, le long de rayons partis
    d'un point de fuite en haut à droite (`point_de_fuite`),
    rayées chacune dans un sens ; les sens sont pris dans quelques familles (les pics de leur histogramme : surtout
    ±15° autour de l'horizontale, 72° et 102° pour la normale, et des morceaux plus raides, 43°, 132°, 162°). Chaque
    pixel à la famille la plus proche de son sens (là où les rayures sont nettes), lissé le long des rayons, les miettes de moins de 800 px
    rendues à leurs voisines, les trous (sous le personnage, le texte) comblés par la plus proche ; dans chaque morceau,
    des rayures droites au sens moyen et à la phase relevés sur la face (projection), d'un tiers de pas. (Gabor à cette
    période se trompait de sens : la normalisation par sens faisait gagner un sens rare, à ~90° du vrai.) Rend l'image
    des lignes (0 à 1), le sens (rad, normale des rayures) de chaque pixel et l'étiquette de famille."""
    gx = cv2.Sobel(tex, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(tex, cv2.CV_32F, 0, 1)
    jxx = cv2.GaussianBlur(gx * gx * poids, (0, 0), 4)
    jyy = cv2.GaussianBlur(gy * gy * poids, (0, 0), 4)
    jxy = cv2.GaussianBlur(gx * gy * poids, (0, 0), 4)
    th = .5 * np.arctan2(2 * jxy, jxx - jyy)  # la normale des rayures
    coh = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / (jxx + jyy + 1e-9)
    net = (poids > .5) & (coh > .5)
    a = np.degrees(th) % 180
    h, _ = np.histogram(a[net], bins=36, range=(0, 180))
    hs = np.convolve(np.r_[h[-1], h, h[0]], [1, 2, 1], 'valid').astype(np.float32)
    pics = [i for i in range(36) if hs[i] >= hs[i - 1] and hs[i] >= hs[(i + 1) % 36] and hs[i] > .02 * hs.sum()]
    centres = np.radians(np.array([5 * i + 2.5 for i in pics]))
    # chaque pixel net à la famille la plus proche (en double angle), puis lissé : la famille majoritaire alentour
    dist = np.abs(np.angle(np.exp(2j * (th[None] - centres[:, None, None])))) / 2
    lab = np.argmin(dist, 0)
    # lissé le long des colonnes, qui suivent les rayons partis du point de fuite, sur RAYONS_DROITS px : leurs bords
    # restent droits (à 22 px ils ondulaient : « les rays font des vagues bizarres », relevé le 2026-12-09)
    vp = point_de_fuite(tex, poids)
    vote = np.stack([le_long_des_rayons(((lab == k) & net).astype(np.float32), vp, RAYONS_DROITS) for k in range(len(centres))])
    tot = vote.sum(0)
    lab = np.argmax(vote, 0).astype(np.int32)
    lab[tot < .08] = -1
    # miettes : rendues ; trous : comblés par la plus proche
    for k in range(len(centres)):
        nb, lbl, st, _ = cv2.connectedComponentsWithStats((lab == k).astype(np.uint8), 4)
        for q in range(1, nb):
            if st[q, 4] < 800:
                lab[lbl == q] = -1
    if rayons:  # (une autre carte reprend ce ciel : ses trous le long des rayons)
        lab = comble_rayons(lab, vp)
    vide = (lab < 0).astype(np.uint8)
    if vide.any():
        _, idx = cv2.distanceTransformWithLabels(vide, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        plein = vide == 0
        ys, xs = np.nonzero(plein)
        table = np.zeros(idx.max() + 1, np.int32)
        table[idx[plein]] = lab[plein]
        lab = table[idx]
    out = np.zeros((H, W), np.float32)
    ang = np.zeros((H, W), np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    lam_k = lam
    n_m = 0
    for k in range(len(centres)):
        nb, lbl = cv2.connectedComponents((lab == k).astype(np.uint8), 4)
        for q in range(1, nb):
            m = lbl == q
            mn = m & net
            if mn.sum() > 100:
                t = float(np.angle(np.sum(coh[mn] * np.exp(2j * th[mn]))) / 2)
            else:
                t = float(centres[k])
            kx, ky = np.cos(t) / lam_k, np.sin(t) / lam_k
            pm = m & (poids > .5)
            ph = float(np.angle(np.sum(tex[pm] * np.exp(-2j * np.pi * (kx * xx[pm] + ky * yy[pm]))))) if pm.sum() > 200 else 0.0
            u = np.cos(2 * np.pi * (kx * xx[m] + ky * yy[m]) - ph)
            out[m] = np.clip((u - .5) / .5 * 1.6, 0, 1)  # un tiers de pas, bord adouci
            ang[m] = t
            n_m += 1
    print(f'  chevrons : familles {np.round(np.degrees(centres)).astype(int).tolist()}°, {n_m} morceaux redessinés en rayures droites de {lam:.1f} px')
    return out, ang, lab, vp


def ondes(o, lam, largeur=34.0, morceau=70.0, alpha=60.0, graine=7):
    """Des ondes qui se propagent dans l'eau (Xingqiu R4, demandé le 2026-12-10), gravées comme le ciel en chevrons :
    des anneaux elliptiques autour du centre de l'ovale dessiné dans l'eau (`o` : centre, demi-axes, angle en degrés),
    de `largeur` px sur le petit axe (la perspective de l'eau les étire sur le grand), coupés en morceaux d'environ
    `morceau` px ; dans chacun, des rayures droites au pas de la gravure, à ±`alpha`° de la tangente de l'anneau, le
    sens alterné d'un morceau à l'autre et d'un anneau à l'autre (des chevrons qui tournent avec l'onde). Rend les
    lignes (0 à 1) et le rayon de chaque pixel (px sur le petit axe), pour la lumière qui part du centre."""
    cx, cy = o['centre']
    a, b = o['axes']
    t = np.radians(o.get('angle', 0.0))
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    dx, dy = xx - cx, yy - cy
    u = dx * np.cos(t) + dy * np.sin(t)
    v = -dx * np.sin(t) + dy * np.cos(t)
    rho = np.sqrt((u / a) ** 2 + (v / b) ** 2)
    th = np.arctan2(v / b, u / a)
    r_px = rho * b
    k = np.floor(r_px / largeur).astype(np.int32)
    rng = np.random.default_rng(graine)
    nk = int(k.max()) + 1
    # morceaux : le tour de l'anneau (ellipse de demi-axes rho a, rho b) en morceaux de ~`morceau` px
    rm = (np.arange(nk) + .5) * largeur / b
    tour = np.pi * (3 * (a + b) - np.sqrt((3 * a + b) * (a + 3 * b))) * rm
    n_m = np.maximum(3, np.round(tour / morceau)).astype(np.int32)
    dec = rng.random(nk).astype(np.float32)
    j = np.floor(((th + np.pi) / (2 * np.pi) * n_m[k] + dec[k])).astype(np.int32) % n_m[k]
    lbl = k * 10000 + j
    uniq, inv = np.unique(lbl.ravel(), return_inverse=True)
    inv = inv.reshape(H, W)
    cnt = np.bincount(inv.ravel())
    mx_ = np.bincount(inv.ravel(), xx.ravel()) / cnt
    my_ = np.bincount(inv.ravel(), yy.ravel()) / cnt
    # au centre du morceau : la normale de l'anneau (gradient de rho), tournée de ±(90 − alpha)° : les rayures font
    # alpha° avec la tangente
    du, dv = (mx_ - cx) * np.cos(t) + (my_ - cy) * np.sin(t), -(mx_ - cx) * np.sin(t) + (my_ - cy) * np.cos(t)
    gu, gv = du / a ** 2, dv / b ** 2
    gx_, gy_ = gu * np.cos(t) - gv * np.sin(t), gu * np.sin(t) + gv * np.cos(t)
    nrm = np.arctan2(gy_, gx_)
    kk, jj = uniq // 10000, uniq % 10000
    signe = np.where((kk + jj) % 2 == 0, 1.0, -1.0)
    ang = nrm + signe * np.radians(90.0 - alpha)
    ph0 = rng.random(len(uniq))
    nx_, ny_ = np.cos(ang)[inv], np.sin(ang)[inv]
    c = np.cos(2 * np.pi * ((xx * nx_ + yy * ny_) / lam + ph0[inv]))
    return np.clip((c - .5) / .5 * 1.6, 0, 1).astype(np.float32), r_px.astype(np.float32)


def eau(zone, lam, graine=11):
    """La texture aquatique d'un décor d'eau (les épées d'eau de Xingqiu R4, demandé le 2026-12-10 : « essayer de faire
    un effet aquatique sur les épées d'eau ») : des lignes fines le long de chaque forme (son grand axe), au pas de la
    gravure, ondulées comme un reflet dans l'eau (deux houles le long de la forme), et par-dessus le réseau des
    caustiques (les bords de cellules d'environ 26 px, déformés) ; rend 0 à 1."""
    out = np.zeros((H, W), np.float32)
    rng = np.random.default_rng(graine)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    n, lbl = cv2.connectedComponents(zone.astype(np.uint8), 8)
    for i in range(1, n):
        ys, xs = np.nonzero(lbl == i)
        if len(xs) < 50:
            continue
        _, vecs = cv2.PCACompute(np.stack([xs, ys], 1).astype(np.float32), mean=None)
        ax = vecs[0]
        le_long = xx * ax[0] + yy * ax[1]
        p1, p2 = rng.random(2) * 2 * np.pi
        d = (xx * -ax[1] + yy * ax[0] + 3.0 * np.sin(2 * np.pi * le_long / 55 + p1) + 1.5 * np.sin(2 * np.pi * le_long / 23 + p2)) / lam
        out = np.where(lbl == i, np.clip((np.cos(2 * np.pi * d) - .5) / .5, 0, 1), out)
    # caustiques : les bords des cellules de Voronoï de graines posées en grille déformée, dans des coordonnées ondulées
    ys, xs = np.nonzero(zone)
    if len(xs):
        pas = 26
        gx, gy = np.meshgrid(np.arange(xs.min() - pas, xs.max() + pas, pas), np.arange(ys.min() - pas, ys.max() + pas, pas))
        gx = (gx + rng.uniform(-.4, .4, gx.shape) * pas).astype(np.int32)
        gy = (gy + rng.uniform(-.4, .4, gy.shape) * pas).astype(np.int32)
        ok = (gx >= 0) & (gx < W) & (gy >= 0) & (gy < H)
        graines = np.ones((H, W), np.uint8)
        graines[gy[ok], gx[ok]] = 0
        _, lab_v = cv2.distanceTransformWithLabels(graines, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_CCOMP)
        mx = (xx + 4 * np.sin(yy / 17)).astype(np.float32)
        my = (yy + 4 * np.sin(xx / 13)).astype(np.float32)
        lab_v = cv2.remap(lab_v.astype(np.float32), mx, my, cv2.INTER_NEAREST)
        bord = (cv2.morphologyEx(lab_v, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0).astype(np.float32)
        web = cv2.GaussianBlur(bord, (0, 0), .8) * (zone > 0)
        out = np.maximum(out * .8, np.clip(web * 1.3, 0, 1))
    return out


def tissage(f, perso, sans_texture, pas=6.0):
    """Une texture de tissu dessinée au propre (demandé le 2026-12-09 sur Xingqiu R3 : « ajuste les textures de ses
    vêtements, là on dirait un brouillon, fais plus un style tissu ») : sur le scan, ses vêtements sombres ne montrent
    aucune gravure nette (la texture relevée n'était que du bruit agrandi) ; c'est donc un motif stylisé, pas relevé :
    un sergé 2/1 (fils de chaîne qui passent sur deux fils de trame et sous un, décalés d'un fil à chaque rang : des
    côtes en diagonale), fils de `pas` px, chaque fil arrondi (clair au milieu, sombre au bord), la trame un peu plus
    sombre que la chaîne. Pas sur les cheveux, le livre ni la main (`cheveux`, `livre`, `main` de VISAGES). Orienté, pour chaque grosse zone de l'outil des masques, dans le sens de son dessin (tenseur
    de structure, `amazing_r3.sens_des_zones`) : comme un vêtement cousu de pièces. Rend 0 à 1."""
    import amazing_r3
    zp = am.ROOT / 'tools' / '.cache' / 'zones' / f'{am.CARTE}({am.RARETE}).gros.png'
    dans = ((perso > 0) & (sans_texture == 0)).astype(np.uint8)
    # ce qui n'est pas du tissu : cheveux, livre, main (VISAGES)
    v = VISAGES.get(CLE, {})
    lab_f = cv2.cvtColor(cv2.GaussianBlur(f, (0, 0), 1.5), cv2.COLOR_BGR2LAB).astype(np.float32)
    pas_tissu = np.zeros((H, W), np.uint8)
    if 'cheveux' in v:
        x0, y0, x1, y1 = v['cheveux']
        z = np.zeros((H, W), np.uint8)
        z[y0:y1, x0:x1] = 1
        pas_tissu |= cv2.morphologyEx((z & ((lab_f[..., 2] - 128 < -6) | (lab_f[..., 0] < 90))).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
        if v.get('cheveux_pleins'):  # (des cheveux très clairs, presque blancs par endroits : tout le rectangle)
            pas_tissu |= z
    for poly in v.get('sans_tissu', ()):  # (des morceaux du personnage donnés en polygones : Keqing R3, 2026-12-27)
        cv2.fillPoly(pas_tissu, [np.array(poly, np.int32)], 1)
    if 'livre' in v:
        cv2.fillPoly(pas_tissu, [np.array(v['livre'], np.int32)], 1)
    if 'main' in v:
        x0, y0, x1, y1 = v['main']
        z = np.zeros((H, W), np.uint8)
        z[y0:y1, x0:x1] = 1
        pas_tissu |= cv2.morphologyEx((z & (lab_f[..., 0] > 170)).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    dans = dans & (1 - pas_tissu)
    if zp.exists():
        zi = cv2.imread(str(zp))
        zones = zi[..., 2].astype(np.int32) + 256 * zi[..., 1].astype(np.int32)
        ang = amazing_r3.sens_des_zones(f, zones, dans)
    else:
        ang = np.zeros((H, W), np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    c, s_ = np.cos(ang), np.sin(ang)
    u = (xx * c + yy * s_) / pas      # le long de la chaîne
    v = (-xx * s_ + yy * c) / pas     # en travers
    i, j = np.floor(u), np.floor(v)
    fu, fv = u - i, v - j
    chaine_dessus = ((i + j) % 3) != 0   # sergé 2/1 : deux sur trois
    fil = lambda t: np.sin(np.pi * t) ** .8
    # le fil de chaîne, vu sur toute sa longueur visible, s'arrondit aussi à ses bouts (là où il plonge)
    t = np.where(chaine_dessus, fil(fv) * (.75 + .25 * fil(fu)), .7 * fil(fu) * (.75 + .25 * fil(fv)))
    if VISAGES.get(CLE, {}).get('tissus'):
        t = tissus_par_couleur(f, dans, u, v, t, VISAGES[CLE]['tissus'])
    return (np.clip(t, 0, 1) * cv2.GaussianBlur(dans.astype(np.float32), (0, 0), 1.5)).astype(np.float32)


def tissus_par_couleur(f, dans, u, v, serge, ordre):
    """Un tissu par couleur de vêtement (Keqing R3, 2026-12-27 : « fais des textures différentes sur les vêtements selon
    leur couleur, là on dirait une seule texture utilisée partout sur ses habits »), comme Noëlle, dont la robe rouge,
    la jupe noire et le tablier ont chacun leur gravure. Les vêtements sont rangés par couleur imprimée (k-moyennes en
    Lab sur l'illustration lissée, autant de classes que de motifs dans `ordre`, de la plus sombre à la plus claire ;
    chaque point prend la classe majoritaire autour de lui, les miettes vont à leur voisine) ; chaque classe a son
    motif, dans le sens de la pièce (u : le long de la chaîne, v : en travers, en pas de fil) :
      resille   deux réseaux de fils fins croisés en losanges (des collants)
      serge     le sergé 2/1 de tissage() (des côtes en diagonale)
      chevrons  des côtes en diagonale qui changent de sens tous les quatre fils (un tissu à chevrons)
      satin     des fils fins et serrés, tous dans le sens de la pièce
      toile     une armure toile : un fil dessus, un fil dessous, en damier
      cotes     de larges côtes arrondies en travers de la pièce, séparées d'un fil fin (du côtelé, des volants)
    Tous ramenés à la même clarté moyenne : aucun vêtement n'est plus terne qu'un autre. `None` : pas de texture sur
    cette couleur (redit le même jour : « plutôt ceci : pas de texture sur les tights, ni sur les manchettes et voiles
    clairs, mets une texture seulement sur les parties purple foncé des vêtements »)."""
    fil = lambda t: np.sin(np.pi * np.mod(t, 1.0)) ** .8
    i, j = np.floor(u), np.floor(v)
    k = np.floor(u / 4.0)
    d = np.where(np.mod(k, 2) == 0, u - 4.0 * k, 4.0 - (u - 4.0 * k))
    motifs = {
        'serge': serge,
        'resille': np.maximum(fil((u + v) / 2.2), fil((u - v) / 2.2)) ** 3.0,
        'chevrons': fil((v + d) / 1.5) ** 1.6,
        'satin': fil(v * 1.5) ** 1.3 * (.8 + .2 * fil(u / 5.0)),
        'toile': np.where(np.mod(i + j, 2) == 0, fil(v) * (.55 + .45 * fil(u)), .62 * fil(u) * (.55 + .45 * fil(v))) ** 1.2,
        'cotes': np.maximum(fil(u / 2.5) ** .6, .0) * (.85 + .15 * fil(v * 1.5)),
    }
    lab = cv2.cvtColor(cv2.bilateralFilter(f, 9, 40, 7), cv2.COLOR_BGR2LAB).astype(np.float32)
    z = lab[dans > 0] * np.float32([1, 1.5, 1.5])  # (la teinte compte plus que la clarté : les collants bruns, le corsage violet)
    cv2.setRNGSeed(3)
    _, lbl, cen = cv2.kmeans(z, len(ordre), None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 80, .05), 5, cv2.KMEANS_PP_CENTERS)
    rang = np.argsort(np.argsort(cen[:, 0]))
    cl = np.full((H, W), -1, np.int32)
    cl[dans > 0] = rang[lbl.ravel()]
    votes = np.stack([cv2.GaussianBlur((cl == n).astype(np.float32), (0, 0), 4) for n in range(len(ordre))], 2)
    cl = np.where(dans > 0, np.argmax(votes, 2), -1)
    for _ in range(2):
        for n in range(len(ordre)):
            _, cc, st, _ = cv2.connectedComponentsWithStats((cl == n).astype(np.uint8), 4)
            petits = np.isin(cc, np.nonzero(st[:, 4] < 500)[0]) & (cc > 0)
            if petits.any():
                w = votes.copy()
                w[..., n] = -1
                cl = np.where(petits, np.argmax(w, 2), cl)
    out = np.zeros((H, W), np.float32)
    cible = float(serge[dans > 0].mean())
    for n, nom in enumerate(ordre):
        m = cl == n
        if nom and None in ordre:
            # (à côté de vêtements sans texture : pas de filet de tissu le long de leurs traits, que l'ombre du trait
            # range dans une couleur sombre : seulement les morceaux d'au moins 9 px de large et 2500 px)
            gros = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
            m = m & (cv2.dilate(gros, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0)
            _, cc, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), 8)
            m = np.isin(cc, np.nonzero(st[:, 4] >= 2500)[0]) & (cc > 0)  # (et d'au moins 2500 px)
        if m.any() and nom:
            mo = np.clip(motifs[nom], 0, 1)
            out[m] = np.clip(mo[m] * cible / max(float(mo[m].mean()), 1e-3), 0, 1)
            print(f'  tissu « {nom} » : {int(m.sum())} px, Lab ({cen[np.argmax(rang == n), 0] * 100 / 255:.0f}, {cen[np.argmax(rang == n), 1] / 1.5 - 128:.0f}, {cen[np.argmax(rang == n), 2] / 1.5 - 128:.0f})')
    ap = os.environ.get('TISSUS_APERCU')
    if ap:  # (un dossier : la carte des classes et les motifs, pour régler)
        pal = np.uint8([(40, 40, 40), (160, 60, 120), (220, 120, 60), (60, 200, 220), (200, 230, 120), (240, 240, 240), (90, 90, 250)])
        vis = np.zeros((H, W, 3), np.uint8)
        vis[cl >= 0] = pal[cl[cl >= 0] % len(pal)]
        cv2.imwrite(os.path.join(ap, 'tissus-classes.png'), cv2.resize(np.hstack([f, vis]), None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA))
        cv2.imwrite(os.path.join(ap, 'tissus-motifs.png'), (np.clip(out, 0, 1) * 255).astype(np.uint8))
    return out


def lignes_paralleles(zone, lam):
    """Des lignes fines parallèles au grand axe de la forme (une lame : le long de la lame), une par morceau (la lame,
    la poignée), au pas de la gravure de la carte (lam), nettes, d'un tiers de pas : le motif brillant d'un calque
    « Scintille… »."""
    out = np.zeros((H, W), np.float32)
    n, lbl = cv2.connectedComponents(zone.astype(np.uint8), 8)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    for i in range(1, n):
        ys, xs = np.nonzero(lbl == i)
        if len(xs) < 50:
            continue
        pts = np.stack([xs, ys], 1).astype(np.float32)
        _, vecs = cv2.PCACompute(pts, mean=None)
        ax = vecs[0]  # le grand axe ; les lignes le suivent, on compte le long de sa normale
        d = (xx * -ax[1] + yy * ax[0]) / lam
        l = np.clip((np.cos(2 * np.pi * d) - .5) / .5, 0, 1)
        out = np.where(lbl == i, l, out)
    return out


def glace(zone, lam, graine=13):
    """La texture de glace d'un décor (Chongyun R3, demandé le 2026-12-11 : « texture de glace sur le décor front » : les
    éclats de glace et les fleurs de givre) : chaque forme est fendue en facettes (cellules de Voronoï d'environ 40 px,
    aux bords droits), chacune rayée de lignes droites au pas de la gravure, dans un sens à elle (celui de la forme, à
    ±40° près : des plans de clivage qui ne s'alignent pas), et les fentes entre facettes en traits fins brillants.
    Rend 0 à 1."""
    rng = np.random.default_rng(graine)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    out = np.zeros((H, W), np.float32)
    ys, xs = np.nonzero(zone)
    if not len(xs):
        return out
    pas = 40
    gx, gy = np.meshgrid(np.arange(xs.min() - pas, xs.max() + pas, pas), np.arange(ys.min() - pas, ys.max() + pas, pas))
    gx = np.clip(gx + rng.uniform(-.45, .45, gx.shape) * pas, 0, W - 1).astype(np.int32)
    gy = np.clip(gy + rng.uniform(-.45, .45, gy.shape) * pas, 0, H - 1).astype(np.int32)
    graines = np.ones((H, W), np.uint8)
    graines[gy, gx] = 0
    _, cell = cv2.distanceTransformWithLabels(graines, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    n, lbl = cv2.connectedComponents(zone.astype(np.uint8), 8)
    # le sens de chaque forme (son grand axe), puis celui de chaque facette autour de lui
    sens_forme = np.zeros(n, np.float32)
    for i in range(1, n):
        yi, xi = np.nonzero(lbl == i)
        if len(xi) >= 50:
            _, vecs = cv2.PCACompute(np.stack([xi, yi], 1).astype(np.float32), mean=None)
            sens_forme[i] = np.arctan2(vecs[0][1], vecs[0][0])
    nc = int(cell.max()) + 1
    dev = np.radians(rng.uniform(-40, 40, nc)).astype(np.float32)
    ph = rng.random(nc).astype(np.float32)
    a = sens_forme[lbl] + dev[cell]
    d = (xx * -np.sin(a) + yy * np.cos(a)) / lam + ph[cell]
    lignes = np.clip((np.cos(2 * np.pi * d) - .5) / .5, 0, 1)
    # les facettes : la cellule dans la forme (une cellule à cheval sur deux formes en fait deux)
    fac = cell.astype(np.int64) * 4096 + lbl
    fente = (cv2.morphologyEx(fac.astype(np.float32), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0).astype(np.float32)
    fente = cv2.GaussianBlur(fente, (0, 0), .7)
    out = np.maximum(.8 * lignes, np.clip(fente * 1.4, 0, 1)) * (zone > 0)
    return out.astype(np.float32)


def fantome(zone):
    """La lueur du bord des talismans (Chongyun R3). Demandé le 2026-12-11 : « une texture fantomatique », d'abord des
    volutes dans toute la forme, retirées le même jour (« retire la texture à l'intérieur que tu as mis, on va mettre
    une sorte de vague qui se déplace du bas en haut des talismans, comme de l'énergie qui les parcourt ») : il ne
    reste ici que la lueur au bord de chaque forme, qui s'éteint vers l'intérieur en quelques px ; la vague est un
    calque de l'appli (.am-vg), vue à travers le masque « vague », menée par phase_des_talismans. Rend 0 à 1."""
    d = cv2.distanceTransform(np.pad(zone.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    return (.7 * np.exp(-d / 4.0) * (zone > 0)).astype(np.float32)


def phase_des_talismans(zone, lam, periode=420.0, graine=4):
    """La lumière qui se promène dans les talismans (Chongyun R3, demandé le 2026-12-11 : « comme l'effet de pluie dans
    le background de Xingqiu, la lumière qui parcourt le ciel », « bouger selon mon orientation de la carte », puis
    « juste la lumière qui se balade discrètement, pas si puissant, là on dirait un scanner d'imprimante » : une barre
    pleine traversait chaque talisman d'un bord à l'autre). Comme le ciel de Xingqiu : chaque talisman est fendu dans
    sa longueur en colonnes étroites (2 pas de gravure), rayées de lignes fines le long de son grand axe ; la phase est
    la distance au bout du bas le long de cet axe, rapportée à `periode` (px, repère 1376 × 1920), plus un décalage
    tiré au hasard par colonne : la lumière descend ou remonte chaque colonne, pas au même endroit de l'une à l'autre
    (de courtes traînées, pas une barre). Rend (phase 0 à 1, lignes 0 à 1)."""
    ph = np.zeros((H, W), np.float32)
    lignes = np.zeros((H, W), np.float32)
    rng = np.random.default_rng(graine)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    n, lbl = cv2.connectedComponents(zone.astype(np.uint8), 8)
    for i in range(1, n):
        m = lbl == i
        ys, xs = np.nonzero(m)
        if len(xs) < 50:
            continue
        _, vecs = cv2.PCACompute(np.stack([xs, ys], 1).astype(np.float32), mean=None)
        ax = vecs[0] if vecs[0][1] < 0 else -vecs[0]      # vers le haut de la carte
        u = xs * ax[0] + ys * ax[1]
        v = xx * -ax[1] + yy * ax[0]                      # en travers
        col = np.floor(v / (2 * lam)).astype(np.int64)
        col -= col[m].min() - 8
        dec = rng.random(int(col[m].max()) + 16).astype(np.float32)
        autour = cv2.dilate(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))) > 0
        t = (xx * ax[0] + yy * ax[1] - u.min()) / periode + dec[np.clip(col, 0, len(dec) - 1)]
        ph = np.where(autour, np.mod(t, 1), ph)
        lignes = np.where(autour, np.clip((np.cos(2 * np.pi * v / lam) - .15) / .85, 0, 1), lignes)
    return ph.astype(np.float32), lignes.astype(np.float32)


def dessin_imprime(f, zone):
    """Le dessin imprimé dans chaque forme (les signes et les traînées claires d'un talisman), de 0 à 1 : sa clarté
    rapportée à celle de la forme (du 10e au 95e centile), forme par forme."""
    L = cv2.cvtColor(cv2.GaussianBlur(f, (0, 0), .8), cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32)
    out = np.zeros((H, W), np.float32)
    n, lbl = cv2.connectedComponents(zone.astype(np.uint8), 8)
    for i in range(1, n):
        m = lbl == i
        if m.sum() < 50:
            continue
        q = np.percentile(L[m], [10, 95])
        out = np.where(m, np.clip((L - q[0]) / (q[1] - q[0] + 1e-6), 0, 1), out)
    return out


def sauve_phase(ph, nom):
    """Une phase en gris opaque, sans perte, à demi-taille : img/<série>/holo/<carte>(<rareté>).<nom>.webp."""
    from PIL import Image
    p = am.ROOT / 'img' / am.CARTE.split('-')[0] / 'holo' / f'{am.CARTE}({am.RARETE}).{nom}.webp'
    a = cv2.resize((ph * 255 + .5).clip(0, 255).astype(np.uint8), (W // 2, H // 2), interpolation=cv2.INTER_NEAREST)
    Image.fromarray(a).convert('RGB').save(p, lossless=True, quality=100, method=5)
    am.petit(p)
    print(p.relative_to(am.ROOT), f'{p.stat().st_size // 1024} Ko')


def maille_flocons(lam, pas=210):
    """Un fond gravé comme les hexagones de Noëlle, mais en flocons (Chongyun R3, demandé le 2026-12-11 : « pour le
    background, je veux bien une gravure comme Noëlle mais avec des flocons sans trop de détails, mais bien l'effet de
    texture comme les hexagones de Noëlle ») : une maille régulière d'hexagones (à plat : un côté en haut et en bas),
    d'un centre à l'autre `pas` px ; chaque hexagone en six secteurs rayés d'hexagones concentriques (les lignes
    parallèles à son côté, au pas de la gravure, d'un tiers de pas) ; au centre, un flocon simple : six branches en
    pointe (cinq lignes le long de la branche) et une paire de rameaux à 60° sur chacune (trois lignes), cerné d'un
    filet sombre. Trois sens pour les secteurs, les trois autres pour les branches : chaque branche est rayée en
    travers de son secteur, elle s'allume quand il s'éteint. Rend (lignes 0 à 1, le foil : un niveau par sens, comme
    am.foil, ((sens + 30) % 180) / 180)."""
    a = pas / 2.0
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    X, Y = xx - W / 2.0, yy - .35 * a
    lx = a * np.sqrt(3.0)                 # la maille : (lx, a) et (0, 2a)
    fi = X / lx
    fj = (Y - fi * a) / (2 * a)
    i0, j0 = np.floor(fi), np.floor(fj)
    dx = np.zeros((H, W), np.float32)
    dy = np.zeros((H, W), np.float32)
    d2 = np.full((H, W), np.inf, np.float32)
    for di in (0, 1):
        for dj in (0, 1):
            cx, cy = (i0 + di) * lx, (i0 + di) * a + (j0 + dj) * 2 * a
            e2 = (X - cx) ** 2 + (Y - cy) ** 2
            pres = e2 < d2
            dx, dy, d2 = np.where(pres, X - cx, dx), np.where(pres, Y - cy, dy), np.where(pres, e2, d2)
    k = np.round((np.arctan2(dy, dx) - np.pi / 2) / (np.pi / 3)).astype(np.int32)   # le secteur, autour de sa branche
    tk = np.pi / 2 + k * (np.pi / 3)
    p = dx * np.cos(tk) + dy * np.sin(tk)       # le long de la branche (0 au centre, a au côté)
    q = -dx * np.sin(tk) + dy * np.cos(tk)      # en travers
    trait = lambda d: np.clip((np.cos(2 * np.pi * d) - .5) / .5 * 1.6, 0, 1)
    sens = (90 + 60 * k + 90) % 180             # en degrés entiers : les hexagones concentriques
    lignes = trait(p / lam)
    # le flocon : la branche, en pointe
    R = .82 * a
    bras = (p >= 0) & (np.abs(q) < 2.5 * lam * np.clip((R - p) / (.3 * R), 0, 1))
    lignes = np.where(bras, trait(q / lam), lignes)
    sens = np.where(bras, (90 + 60 * k) % 180, sens)
    forme = bras.copy()
    # ses deux rameaux, à 60° de part et d'autre
    p0, lb = .5 * R, .38 * R
    for cote in (1, -1):
        le_long = (p - p0) * .5 + cote * q * (np.sqrt(3) / 2)
        travers = -(p - p0) * (np.sqrt(3) / 2) * cote + q * .5
        rameau = (le_long >= 0) & (np.abs(travers) < 1.5 * lam * np.clip((lb - le_long) / (.4 * lb), 0, 1)) & ~bras
        lignes = np.where(rameau, trait(travers / lam), lignes)
        sens = np.where(rameau, (90 + 60 * (k + cote)) % 180, sens)
        forme |= rameau
    # un filet sombre autour du flocon : il se détache de son hexagone
    filet = (cv2.dilate(forme.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0) & ~forme
    lignes = np.where(filet, 0, lignes)
    niveau = ((sens + 30) % 180) / 180.0
    print(f'  fond : maille de flocons, hexagones de {pas} px, traits de {lam:.1f} px')
    return lignes.astype(np.float32), niveau.astype(np.float32)


def foudre(zone, lam, graine=17):
    """La texture de foudre d'un décor (Keqing, demandé le 2026-12-11 : « le thème c'est la foudre ici, pour les effets
    et textures ») : dans chaque forme (un éclair, un arc d'énergie), des lignes fines en dents de scie le long de sa
    longueur, au pas de la gravure (deux ondes triangulaires de périodes différentes : des brisures irrégulières), et
    des filaments brillants, brisés, qui la parcourent (les arêtes d'un pavage de Voronoï, gardées par endroits
    seulement : des décharges qui se ramifient). Rend 0 à 1."""
    rng = np.random.default_rng(graine)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    out = np.zeros((H, W), np.float32)
    ys, xs = np.nonzero(zone)
    if not len(xs):
        return out
    tri = lambda t: 2 * np.abs(t - np.floor(t + .5))
    n, lbl, st, _ = cv2.connectedComponentsWithStats(zone.astype(np.uint8), 8)
    for i in range(1, n):
        if st[i][4] < 50:
            continue
        x0, y0, w, h = st[i][:4]
        sl = (slice(y0, y0 + h), slice(x0, x0 + w))
        m = lbl[sl] == i
        yi, xi = np.nonzero(m)
        _, vecs = cv2.PCACompute(np.stack([xi, yi], 1).astype(np.float32), mean=None)
        ax = vecs[0]
        u = xx[sl] * ax[0] + yy[sl] * ax[1]
        v = -xx[sl] * ax[1] + yy[sl] * ax[0]
        zig = 1.7 * lam * tri(u / (7.0 * lam) + rng.random()) + .9 * lam * tri(u / (4.3 * lam) + rng.random())
        l = np.clip((np.cos(2 * np.pi * (v + zig) / lam) - .5) / .5, 0, 1)
        out[sl] = np.where(m, l, out[sl])

    def pavage(pas):
        gx, gy = np.meshgrid(np.arange(xs.min() - pas, xs.max() + pas, pas), np.arange(ys.min() - pas, ys.max() + pas, pas))
        gx = np.clip(gx + rng.uniform(-.48, .48, gx.shape) * pas, 0, W - 1).astype(np.int32)
        gy = np.clip(gy + rng.uniform(-.48, .48, gy.shape) * pas, 0, H - 1).astype(np.int32)
        graines = np.ones((H, W), np.uint8)
        graines[gy, gx] = 0
        return cv2.distanceTransformWithLabels(graines, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)[1]
    c1, c2 = pavage(64), pavage(120)
    fil = (cv2.morphologyEx(c1.astype(np.float32), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0)
    garde = (rng.random(int(c2.max()) + 1) < .6)[c2]          # par endroits seulement
    fil = cv2.GaussianBlur((fil & garde).astype(np.float32), (0, 0), .8)
    out = np.maximum(.7 * out, np.clip(fil * 1.5, 0, 1)) * (zone > 0)
    return out.astype(np.float32)


def phase_de_la_foudre(zone, periode=300.0, graine=6):
    """Le courant qui parcourt la foudre (Keqing, 2026-12-11 ; le calque .am-vg de l'appli, comme la lumière des
    talismans de Chongyun) : où en est chaque pixel le long de son éclair, la distance parcourue dans la forme depuis
    son bout du haut (de proche en proche : elle suit les zigzags et les courbes), rapportée à `periode` (px, repère
    1376 × 1920), plus un décalage tiré au hasard par éclair. Rend la phase, 0 à 1."""
    rng = np.random.default_rng(graine)
    z = cv2.resize(zone.astype(np.uint8), (W // 2, H // 2), interpolation=cv2.INTER_NEAREST)
    n, lbl, st, _ = cv2.connectedComponentsWithStats(z, 8)
    atteint = np.zeros_like(z)
    for i in range(1, n):
        yi, xi = np.nonzero(lbl == i)
        if len(xi) < 2:
            atteint[yi, xi] = 1
            continue
        _, vecs = cv2.PCACompute(np.stack([xi, yi], 1).astype(np.float32), mean=None)
        ax = vecs[0] if vecs[0][1] > 0 else -vecs[0]
        k = int(np.argmin(xi * ax[0] + yi * ax[1]))            # le bout du haut
        atteint[yi[k], xi[k]] = 1
    dist = np.zeros(z.shape, np.float32)
    noyau = np.ones((3, 3), np.uint8)
    k = 0
    while True:
        k += 1
        nouveau = cv2.dilate(atteint, noyau) & z & (1 - atteint)
        if not nouveau.any():
            break
        dist[nouveau > 0] = k
        atteint |= nouveau
    ph = np.mod(dist * 2 / periode + rng.random(n).astype(np.float32)[lbl], 1)
    # autour des formes (leur bord adouci) : la phase du pixel de la forme le plus proche
    _, proche = cv2.distanceTransformWithLabels(1 - z, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.nonzero(z)
    table = np.zeros(int(proche.max()) + 1, np.float32)
    table[proche[ys, xs]] = ph[ys, xs]
    ph = table[proche]
    return cv2.resize(ph, (W, H), interpolation=cv2.INTER_NEAREST).astype(np.float32)


def maille_eclairs(lam, pas=210):
    """Un fond gravé comme les hexagones de Noëlle, en éclairs (Keqing, 2026-12-11 : la maille de flocons de Chongyun,
    au thème de la foudre) : la même maille régulière d'hexagones à plat, chacun en six secteurs rayés d'hexagones
    concentriques ; au centre, un éclair (le zigzag classique, penché d'un côté ou de l'autre d'un hexagone au
    suivant), rayé dans sa longueur, cerné d'un filet sombre. Le foil : un niveau par sens pour les secteurs, un autre
    pour l'éclair, qui s'allume à part. Rend (lignes 0 à 1, foil 0 à 1)."""
    a = pas / 2.0
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    X, Y = xx - W / 2.0, yy - .35 * a
    lx = a * np.sqrt(3.0)
    fi = X / lx
    fj = (Y - fi * a) / (2 * a)
    i0, j0 = np.floor(fi), np.floor(fj)
    dx = np.zeros((H, W), np.float32)
    dy = np.zeros((H, W), np.float32)
    d2 = np.full((H, W), np.inf, np.float32)
    pair = np.zeros((H, W), bool)
    for di in (0, 1):
        for dj in (0, 1):
            cx, cy = (i0 + di) * lx, (i0 + di) * a + (j0 + dj) * 2 * a
            e2 = (X - cx) ** 2 + (Y - cy) ** 2
            pres = e2 < d2
            dx, dy, d2 = np.where(pres, X - cx, dx), np.where(pres, Y - cy, dy), np.where(pres, e2, d2)
            pair = np.where(pres, np.mod(i0 + di + j0 + dj, 2) == 0, pair)
    k = np.round((np.arctan2(dy, dx) - np.pi / 2) / (np.pi / 3)).astype(np.int32)
    tk = np.pi / 2 + k * (np.pi / 3)
    p = dx * np.cos(tk) + dy * np.sin(tk)
    trait = lambda d: np.clip((np.cos(2 * np.pi * d) - .5) / .5 * 1.6, 0, 1)
    sens = (90 + 60 * k + 90) % 180
    lignes = trait(p / lam)
    niveau = ((sens + 30) % 180) / 180.0
    # l'éclair : dessiné une fois, lu dans chaque hexagone (retourné dans un hexagone sur deux)
    R = .66 * a
    c = int(np.ceil(a)) + 2
    forme_e = np.array([(.40, -1.0), (.18, -1.0), (-.42, .10), (-.05, .10), (-.22, 1.0), (.45, -.22), (.06, -.22)], np.float32)
    tuile = np.zeros((2 * c + 1, 2 * c + 1), np.uint8)
    cv2.fillPoly(tuile, [np.round(forme_e * R + c).astype(np.int32)], 1)
    sx = np.where(pair, dx, -dx)
    ix, iy = np.clip(np.round(sx).astype(np.int32) + c, 0, 2 * c), np.clip(np.round(dy).astype(np.int32) + c, 0, 2 * c)
    eclair = tuile[iy, ix] > 0
    filet = cv2.dilate(tuile, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))[iy, ix] > 0
    # ses rayures : dans sa longueur (de sa pointe du haut à celle du bas)
    ux, uy = -.51, 2.0
    nrm = float(np.hypot(ux, uy))
    travers = (sx * uy - dy * ux) / nrm
    lignes = np.where(filet, 0, lignes)
    lignes = np.where(eclair, trait(travers / lam), lignes)
    niveau = np.where(eclair, .33, niveau)
    print(f"  fond : maille d'éclairs, hexagones de {pas} px, traits de {lam:.1f} px")
    return lignes.astype(np.float32), niveau.astype(np.float32)


def flux(zone, lam, style, graine=19):
    """La texture d'un décor de flammes, de vent ou de feuilles (cartes relevées d'office, 2026-12-11 : le style de
    l'élément de la carte), comme `eau` et `foudre` : dans chaque forme, des lignes fines le long de sa longueur, au
    pas de la gravure. feu : des langues qui ondulent de plus en plus serré, une sur cinq plus vive ; vent : de longues
    stries souples, espacées, avec des rafales plus claires ; feuille : des nervures en chevrons de part et d'autre de
    la nervure du milieu. Rend 0 à 1."""
    rng = np.random.default_rng(graine)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    out = np.zeros((H, W), np.float32)
    trait = lambda d: np.clip((np.cos(2 * np.pi * d) - .5) / .5, 0, 1)
    n, lbl, st, cen = cv2.connectedComponentsWithStats(zone.astype(np.uint8), 8)
    for i in range(1, n):
        if st[i][4] < 50:
            continue
        x0, y0, w, h = st[i][:4]
        sl = (slice(y0, y0 + h), slice(x0, x0 + w))
        m = lbl[sl] == i
        yi, xi = np.nonzero(m)
        _, vecs = cv2.PCACompute(np.stack([xi, yi], 1).astype(np.float32), mean=None)
        ax = vecs[0]
        u = (xx[sl] - cen[i][0]) * ax[0] + (yy[sl] - cen[i][1]) * ax[1]
        v = -(xx[sl] - cen[i][0]) * ax[1] + (yy[sl] - cen[i][1]) * ax[0]
        p1, p2, p3 = rng.random(3) * 2 * np.pi
        if style == 'feu':
            w_ = 4.0 * np.sin(2 * np.pi * u / 61 + p1) + 2.2 * np.sin(2 * np.pi * u / 27 + p2) + 1.1 * np.sin(2 * np.pi * u / 13 + p3)
            l = trait((v + w_) / lam) * (.7 + .3 * (np.sin(2 * np.pi * (v + w_) / (5 * lam) + p3) > .3))
        elif style == 'vent':
            w_ = 5.0 * np.sin(2 * np.pi * u / 170 + p1) + 2.0 * np.sin(2 * np.pi * u / 75 + p2)
            rafale = np.clip(np.sin(2 * np.pi * (v + w_) / (7 * lam) + p3), 0, 1) ** 3
            l = np.maximum(.7 * trait((v + w_) / (1.3 * lam)), rafale)
        else:  # feuille
            l = np.maximum(trait((.57 * u - .82 * np.abs(v)) / lam), (np.abs(v) < 1.3).astype(np.float32))
        out[sl] = np.where(m, l, out[sl])
    return (out * (zone > 0)).astype(np.float32)


GLYPHES = {
    'goutte': [(0, -1), (.28, -.45), (.5, .05), (.55, .4), (.42, .75), (.2, .95), (0, 1), (-.2, .95), (-.42, .75), (-.55, .4), (-.5, .05), (-.28, -.45)],
    'flamme': [(.05, -1), (.3, -.5), (.25, -.2), (.5, -.45), (.6, .1), (.5, .6), (.25, .95), (0, 1), (-.3, .92), (-.55, .55), (-.6, .1), (-.4, -.3), (-.2, -.05), (-.15, -.5)],
    'feuille': [(0, -1), (.33, -.62), (.5, -.1), (.43, .4), (.2, .82), (0, 1), (-.2, .82), (-.43, .4), (-.5, -.1), (-.33, -.62)],
    'cristal': [(0, -1), (.5, -.5), (.5, .45), (0, 1), (-.5, .45), (-.5, -.5)],
}


def maille_glyphe(lam, pas=210, glyphe='goutte'):
    """Le fond gravé d'une carte relevée d'office (2026-12-11) : la maille d'hexagones de Chongyun et de Keqing, avec
    au centre de chaque hexagone le motif de l'élément de la carte : flocon (maille_flocons), éclair (maille_eclairs),
    goutte, flamme, feuille, cristal ou tourbillon ; le motif est rayé de lignes qui suivent son bord (la feuille : de
    nervures en chevrons ; le cristal : de deux facettes), cerné d'un filet sombre, retourné d'un hexagone au suivant,
    et il a son niveau de foil à lui : il s'allume à part des secteurs. Rend (lignes 0 à 1, foil 0 à 1)."""
    if glyphe == 'flocon':
        return maille_flocons(lam, pas)
    if glyphe == 'eclair':
        return maille_eclairs(lam, pas)
    a = pas / 2.0
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    X, Y = xx - W / 2.0, yy - .35 * a
    lx = a * np.sqrt(3.0)
    fi = X / lx
    fj = (Y - fi * a) / (2 * a)
    i0, j0 = np.floor(fi), np.floor(fj)
    dx = np.zeros((H, W), np.float32)
    dy = np.zeros((H, W), np.float32)
    d2 = np.full((H, W), np.inf, np.float32)
    pair = np.zeros((H, W), bool)
    for di in (0, 1):
        for dj in (0, 1):
            cx, cy = (i0 + di) * lx, (i0 + di) * a + (j0 + dj) * 2 * a
            e2 = (X - cx) ** 2 + (Y - cy) ** 2
            pres = e2 < d2
            dx, dy, d2 = np.where(pres, X - cx, dx), np.where(pres, Y - cy, dy), np.where(pres, e2, d2)
            pair = np.where(pres, np.mod(i0 + di + j0 + dj, 2) == 0, pair)
    k = np.round((np.arctan2(dy, dx) - np.pi / 2) / (np.pi / 3)).astype(np.int32)
    tk = np.pi / 2 + k * (np.pi / 3)
    p = dx * np.cos(tk) + dy * np.sin(tk)
    trait = lambda d: np.clip((np.cos(2 * np.pi * d) - .5) / .5 * 1.6, 0, 1)
    lignes = trait(p / lam)
    niveau = (((90 + 60 * k + 90) % 180 + 30) % 180) / 180.0
    # le motif : dessiné une fois dans une tuile, lu dans chaque hexagone
    R = .64 * a
    c = int(np.ceil(a)) + 2
    ty, tx = np.mgrid[-c:c + 1, -c:c + 1].astype(np.float32)
    tuile = np.zeros((2 * c + 1, 2 * c + 1), np.uint8)
    if glyphe == 'tourbillon':
        # trois bras en virgule autour du centre
        for j in range(3):
            for t in np.linspace(0, 1, 60):
                r_, th = R * (.1 + .85 * t), j * 2 * np.pi / 3 + 2.0 * t
                cv2.circle(tuile, (int(round(c + r_ * np.cos(th))), int(round(c + r_ * np.sin(th)))), int(round(R * .2 * (1 - .7 * t) + 2)), 1, -1)
    else:
        cv2.fillPoly(tuile, [np.round(np.array(GLYPHES[glyphe], np.float32) * R + c).astype(np.int32)], 1)
    coord = cv2.distanceTransform(tuile, cv2.DIST_L2, 5)          # des lignes qui suivent le bord du motif
    niv_t = np.full(tuile.shape, .33, np.float32)
    if glyphe == 'feuille':
        coord = np.where(np.abs(tx) < 1.5, 0, .57 * ty - .82 * np.abs(tx) + lam / 2)
    elif glyphe == 'cristal':
        coord = np.where(tx < 0, .87 * tx + .5 * ty, .87 * tx - .5 * ty)
        niv_t = np.where(tx < 0, .12, .62).astype(np.float32)
    sx = np.where(pair, dx, -dx)
    ix, iy = np.clip(np.round(sx).astype(np.int32) + c, 0, 2 * c), np.clip(np.round(dy).astype(np.int32) + c, 0, 2 * c)
    dedans = tuile[iy, ix] > 0
    filet = cv2.dilate(tuile, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))[iy, ix] > 0
    lignes = np.where(filet, 0, lignes)
    lignes = np.where(dedans, trait(coord[iy, ix] / lam), lignes)
    niveau = np.where(dedans, niv_t[iy, ix], niveau)
    print(f"  fond : maille de {glyphe}s, hexagones de {pas} px, traits de {lam:.1f} px")
    return lignes.astype(np.float32), niveau.astype(np.float32)


def calques_au_dessus(i):
    """Les calques de décor et le personnage rangés au-dessus du calque i dans l'outil des masques, réunis (0 / 1)."""
    j = am.ROOT / 'tools' / '.cache' / 'masques' / 'dessin' / f'{am.CARTE}({am.RARETE}).json'
    out = np.zeros((H, W), np.uint8)
    if not j.exists():
        return out
    calques = json.loads(j.read_text(encoding='utf-8'))['calques']
    ids = [c['id'] for c in calques if not c.get('nom', '').strip().lower().startswith(('brillance', 'sans ', 'scintill', 'contour', 'gravure'))]
    for k in ids[ids.index(i) + 1:] if i in ids else ():
        out |= calque_seul(k)
    return out


def calque_seul(i):
    """Un calque dessiné de l'outil des masques, par son identifiant (0 / 1, W × H), ou des zéros."""
    q = am.ROOT / 'tools' / '.cache' / 'masques' / 'dessin' / f'{am.CARTE}({am.RARETE}).{i}.png'
    if not q.exists():
        return np.zeros((H, W), np.uint8)
    m = cv2.imdecode(np.fromfile(str(q), np.uint8), cv2.IMREAD_GRAYSCALE)
    return (cv2.resize(m, (W, H), interpolation=cv2.INTER_LINEAR) > 127).astype(np.uint8)


def sans_doubles(f, tr, perso):
    """Pas de double trait le long d'une ligne claire imprimée (relevé le 2026-12-09 sur les plis du short de Xingqiu :
    « ça fait double bordure / double contour ») : un pli dessiné en trait clair sur un aplat sombre a un bord sombre de
    chaque côté, que la détection des traits prenait pour deux traits. Les traits à moins de 5 px d'une ligne claire
    fine sur un aplat sombre (chapeau haut-de-forme blanc de 7 px, d'au moins 30 px : plis, reflets des cheveux, galons
    dorés du manteau ; pas le bord d'un aplat clair) sont retirés : la ligne claire reste
    telle qu'imprimée ; les miettes de moins de 25 px aussi."""
    lf, _, _ = am.lab(f, .6)
    ouv = cv2.morphologyEx(lf, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    ligne = ((lf - ouv > 22) & (ouv < 135) & (perso > 0)).astype(np.uint8)  # fine, plus claire des deux côtés, sur du sombre (135 : le bas du short, plus clair)
    ligne = am.composantes(ligne, lambda st: max(st[2], st[3]) >= 30)
    # prolongée là où elle pâlit (hystérésis : une ligne plus faible gardée si elle continue une ligne déjà trouvée ;
    # relevé le 2026-12-09 : le bas des plis du short, plus pâle, gardait ses traits)
    faible = ((lf - ouv > 6) & (ouv < 155) & (perso > 0)).astype(np.uint8)  # (6 et 155 depuis le 2026-12-10 : « le centre des coutures du short, il manque un peu de trait »)
    nb, lbl = cv2.connectedComponents(faible | ligne, 8)
    garde = np.zeros(nb, bool)
    garde[np.unique(lbl[ligne > 0])] = True
    garde[0] = False
    ligne = garde[lbl].astype(np.uint8)
    pres = cv2.distanceTransform((1 - ligne).astype(np.uint8), cv2.DIST_L2, 5) <= 5
    t = tr * (1 - pres)
    t = t * am.composantes((t > .3).astype(np.uint8), lambda st: st[4] >= 25)
    print(f'  traits : {int(((tr > .3) & pres).sum())} px retirés le long des lignes claires (doubles traits)')
    return t.astype(np.float32), ligne


def filigrane():
    """Le filigrane imprimé en bas à gauche des R3 / R4 (le sceau rond de Shining Soul, au même endroit sur toutes ;
    relevé sur la médiane de 30 R3) : pas de traits dessus (demandé le 2026-12-09 : « le logo watermark ne doit pas
    être contouré »)."""
    m = np.zeros((H, W), np.float32)
    cv2.circle(m, (150, 1760), 220, 1, -1)
    return m


def contour_zone(perso):
    """La bande du contour du personnage dessiné et ses abords (0 à 4,5 px du tracé, des deux côtés), adoucie : rien
    d'autre que le contour n'y brille."""
    a = cv2.distanceTransform(perso.astype(np.uint8), cv2.DIST_L2, 5)
    b = cv2.distanceTransform((1 - perso).astype(np.uint8), cv2.DIST_L2, 5)
    return cv2.GaussianBlur(((a < 4.5) & (b < 2)).astype(np.float32), (0, 0), .8)


def sans_traits_au_bord(tr, perso, large=9.0):
    """Les traits intérieurs, jamais sur le contour du personnage dessiné (relevé le 2026-12-09 sur Xingqiu : « des
    lineart d'intérieur se retrouvent sur le contour de mon masque, ça ne doit pas être le cas ») : rien hors du
    personnage ni dans la bande du contour (3,5 px), et, à moins de `large` px du bord, rien de ce qui le longe (sens
    du trait proche de celui du bord) ; un trait qui arrive de l'intérieur sur le contour le rejoint toujours."""
    d = cv2.distanceTransform(perso.astype(np.uint8), cv2.DIST_L2, 5)
    nx, ny = cv2.Sobel(cv2.GaussianBlur(d, (0, 0), 2), cv2.CV_32F, 1, 0), cv2.Sobel(cv2.GaussianBlur(d, (0, 0), 2), cv2.CV_32F, 0, 1)
    gx, gy = cv2.Sobel(tr, cv2.CV_32F, 1, 0), cv2.Sobel(tr, cv2.CV_32F, 0, 1)
    jxx, jyy, jxy = (cv2.GaussianBlur(a, (0, 0), 2.5) for a in (gx * gx, gy * gy, gx * gy))
    # normale du trait (le sens de son gradient) et normale du bord : parallèles quand le trait longe le bord
    tn = .5 * np.arctan2(2 * jxy, jxx - jyy)
    cos = np.abs(np.cos(tn - np.arctan2(ny, nx)))
    longe = (d < large) & (cos > .75) & (np.hypot(nx, ny) > 1e-3)
    out = tr * (d > 3.5) * (~longe)
    keep = am.composantes((out > .3).astype(np.uint8), lambda st: st[4] >= 25)
    out = out * cv2.dilate(keep, np.ones((3, 3), np.uint8))
    print(f'  traits : {int(((tr > .5) & ~(out > .5)).sum())} px retirés le long du contour du personnage dessiné')
    return out.astype(np.float32)


def lineart_texture(f, ct, tr, perso, vis, lam, libre, scintille=None, tissu=None, brillance=None, plis=None, sans_texture=None, v=None, courbes=None):
    """Le lineart par la texture (demandé le 2026-12-10 sur Xingqiu R3, comme son épée : « reproduire cet effet sur tout
    le contour du personnage, via la texture plutôt que le tracé direct, pareil pour son lineart interne ») : contour et
    traits intérieurs ne sont plus tracés d'un trait plein ; sur leur bande, la texture qui est dessous (le sergé sur
    les vêtements, les lignes de la lame sur l'épée, ailleurs des hachures au pas de la gravure), dans le calque du
    contour (.am-ct), à la couleur de ce qu'il borde (« si le contour passe sur les cheveux bleus, il doit être bleu, sur
    l'épée verte, il est vert » ; dans les arêtes, il prenait leur métal nacré, lu comme un arc-en-ciel).
    Retours du 2026-12-10 :
    - les traits intérieurs suivent l'épaisseur du trait imprimé (ils étaient tous épais) et s'affinent en pointe à
      leurs bouts libres ;
    - une couleur par trait (la médiane de ce qu'il borde), pas une couleur par pixel ; le contour, la sienne lissée le
      long du tracé ; les plis du short (lignes claires) en font partie, à la couleur du short (ils étaient verts, du
      métal des arêtes, à côté d'un contour bleu) ;
    - là où les traits s'amassent (broderies, nœud), ils sont plus fins et plus discrets (« ça fait trop fourni ») ;
      dans un calque « Brillance… » (le nœud, qui brille déjà), plus encore ;
    - le visage garde ses traits tracés (yeux, bouche, sourcils), mais le bord des cheveux sur le visage prend l'effet
      (« on peut bien prendre le contour de ses cheveux »).
    Toutes les R3 et R4 « amazing » depuis le 2026-12-10 (« on va utiliser cette façon de faire pour les effets holo des
    cartes ») : Noëlle R4 (amazing.py) et R3 (amazing_r3.py) l'appellent aussi ; les calques propres à une carte
    (« Scintille », « Brillance », « Sans texture », plis, tissu dessiné) et les réglages de VISAGES (v) sont facultatifs :
    sans tissu, des hachures au pas de la gravure.
    courbes : (bande, axe) des traits de tools/lineart.py, à prendre tels quels à la place des traits détectés au pixel.
    Rend le masque, sa couleur (BGR), la bande (à retirer dessous), le contour et les traits tracés qui restent."""
    vide = np.zeros((H, W), np.uint8)
    scintille = vide if scintille is None else scintille
    brillance = vide if brillance is None else brillance
    sans_texture = vide if sans_texture is None else sans_texture
    tissu = vide.astype(np.float32) if tissu is None else tissu
    v = VISAGES.get(CLE, {}) if v is None else v
    lab = cv2.cvtColor(cv2.GaussianBlur(f, (0, 0), 1.2), cv2.COLOR_BGR2LAB).astype(np.float32)
    rect = lambda r: (lambda m: (m.__setitem__((slice(r[1], r[3]), slice(r[0], r[2])), 1), m)[1])(np.zeros((H, W), np.uint8))
    # le visage : ses traits restent tracés, sauf le bord des cheveux (bleu sombre), hors des sourcils
    cheveux = rect(v['cheveux']) & ((lab[..., 2] - 128 < -12) & (lab[..., 0] < 150)).astype(np.uint8) if 'cheveux' in v else np.zeros((H, W), np.uint8)
    pres_cheveux = cv2.dilate(cheveux, np.ones((7, 7), np.uint8)) & (1 - rect(v['sourcils']) if 'sourcils' in v else 1)
    visage = cv2.dilate((vis > .3).astype(np.uint8), np.ones((9, 9), np.uint8)) & (1 - pres_cheveux)
    garde = np.clip(cv2.GaussianBlur(visage.astype(np.float32), (0, 0), 2), 0, 1)
    print(f"  lineart par la texture : {int(((tr > .2) & (vis > .3) & (pres_cheveux > 0)).sum())} px du bord des cheveux sur le visage")

    # la texture de dessous
    sur_epee = cv2.GaussianBlur(scintille.astype(np.float32), (0, 0), 1.5) if scintille.any() else np.zeros((H, W), np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    hach = np.clip((np.cos(2 * np.pi * (xx + yy) / np.sqrt(2) / lam) - .2) / .8, 0, 1)  # (profil doux : pas de marches)
    a_tissu = cv2.GaussianBlur(cv2.morphologyEx((tissu > .02).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)).astype(np.float32), (0, 0), 2) * (1 - sur_epee)
    sous = np.clip(tissu / (np.percentile(tissu[tissu > .02], 90) + 1e-6), 0, 1) if (tissu > .02).any() else tissu
    tex = sous * a_tissu + hach * (1 - a_tissu)
    if scintille.any():
        tex = tex * (1 - sur_epee) + lignes_paralleles(cv2.dilate(scintille, np.ones((9, 9), np.uint8)), lam) * sur_epee
    # moins crantée (demandé le 2026-12-10 : « rendre moins crantés les traits à l'intérieur du lineart ») : les lignes,
    # seuillées net au pixel, faisaient des marches d'escalier en biais ; lissées d'un peu moins d'un px
    tex = cv2.GaussianBlur(tex.astype(np.float32), (0, 0), .9)

    # le contour : la bande du tracé, à largeur fixe (comme validé)
    trait_c = (ct > .2).astype(np.uint8)
    bande_c = cv2.GaussianBlur(cv2.dilate(trait_c, np.ones((5, 5), np.uint8)).astype(np.float32), (0, 0), 1.5)

    # les traits intérieurs : leur axe, l'épaisseur du trait imprimé le long de cet axe
    tr_t = tr * (1 - garde)
    lignes = (tr_t > .2).astype(np.uint8)
    if courbes is not None:
        lignes = courbes[1] & (garde < .5).astype(np.uint8)
    if plis is not None and courbes is None:
        lignes |= plis
    # le bord des cheveux sur le visage : pas dans les traits détectés (allégés ou retirés sur le visage) ; le trait
    # d'encre entre le bleu des cheveux et la peau claire, dans le rectangle du visage, hors des sourcils
    if 'cheveux' in v and courbes is None:
        peau = ((lab[..., 2] - 128 > -4) & (lab[..., 0] > 200)).astype(np.uint8)
        k5 = np.ones((7, 7), np.uint8)
        bord = cv2.dilate(cheveux, k5) & cv2.dilate(peau, k5) & cv2.dilate((vis > .3).astype(np.uint8), np.ones((15, 15), np.uint8))
        # tout le bord, sourcils compris (redemandé le 2026-12-10 : « j'autorise pour le contour des cheveux à passer
        # sur le visage seulement » : les mèches de la frange traversent le rectangle des sourcils, leur bord y était
        # coupé) : l'encre entre le bleu des cheveux et la peau, mais pas les yeux (cils et iris, à moins de 15 px de
        # l'iris brun-orangé)
        encre_v = ((cv2.morphologyEx(lab[..., 0], cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) > 25) | (lab[..., 0] < 70)).astype(np.uint8)
        bord |= encre_v & cv2.dilate(cheveux, np.ones((5, 5), np.uint8)) & cv2.dilate(peau, np.ones((11, 11), np.uint8)) & (vis > .3).astype(np.uint8)
        iris = ((lab[..., 1] - 128 > 8) & (lab[..., 2] - 128 > 18) & (lab[..., 0] < 170) & (vis > .3)).astype(np.uint8)
        iris = am.composantes(cv2.morphologyEx(iris, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)), lambda st: st[4] >= 150)
        yeux = cv2.dilate(iris, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
        bord = am.composantes(bord & (1 - yeux), lambda st: st[4] >= 40)
        lignes |= bord
        print(f'  bord des cheveux sur le visage : {int(am.amincit(bord).sum())} px')
    # les dorures foncées, remplies de texture brillante plutôt que bordées d'un trait (demandé le 2026-12-10 : « bien
    # suivre les contours dorés dans sa cape », puis « est-ce qu'on peut remplir les dorures foncées de texture brillante
    # plutôt ») : le doré soutenu (b* > 22, clarté de 90 à 200 : nuage sur l'empiècement sombre, nuages et plumes de la
    # doublure crème, chaînette, galons), pas la crème claire ; hors du visage, du nœud (« Brillance ») et de l'épée ;
    # au moins 40 px. Plus de trait dedans : la dorure entière brille, à sa couleur
    # (jaune ou orangé, pas rouge : a* sous 0,7 b* ; l'or de Xingqiu est à 0,2 à 0,6, une robe rouge au-dessus de 1)
    dore = ((lab[..., 2] - 128 > 22) & (lab[..., 1] - 128 < .7 * (lab[..., 2] - 128)) & (lab[..., 0] > 90) & (lab[..., 0] < 200) & (perso > 0)).astype(np.uint8)
    dore &= (cv2.dilate((vis > .3).astype(np.uint8), np.ones((9, 9), np.uint8)) == 0).astype(np.uint8)
    dore &= (cv2.dilate(brillance, np.ones((5, 5), np.uint8)) == 0).astype(np.uint8) & (cv2.dilate(scintille, np.ones((9, 9), np.uint8)) == 0).astype(np.uint8)
    dore = cv2.morphologyEx(dore, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    if v.get('dorure_fine'):
        # les galons dorés fins sur le bleu marine (relevé le 2026-12-10 sur Xingqiu R4 : « rendre les dorures des
        # vêtements dorées aussi sur les parties bleues ») : deux à trois px d'or, mêlés au bleu par le lissage, sous le
        # seuil (b* > 22) : relevés sans lissage, plus bas (b* > 10, toujours jaune : a* sous 0,6 b*), seulement ce qui
        # est fin (ce qui reste après une ouverture à 5 px n'en est pas), hors peau et calques « Sans texture »
        lab0 = cv2.cvtColor(f, cv2.COLOR_BGR2LAB).astype(np.float32)
        fin_or = ((lab0[..., 2] - 128 > 10) & (lab0[..., 1] - 128 < .6 * (lab0[..., 2] - 128)) & (lab0[..., 0] > 70) & (lab0[..., 0] < 225) & (perso > 0)).astype(np.uint8)
        fin_or &= 1 - cv2.morphologyEx(fin_or, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        fin_or &= (cv2.dilate(sans_texture, np.ones((7, 7), np.uint8)) == 0).astype(np.uint8)
        fin_or &= (cv2.dilate((vis > .3).astype(np.uint8), np.ones((9, 9), np.uint8)) == 0).astype(np.uint8)
        fin_or &= (cv2.dilate(brillance, np.ones((5, 5), np.uint8)) == 0).astype(np.uint8) & (cv2.dilate(scintille, np.ones((9, 9), np.uint8)) == 0).astype(np.uint8)
        fin_or = am.composantes(fin_or, lambda st: st[4] >= 25 and max(st[2], st[3]) >= 20)
        print(f'  galons dorés fins : {int(fin_or.sum())} px')
        dore = dore | fin_or
    if v.get('dorure_relative'):
        # l'or clair des nuages sur la doublure crème (relevé le 2026-12-10 sur Xingqiu R4 : « il manque un peu de doré
        # au-dessus du texte ») : clarté 200 à 215, au-dessus du seuil, mais plus sombre de 9 que la crème autour (le
        # haut local de la clarté du crème, sur 31 px) et plus jaune (b* > 24)
        L_, a_, b_ = lab[..., 0], lab[..., 1] - 128, lab[..., 2] - 128
        creme = ((b_ > 20) & (a_ < .7 * b_) & (L_ > 150) & (perso > 0)).astype(np.uint8)
        haut = cv2.GaussianBlur(cv2.dilate(np.where(creme > 0, L_, 0).astype(np.float32), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))), (0, 0), 6)
        rel = ((creme > 0) & (L_ < haut - 9) & (L_ <= 225) & (b_ > 24)).astype(np.uint8)
        rel &= (cv2.dilate((vis > .3).astype(np.uint8), np.ones((9, 9), np.uint8)) == 0).astype(np.uint8)
        rel &= (cv2.dilate(brillance, np.ones((5, 5), np.uint8)) == 0).astype(np.uint8) & (cv2.dilate(scintille, np.ones((9, 9), np.uint8)) == 0).astype(np.uint8)
        rel &= (cv2.dilate(sans_texture, np.ones((7, 7), np.uint8)) == 0).astype(np.uint8)
        rel = cv2.morphologyEx(rel, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        print(f"  dorures claires (plus sombres que la crème) : {int((rel & (1 - dore)).sum())} px ajoutés")
        dore = dore | rel
    # sous le texte aussi (demandé le 2026-12-10 : « prends bien les textures doré foncé à côté du texte, tu peux même
    # remplir derrière le texte, comme il passe par-dessus ça ne se verra pas ») : dans les lignes de texte, l'encre des
    # lettres faisait des trous ; refermés (le texte est reposé par-dessus dans l'appli)
    lignes_tx = cv2.dilate((am.calque('texte') > .3).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_RECT, (9, 31)))
    dore |= cv2.morphologyEx(dore, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))) & lignes_tx & (perso > 0).astype(np.uint8)
    # pas sur un tissu blanc (relevé le 2026-12-10 : « retire les dorures du tissu », le nuage crème imprimé sur l'écharpe
    # blanche sous le nœud) : un morceau doré dont l'entourage (un anneau de 6 px) est clair et peu jaune ; ni dans les
    # rectangles « sans_dorure » de VISAGES (la breloque dorée de la manche : « retire les dorures de la manche »)
    n_d, lbl_d, st_d, _ = cv2.connectedComponentsWithStats(dore, 8)
    anneau = cv2.dilate(dore, np.ones((13, 13), np.uint8)) & (1 - cv2.dilate(dore, np.ones((3, 3), np.uint8)))
    ann_lbl = cv2.dilate(lbl_d.astype(np.float32), np.ones((13, 13), np.uint8)).astype(np.int32) * anneau
    blanc = ((lab[..., 0] > 205) & (lab[..., 2] - 128 < 18)).astype(np.float64)
    part_blanc = np.bincount(ann_lbl.ravel(), weights=blanc.ravel(), minlength=n_d) / (np.bincount(ann_lbl.ravel(), minlength=n_d) + 1e-6)
    sur_blanc = part_blanc > .5
    sur_blanc[0] = False
    print(f'  dorures foncées : {int(sur_blanc.sum())} morceau(x) sur tissu blanc écarté(s)')
    dore = dore * (~sur_blanc)[lbl_d].astype(np.uint8)
    for r in v.get('sans_dorure', ()):
        dore &= 1 - rect(r)
    if v.get('galons'):
        # les galons beige doré de la veste (relevé le 2026-12-10 sur Xingqiu R4 : « les dorures de la veste pareil que
        # la cape à mettre en valeur ») : revers, col, ourlet, volutes ; un beige terne (b* de 7 à 27, a* presque autant),
        # sous le seuil ; à peine lissé, b* > 6, a* de −2 à 1,1 b* + 1, clarté 140 à 215 ; des bandes (ce qui part à une ouverture de
        # 2 `galons` + 1 px n'en est pas), au moins 40 px ; ajoutés après l'écart des morceaux sur tissu blanc (les revers bordent la
        # chemise blanche)
        lab0 = cv2.cvtColor(cv2.GaussianBlur(f, (0, 0), .7), cv2.COLOR_BGR2LAB).astype(np.float32)
        L0, a0, b0 = lab0[..., 0], lab0[..., 1] - 128, lab0[..., 2] - 128
        gal = ((b0 > 6) & (a0 > -2) & (a0 < 1.1 * b0 + 1) & (L0 > 140) & (L0 < 215) & (perso > 0)).astype(np.uint8)
        # (et l'or pâle des fines ramures de l'épaule : clarté 215 à 252, b* 8 à 22, a* de −9 à 4 ; moins jaune que
        # la crème de la cape, à 28 et plus)
        gal |= ((b0 > 8) & (b0 < 22) & (a0 > -9) & (a0 < 4) & (L0 >= 215) & (L0 < 252) & (perso > 0)).astype(np.uint8)
        gal &= (cv2.dilate(sans_texture, np.ones((7, 7), np.uint8)) == 0).astype(np.uint8)
        gal &= (cv2.dilate((vis > .3).astype(np.uint8), np.ones((9, 9), np.uint8)) == 0).astype(np.uint8)
        gal &= (cv2.dilate(brillance, np.ones((5, 5), np.uint8)) == 0).astype(np.uint8) & (cv2.dilate(scintille, np.ones((9, 9), np.uint8)) == 0).astype(np.uint8)
        for r in v.get('sans_dorure', ()):
            gal &= 1 - rect(r)
        gal = cv2.morphologyEx(gal, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        # (épaisseur locale, pas par morceau : les revers touchent les grandes zones beiges et passaient pour des plaques)
        k_g = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * v['galons'] + 1,) * 2)
        gal &= 1 - cv2.dilate(cv2.morphologyEx(gal, cv2.MORPH_OPEN, k_g), np.ones((3, 3), np.uint8))
        gal = am.composantes(gal, lambda st: st[4] >= 40)
        print(f"  galons : {int((gal & (1 - dore)).sum())} px ajoutés")
        dore = dore | gal
        # rien sur les calques « Sans texture » (la garde beige de l'épée prenait l'or)
        dore &= (cv2.dilate(sans_texture, np.ones((7, 7), np.uint8)) == 0).astype(np.uint8)
    if v.get('bijou_or') and brillance.any():
        # l'or du calque « Brillance » (le bijou du torse de Xingqiu R4, relevé le 2026-12-10 : « le shiny de son bijou
        # doit être doré comme les dorures ») : rempli comme elles, à sa couleur, plutôt que dans la brillance du décor
        lab_bj = cv2.cvtColor(cv2.GaussianBlur(f, (0, 0), .8), cv2.COLOR_BGR2LAB).astype(np.float32)
        bijou = ((lab_bj[..., 2] - 128 > 12) & (lab_bj[..., 0] > 110) & (brillance > 0)).astype(np.uint8)
        bijou = am.composantes(cv2.morphologyEx(bijou, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)), lambda st: st[4] >= 20)
        print(f"  bijou : {int(bijou.sum())} px d'or du calque Brillance")
        dore = dore | bijou
    # mais pas les icônes imprimées dans le texte (l'épée croisée de « dégâts physiques », dorée : « l'icône épée du
    # texte ne doit pas avoir d'effet ») : un morceau doré presque entier dans une ligne de texte
    # (une icône est un aplat épais : ce qui reste du doré rongé de 9 px dans une ligne de texte, sans sortir de la
    # ligne ; la corde fine qui la rattachait à la cape ne la sauve plus)
    epais = cv2.erode(dore, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    n_e, lbl_e, st_e, _ = cv2.connectedComponentsWithStats(epais, 8)
    dans_e = np.bincount(lbl_e.ravel(), weights=lignes_tx.ravel().astype(np.float64), minlength=n_e)
    icone = (dans_e >= .9 * st_e[:, 4]) & (st_e[:, 4] >= 30)
    icone[0] = False
    icones = cv2.dilate(icone[lbl_e].astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    print(f"  dorures foncées : {int(icone.sum())} icône(s) du texte écartée(s)")
    dore = am.composantes(dore & (1 - icones), lambda st: st[4] >= 40)
    # des ornements, pas des plaques (relevé le 2026-12-10 sur Noëlle R3 : ses plaques d'armure dorées et sa cape kaki
    # se remplissaient en entier) : un morceau plus épais que 30 px (rayon inscrit au-dessus de 15 ; les dorures de
    # Xingqiu vont jusqu'à 13, les plaques de Noëlle de 16 à 23) n'en est pas
    n_d, lbl_d = cv2.connectedComponents(dore, connectivity=8)
    r_max = np.zeros(n_d, np.float32)
    np.maximum.at(r_max, lbl_d.ravel(), cv2.distanceTransform(dore, cv2.DIST_L2, 5).ravel())
    # (par carte, `dorure_max` de VISAGES : les nuages dorés de la cape de Xingqiu R4, « bien remplir les dorures de
    # l'intérieur de la cape », vont jusqu'à 40)
    fin = r_max <= v.get('dorure_max', 15)
    fin[0] = False
    print(f'  dorures foncées : {int((~fin[1:]).sum())} plaque(s) écartée(s)')
    dore = fin[lbl_d].astype(np.uint8)
    if v.get('dorure_zones'):
        # l'or clair en plaques d'une carte (Chongyun R3, 2026-12-11 : son bracelet et l'ornement de son tablier, un or
        # pâle sur du tissu blanc, que les règles ci-dessus écartaient ou ne prenaient qu'en morceaux : clarté jusqu'à
        # 235, b* de 11 à 27) : dans les rectangles `dorure_zones` de VISAGES, tout le jaune du personnage (b* > 9, pas
        # rouge), rempli comme les dorures, à sa couleur ; refermé (les reflets clairs, les traits), sous le texte aussi
        zo = np.zeros((H, W), np.uint8)
        for r in v['dorure_zones']:
            zo |= rect(r)
        or_z = ((lab[..., 2] - 128 > 9) & (lab[..., 1] - 128 < .9 * (lab[..., 2] - 128)) & (lab[..., 0] > 90) & (perso > 0)).astype(np.uint8) & zo
        or_z &= (cv2.dilate((vis > .3).astype(np.uint8), np.ones((9, 9), np.uint8)) == 0).astype(np.uint8)
        or_z = cv2.morphologyEx(or_z, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        or_z |= cv2.morphologyEx(or_z, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))) & lignes_tx & (perso > 0).astype(np.uint8) & zo
        or_z = cv2.morphologyEx(or_z, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        pale = np.zeros((H, W), np.uint8)
        for r in v.get('dorure_pale', ()):
            pale |= rect(r)
        if pale.any():
            # `dorure_pale` (rectangles ; le short de Chongyun, demandé le 2026-12-11 : « complète bien les dorures sur
            # les jambes ») : l'or y va jusqu'au bout de la pièce : son reflet crème (b* de 2 à 9, pas la peau, plus
            # rose, ni le blanc bleuté du manteau), de proche en proche depuis l'or ; sous les lignes de texte, refermé
            # d'un bord à l'autre (le texte est reposé par-dessus) ; les morceaux d'or pris dans une ligne de texte n'y
            # sont pas des icônes ; trous bouchés
            a_z, b_z = lab[..., 1] - 128, lab[..., 2] - 128
            creme = ((b_z > 1.5) & (a_z < 5) & (a_z > -6) & (lab[..., 0] > 150) & (perso > 0)).astype(np.uint8) & pale
            creme = cv2.morphologyEx(creme, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            n_c, lbl_c = cv2.connectedComponents(creme | (or_z & pale), 8)
            pris = np.zeros(n_c, bool)
            pris[np.unique(lbl_c[(or_z & pale) > 0])] = True
            pris[0] = False
            piece = pris[lbl_c].astype(np.uint8)
            # (de haut en bas : une ligne de texte fait une cinquantaine de px, encre et liseré blanc compris)
            piece |= cv2.morphologyEx(piece, cv2.MORPH_CLOSE, np.ones((91, 3), np.uint8)) & lignes_tx & (perso > 0).astype(np.uint8) & pale
            piece = cv2.morphologyEx(piece, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) & (perso > 0).astype(np.uint8) & pale
            fond_p = np.pad(1 - piece, 1, constant_values=1).astype(np.uint8)
            cv2.floodFill(fond_p, None, (0, 0), 2)
            piece |= (fond_p[1:-1, 1:-1] == 1).astype(np.uint8) & pale
            print(f"  or des zones (dorure_pale) : {int((piece & (1 - or_z)).sum())} px de plus, jusqu'au bout de la pièce")
            or_z = (or_z & (1 - icones) & (1 - pale)) | piece
        else:
            or_z = or_z & (1 - icones)
        or_z = am.composantes(or_z, lambda st: st[4] >= 150)
        print(f"  or des zones (dorure_zones) : {int((or_z & (1 - dore)).sum())} px ajoutés")
        dore = dore | or_z
    # le passepoil bleu ciel des bords du manteau (relevé le 2026-12-10 : « un trait bleu ciel coupé, il manque un peu
    # de remplissage ») : trop large pour un trait, rempli de texture comme les dorures, à sa couleur ; pas les cheveux
    ciel_p = ((lab[..., 2] - 128 < -22) & (lab[..., 0] > 140) & (perso > 0)).astype(np.uint8)
    if 'cheveux' in v:
        ciel_p &= 1 - rect(v['cheveux'])
    ciel_p &= (cv2.dilate((vis > .3).astype(np.uint8), np.ones((9, 9), np.uint8)) == 0).astype(np.uint8)
    ciel_p = am.composantes(cv2.morphologyEx(ciel_p, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)), lambda st: st[4] >= 60)
    # continu (relevé le 2026-12-10 : « le trait bleu n'est pas continu », le bord du manteau à droite de l'épaule) :
    # prolongé par hystérésis là où il s'assombrit (bleu, plus de 95 de clarté), mais fin (les aplats larges, ouverts
    # à 11 px, n'en sont pas : le livre, une manche), pas dans le livre
    faible = ((lab[..., 2] - 128 < -14) & (lab[..., 0] > 95) & (perso > 0)).astype(np.uint8)
    if 'cheveux' in v:
        faible &= 1 - rect(v['cheveux'])
    if 'livre' in v:
        lv = np.zeros((H, W), np.uint8)
        cv2.fillPoly(lv, [np.array(v['livre'], np.int32)], 1)
        faible &= 1 - cv2.dilate(lv, np.ones((15, 15), np.uint8))
    faible &= 1 - cv2.morphologyEx(faible, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    faible &= (cv2.dilate((vis > .3).astype(np.uint8), np.ones((9, 9), np.uint8)) == 0).astype(np.uint8)
    nb_f, lbl_f = cv2.connectedComponents(faible | ciel_p, connectivity=8)
    g_f = np.zeros(nb_f, bool)
    g_f[np.unique(lbl_f[ciel_p > 0])] = True
    g_f[0] = False
    ciel_p = am.composantes(cv2.morphologyEx(g_f[lbl_f].astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))), lambda st: st[4] >= 60)
    # fin, partout (relevé le 2026-12-10 : « les linearts à droite de sa veste ne sont pas précis » : il débordait sur
    # l'aplat bleu clair de la doublure) : ce qui reste large après une ouverture à 9 px n'en est pas
    ciel_p &= 1 - cv2.morphologyEx(ciel_p, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    ciel_p = am.composantes(ciel_p, lambda st: st[4] >= 60)
    if not v.get('passepoil', True):
        # (Chongyun R3, 2026-12-11 : tout son costume est bordé de bleu pâle, de teintes inégales ; le passepoil n'y
        # était pris qu'en tirets, qui coupaient aussi les traits le long de lui : pas de passepoil, ses bords restent
        # des traits)
        ciel_p = np.zeros_like(ciel_p)
    print(f'  passepoil bleu ciel : {int(ciel_p.sum())} px remplis ; dorures foncées : {int(dore.sum())} px')
    dore = dore | ciel_p
    if courbes is not None:
        # (2026-12-26 : « sans boule ») des ornements fins et lisses : ni plaque, ni miettes, ni bords rongés
        k_o = lambda d: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d))
        dore = (cv2.GaussianBlur(dore.astype(np.float32), (0, 0), 1.6) > .5).astype(np.uint8)
        gros_o = cv2.morphologyEx(dore, cv2.MORPH_OPEN, k_o(19))
        n_o, lbl_o, st_o, _ = cv2.connectedComponentsWithStats(dore, connectivity=8)
        part_g = np.bincount(lbl_o.ravel(), weights=gros_o.ravel().astype(np.float64), minlength=n_o) / np.maximum(st_o[:, 4], 1)
        # un ornement est surtout fin, et son bord est net (son périmètre n'est pas celui d'un nuage de miettes)
        bord_o = np.bincount(lbl_o.ravel(), weights=(dore & (1 - cv2.erode(dore, k_o(3)))).ravel().astype(np.float64), minlength=n_o)
        # (et d'un seul tenant : une broderie trouée, ou un filet de quelques px entre ses deux traits, reste au trait ;
        # remplie, elle se superposait à ses propres traits)
        trous_o = np.zeros(n_o)
        _, lbl_t, st_t, _ = cv2.connectedComponentsWithStats(1 - dore, connectivity=4)
        for i_t in range(2, len(st_t)):
            x_t, y_t, w_t, h_t, a_t = st_t[i_t]
            if a_t < 1500:
                yy_t = int(np.flatnonzero(lbl_t[:, x_t] == i_t)[0])
                trous_o[lbl_o[yy_t, max(x_t - 1, 0)]] += 1
        ok_o = (st_o[:, 4] >= 220) & (part_g < .35) & (bord_o < .42 * st_o[:, 4]) & (trous_o <= st_o[:, 4] / 2500)
        if v.get('dorure_garde'):
            # (une carte dont l'or a été regardé à la main : tout est gardé, sauf les miettes)
            ok_o = st_o[:, 4] >= 120
        ok_o[0] = False
        print(f'  dorures : {int(ok_o.sum())} ornement(s) gardé(s) sur {n_o - 1}')
        if CLE in AUTO or CLE.startswith('GCG01B-C003'):
            # (l'or trouvé par sa couleur seule prenait aussi la peau hâlée, le lin, le cuir, en éclats sur les traits :
            # rempli seulement là où une carte a été réglée à la main ; ailleurs l'ornement garde son trait et le tissu)
            ok_o[:] = False
        dore = ok_o[lbl_o].astype(np.uint8)
        lignes &= 1 - cv2.erode(dore, k_o(5))  # pas de trait dans un ornement rempli
        courbes = (courbes[0] * (1 - cv2.GaussianBlur(cv2.erode(dore, k_o(5)).astype(np.float32), (0, 0), .8)), lignes)
    # pas de trait le long du passepoil (ses deux bords passaient pour deux traits : doubles traits)
    lignes &= (cv2.dilate(ciel_p, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) == 0).astype(np.uint8)
    # pas de traits sur le plastron blanc (demandé le 2026-12-10 : « retire les linearts sur les lacets de son corset ») :
    # dans le rectangle `plastron` de VISAGES, les traits entourés de blanc (le blanc refermé à 21 px : les brandebourgs,
    # les plis du jabot) ; ceux du bord, entre le blanc et le galon doré, restent
    if 'plastron' in v:
        blanc_p = ((lab[..., 0] > 185) & (np.abs(lab[..., 1] - 128) < 14) & (np.abs(lab[..., 2] - 128) < 18)).astype(np.uint8)
        blanc_p = cv2.morphologyEx(blanc_p, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))) & rect(v['plastron'])
        print(f"  plastron : {int((lignes & blanc_p).sum())} px de traits retirés")
        lignes &= 1 - blanc_p
    if os.environ.get('LT_DEBUG'):  # (débogage : les masques intermédiaires, hors du dépôt)
        np.savez_compressed(os.environ['LT_DEBUG'], dore=dore, ciel_p=ciel_p, lignes_tx=lignes_tx, lignes=lignes)
    if courbes is None:  # (les courbes ne sont pas coupées : elles bordent l'ornement et rejoignent le contour)
        lignes &= (cv2.dilate(dore, np.ones((3, 3), np.uint8)) == 0).astype(np.uint8)
        lignes &= (cv2.dilate(trait_c, np.ones((3, 3), np.uint8)) == 0).astype(np.uint8)
    # rien dans un calque « Brillance… » (demandé le 2026-12-10 sur le nœud : « ne rend shiny que les dorures du nœud
    # et pas le reste »)
    lignes &= (cv2.dilate(brillance, np.ones((5, 5), np.uint8)) == 0).astype(np.uint8)
    axe = am.amincit(lignes) if courbes is None else lignes
    L = lab[..., 0]
    k9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    encre = (cv2.morphologyEx(L, cv2.MORPH_CLOSE, k9) - L > 16).astype(np.uint8)  # trait sombre
    if plis is not None:  # trait clair (les plis)
        encre |= ((L - cv2.morphologyEx(L, cv2.MORPH_OPEN, k9) > 16) & (cv2.dilate(plis, np.ones((5, 5), np.uint8)) > 0)).astype(np.uint8)
    larg = 2 * cv2.distanceTransform(encre, cv2.DIST_L2, 5)
    a = axe.astype(np.float32)
    larg = cv2.GaussianBlur(larg * a, (0, 0), 3) / (cv2.GaussianBlur(a, (0, 0), 3) + 1e-6)  # lissée le long du trait
    r = np.clip(.55 * larg + .6, 1, 3)
    # s'affine en pointe vers ses bouts libres (pas là où il rejoint le contour)
    voisins = cv2.filter2D(a, -1, np.ones((3, 3), np.float32)) - a
    bouts = ((axe > 0) & (voisins <= 1) & (cv2.dilate(trait_c, np.ones((13, 13), np.uint8)) == 0)).astype(np.uint8)
    d_bout = cv2.distanceTransform(1 - bouts, cv2.DIST_L2, 5)
    r = r * np.clip(.3 + .7 * d_bout / 18, .3, 1)
    # les amas : plus fins et plus discrets là où les traits sont serrés, et dans un calque « Brillance… »
    dens = cv2.GaussianBlur(a, (0, 0), 10)  # ~0,04 pour un trait seul
    calme = np.clip(.08 / (dens + 1e-6), .6, 1)
    if brillance.any():
        calme = calme * (1 - .3 * cv2.GaussianBlur(brillance.astype(np.float32), (0, 0), 3))
    r = r * (.7 + .3 * calme)
    print(f"  traits intérieurs : largeur imprimée médiane {np.median(larg[axe > 0]):.1f} px, {int(bouts.sum())} pointes, amas calmés sur {(calme[axe > 0] < .8).mean():.0%} de leur longueur")

    # la couleur de ce que borde chaque trait : l'illustration autour, hors des traits
    tous = cv2.dilate(np.maximum(trait_c, lignes), np.ones((7, 7), np.uint8))
    w = ((perso > 0) & (tous == 0)).astype(np.float32) * libre
    def autour(s):
        return cv2.GaussianBlur(f.astype(np.float32) * w[..., None], (0, 0), s) / (cv2.GaussianBlur(w, (0, 0), s)[..., None] + 1e-4)
    pres_w = np.clip(cv2.GaussianBlur(w, (0, 0), 6) * 4, 0, 1)[..., None]
    zone = cv2.cvtColor(np.clip(autour(6) * pres_w + autour(16) * (1 - pres_w), 0, 255).astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
    # une couleur par trait intérieur : la médiane le long de son axe (les très longs : lissée le long de l'axe)
    lab_axe = zone.copy()
    n, lbl = cv2.connectedComponents(axe, connectivity=8)
    lisse = cv2.GaussianBlur(zone * a[..., None], (0, 0), 14) / (cv2.GaussianBlur(a, (0, 0), 14)[..., None] + 1e-6)
    ys, xs = np.nonzero(axe)
    ordre = np.argsort(lbl[ys, xs], kind='stable')
    ys, xs = ys[ordre], xs[ordre]
    for g in np.split(np.arange(len(ys)), np.flatnonzero(np.diff(lbl[ys, xs])) + 1):
        gy, gx = ys[g], xs[g]
        lab_axe[gy, gx] = np.median(zone[gy, gx], 0) if len(g) < 1500 else lisse[gy, gx]
    # le contour : sa couleur lissée le long du tracé
    bc = (bande_c > .3).astype(np.float32)
    lab_ct = cv2.GaussianBlur(zone * bc[..., None], (0, 0), 10) / (cv2.GaussianBlur(bc, (0, 0), 10)[..., None] + 1e-6)

    # chaque pixel prend le rayon, le calme et la couleur du point d'axe le plus proche
    d, idx = cv2.distanceTransformWithLabels(1 - axe, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    sur_axe = axe > 0
    table = np.zeros(idx.max() + 1, np.int64)
    table[idx[sur_axe]] = np.flatnonzero(sur_axe.ravel())
    plus_proche = table[idx]
    r_at = r.ravel()[plus_proche]
    bande_i = (np.clip(r_at - d + .5, 0, 1) if courbes is None else courbes[0] * (1 - garde)) * libre
    if courbes is not None:
        bande_i = bande_i * (1 - np.clip(bande_c * 1.2, 0, 1)) * (1 - .5 * cv2.GaussianBlur(dore.astype(np.float32), (0, 0), .8))
    lab_i = lab_axe.reshape(-1, 3)[plus_proche]
    calme_at = calme.ravel()[plus_proche]

    creux_i = np.clip(LINEART_CREUX + .3 * (1 - r_at / 3), LINEART_CREUX, .85)  # un trait fin : la texture moins creusée
    lt_i = np.maximum(tex, creux_i) * bande_i * calme_at
    lt_c = np.maximum(tex, LINEART_CREUX) * bande_c * libre
    # le contour de l'épée : vert fluo comme la lame (relevé le 2026-12-10 : « tout le contour de l'épée doit être vert
    # fluo, l'intérieur comme avant » ; à la couleur de la lame éclaircie, il ne se détachait pas du vert pâle) : la
    # teinte médiane de la lame, très claire et saturée, sur toute la bande du contour qui la longe
    epee = cv2.GaussianBlur(cv2.dilate(scintille, np.ones((9, 9), np.uint8)).astype(np.float32), (0, 0), 1.5) if scintille.any() else np.zeros((H, W), np.float32)
    if scintille.any():
        lab_lame = np.median(lab[scintille > 0], 0)
        fluo = np.array([v.get('clarte_lame', 215), 128 + (lab_lame[1] - 128) * 3, 128 + (lab_lame[2] - 128) * 3], np.float32)
        # le contour de la lame : le tracé « Personnage » de l'utilisateur (demandé le 2026-12-10 : « utilise mon contour
        # que j'ai tracé dans les calques pour le tour de l'épée » ; le calque « Scintille », ajusté à la main sur la
        # lame, ne la suivait pas au pixel), seulement là où la bande du tracé est sur la lame elle-même (le calque
        # « Scintille », élargi jusqu'au tracé) ; là où la lame passe derrière le personnage, son contour (la manchette,
        # le manteau) l'emporte, à sa couleur (demandé le 2026-12-10 : « on prend le contour de la manchette en
        # priorité ») ; presque plein, pas contre le pommeau
        sur_lame = cv2.GaussianBlur(cv2.dilate(scintille, np.ones((3, 3), np.uint8)).astype(np.float32), (0, 0), 1)
        # (plus large, par carte : `contour_lame` px de VISAGES, au lieu de 5 ; relevé le 2026-12-10 sur Xingqiu R4 :
        # « il faut augmenter le contour de la lame de l'épée + shiny »)
        k_l = v.get('contour_lame', 5)
        bande_cl = cv2.GaussianBlur(cv2.dilate(trait_c, np.ones((k_l, k_l), np.uint8)).astype(np.float32), (0, 0), 1.5) if k_l != 5 else bande_c
        sur_lame = cv2.GaussianBlur(cv2.dilate(scintille, np.ones((k_l, k_l), np.uint8)).astype(np.float32), (0, 0), 1) if k_l != 5 else sur_lame
        # (pas contre la garde ni le pommeau ; la lame elle-même peut être « Sans texture », comme sur Xingqiu R4)
        # (le calque « Sans texture » déborde du personnage : hors de lui, il ne compte pas, sinon il rognait le bord)
        bande_s = bande_cl * sur_lame * (cv2.dilate(sans_texture & (perso > 0) & (1 - scintille), np.ones((7, 7), np.uint8)) == 0)
        if k_l != 5:  # (élargi vers l'intérieur : dehors, 2 px au plus, pas de halo sur le fond)
            bande_s = bande_s * cv2.GaussianBlur(cv2.dilate(perso.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32), (0, 0), .8)
        # en ligne droite (relevé le 2026-12-10 : « le contour de l'épée doit rester en ligne droite, là il remonte sur
        # la manche ») : là où la lame passe sous la manche, le tracé tourne pour suivre la manche ; le vert ne garde que
        # ce qui suit le sens de la lame (à 20° près, tenseur de structure du tracé), sauf dans sa moitié haute (les pans
        # de la pointe et l'épaulement sont en biais)
        ys, xs = np.nonzero(scintille)
        pts = np.stack([xs, ys], 1).astype(np.float32)
        moy, vecs = cv2.PCACompute(pts, mean=None)
        ax = vecs[0] if vecs[0][1] < 0 else -vecs[0]  # vers la pointe (le haut)
        bc = (bande_c > .3).astype(np.float32)
        gx, gy = cv2.Sobel(cv2.GaussianBlur(bc, (0, 0), 2), cv2.CV_32F, 1, 0), cv2.Sobel(cv2.GaussianBlur(bc, (0, 0), 2), cv2.CV_32F, 0, 1)
        jxx, jyy, jxy = (cv2.GaussianBlur(m, (0, 0), 3) for m in (gx * gx, gy * gy, gx * gy))
        ang_t = .5 * np.arctan2(2 * jxy, jxx - jyy) + np.pi / 2  # le sens du tracé (perpendiculaire au gradient)
        ecart = np.abs(((ang_t - np.arctan2(ax[1], ax[0])) + np.pi / 2) % np.pi - np.pi / 2)
        yy2, xx2 = np.mgrid[0:H, 0:W].astype(np.float32)
        le_long = (xx2 - moy[0, 0]) * ax[0] + (yy2 - moy[0, 1]) * ax[1]
        proj = (xs - moy[0, 0]) * ax[0] + (ys - moy[0, 1]) * ax[1]
        # (seulement dans la moitié basse, où passe la manche : l'épaulement du bord droit, plus haut, est en biais et
        # restait terne, relevé le 2026-12-10 : « le coin plus sombre de l'épée […] flashy sur tout son contour »)
        pointe = le_long > proj.max() - .5 * (proj.max() - proj.min())
        droit = ((ecart < np.radians(20)) | pointe).astype(np.uint8)
        droit = cv2.GaussianBlur(cv2.morphologyEx(droit, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(np.float32), (0, 0), 1)
        bande_s = bande_s * droit
        sur_lame = sur_lame * np.maximum(droit, 1 - bc)  # là où le vert est retiré, le contour de la manche reste
        print(f'  épée : contour sur le tracé {int((bande_s > .5).sum())} px')
        lt_c = lt_c * (1 - sur_lame)
        lt_c = np.maximum(lt_c, np.maximum(tex, v.get('eclat_lame', .85)) * bande_s)
    # les dorures foncées, pleines, de texture brillante
    or_d = cv2.GaussianBlur(dore.astype(np.float32), (0, 0), .8)
    autres = imprime_dessus()
    lt_or = np.maximum(tex, LINEART_CREUX) * or_d * np.clip(1 - autres * 2, 0, 1)
    lab_or = cv2.cvtColor(np.clip(cv2.GaussianBlur(f.astype(np.float32) * dore[..., None], (0, 0), 3) / (cv2.GaussianBlur(dore.astype(np.float32), (0, 0), 3)[..., None] + 1e-4), 0, 255).astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
    lt = np.maximum.reduce([lt_i, lt_c, lt_or])
    tot = lt_i + lt_c + lt_or + 1e-4
    lab_l = (lab_i * lt_i[..., None] + lab_ct * lt_c[..., None] + lab_or * lt_or[..., None]) / tot[..., None]
    # éclaircie et ravivée pour briller ; la teinte reste
    lab_l[..., 0] = np.clip(80 + .6 * lab_l[..., 0], 0, 235)
    lab_l[..., 1:] = 128 + (lab_l[..., 1:] - 128) * 1.4
    if scintille.any():  # le contour de l'épée, vert fluo
        e = (np.clip(bande_s * 3, 0, 1) * (lt_c >= lt_i) * (lt_c >= lt_or))[..., None]
        lab_l = lab_l * (1 - e) + fluo * e
    couleur = cv2.cvtColor(np.clip(lab_l, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
    bande = np.maximum.reduce([bande_c, bande_i, or_d] + ([bande_s] if scintille.any() else []))
    return lt, couleur, bande, ct * (1 - bande), tr * garde * (1 - bande_i)


def lineart_pose(f, ct, tr, perso, vis, lam, libre, cc, **kw):
    """Le lineart par la texture pour amazing.py et amazing_r3.py (Noëlle R4 et R3) : le contour (avec le lineart
    texturé), les traits tracés qui restent, la couleur du lineart (cc, celle du trait imprimé, prise par la couleur de
    ce qu'il borde sous sa bande) et la bande, à retirer de la gravure et du foil dessous."""
    lt, couleur_lt, bande_l, ct, tr = lineart_texture(f, ct, tr, perso, vis, lam, libre, **kw)
    cc = (couleur_lt * bande_l[..., None] + cc * (1 - bande_l[..., None])).astype(np.uint8)
    return np.maximum(ct, lt), tr, cc, bande_l


def _trait(d):
    return np.clip((np.cos(2 * np.pi * d) - .5) / .5 * 1.6, 0, 1)


def _pavage(pas, angle, etire, rng):
    """Les cellules d'un pavage de Voronoï d'environ `pas` px, allongées `etire` fois dans le sens `angle` : un pavage
    ordinaire dans un repère tourné et comprimé, où chaque pixel de la carte lit sa cellule."""
    c, s_ = np.cos(angle), np.sin(angle)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    u = (xx * c + yy * s_) / etire
    v = -xx * s_ + yy * c
    u -= u.min()
    v -= v.min()
    wu, hv = int(u.max()) + 2, int(v.max()) + 2
    gx, gy = np.meshgrid(np.arange(pas / 2, wu, pas), np.arange(pas / 2, hv, pas))
    gx = np.clip(gx + rng.uniform(-.45, .45, gx.shape) * pas, 0, wu - 1).astype(np.int32)
    gy = np.clip(gy + rng.uniform(-.45, .45, gy.shape) * pas, 0, hv - 1).astype(np.int32)
    graines = np.ones((hv, wu), np.uint8)
    graines[gy, gx] = 0
    lbl = cv2.distanceTransformWithLabels(graines, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)[1]
    return lbl[v.astype(np.int32), u.astype(np.int32)]


def motif_element(style, lam, centre, axe, rng):
    """Le motif gravé du fond libre, au thème de l'élément, organisé d'après la carte (`centre` : le milieu du
    personnage ; `axe` : le sens des formes de son décor). Comme sur les vraies cartes (gravures relevées sur les
    scans : labyrinthe de petits morceaux, losanges concentriques, colonnes de chevrons, arcs), des secteurs rayés
    chacun dans un sens, qui s'allument tour à tour. Rend (u, secteur) : les traits sont les lignes de niveau de u,
    tous les `lam` px ; u est continu dans un secteur.
      glace    des éclats de givre : des cellules allongées dans le sens du décor, rayées chacune dans un sens
      cristal  des losanges concentriques, un sur deux rayé droit (le pavage relevé sur Xiangling et Diona R3)
      foudre   des colonnes en zigzag qui tombent d'un point au-dessus de la carte, rayées en chevrons
      feu      des langues qui montent d'un point sous la carte, en ondulant, rayées en pointe vers le haut
      feuille  des tiges qui montent, portant des feuilles aux nervures en V
      eau      des ondes : des anneaux autour de quelques centres, rayés en spirale dans un sens puis dans l'autre
      vent     un tourbillon : les bras d'une spirale autour du personnage, coupés en rafales"""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    tri = lambda t: 2 * np.abs(t - np.floor(t + .5))
    ech = float(rng.uniform(.9, 1.2))
    if style == 'cristal':
        cote = 132.0 * ech
        X, Y = xx - centre[0], yy - centre[1]
        ca, sa = np.cos(axe), np.sin(axe)            # le pavage tourné dans le sens du décor
        X, Y = X * ca + Y * sa, -X * sa + Y * ca
        p_, q_ = (X + Y) / np.sqrt(2), (-X + Y) / np.sqrt(2)
        i, j = np.floor(p_ / cote), np.floor(q_ / cote)
        lp, lq = p_ - (i + .5) * cote, q_ - (j + .5) * cote
        plein = ((i + j) % 2) != 0
        droit = np.where((i % 2) != 0, X, Y)
        u = np.where(plein, droit, np.maximum(np.abs(lp), np.abs(lq)))
        return u.astype(np.float32), (i * 1000 + j).astype(np.int32)
    if style in ('foudre', 'feu', 'feuille'):
        haut = style == 'foudre'
        # les colonnes tombent (foudre) ou montent (feu, feuilles) dans le sens du décor et de la pose du personnage,
        # à 40° au plus de la verticale : leur point de fuite est de ce côté, hors de la carte
        dx_, dy_ = np.cos(axe), np.sin(axe)
        if dy_ < 0:
            dx_, dy_ = -dx_, -dy_
        pente = float(np.clip(np.arctan2(dx_, dy_), -np.radians(40), np.radians(40)))
        mx = float(np.clip(.5 * W + .5 * (centre[0] - .5 * W) + rng.uniform(-.2, .2) * W, .15 * W, .85 * W))
        loin = (1.0 if haut else 1.05) * H * (-1 if haut else 1)
        vx, vy = mx + np.sin(pente) * loin, .5 * H + np.cos(pente) * loin
        X, Y = xx - vx, yy - vy
        r = np.hypot(X, Y)
        phi = np.arctan2(X, Y)
        phi = np.arctan2(np.sin(phi - np.arctan2(mx - vx, .5 * H - vy)), np.cos(phi - np.arctan2(mx - vx, .5 * H - vy)))
        r0 = np.hypot(W / 2 - vx, H / 2 - vy)
        large = {'foudre': 92.0, 'feu': 74.0, 'feuille': 104.0}[style] * ech
        dphi = large / r0
        if style == 'foudre':
            phi2 = phi + 44.0 * (tri(r / 190.0) - .5) / r
        elif style == 'feu':
            phi2 = phi + 13.0 * np.sin(2 * np.pi * r / 330.0 + phi * 2 * np.pi / (3 * dphi)) / r
        else:
            phi2 = phi + 34.0 * np.sin(2 * np.pi * r / 700.0 + phi * 2 * np.pi / (5 * dphi)) / r
        col = np.floor(phi2 / dphi)
        t = (phi2 - (col + .5) * dphi) * r          # l'écart au milieu de la colonne, en px
        icol = (col - col.min()).astype(np.int32)
        if style == 'foudre':
            th = np.radians(24.0)                    # des chevrons : presque en travers de la colonne, penchés
            u = r * np.cos(th) + np.where(icol % 2 == 0, 1, -1) * t * np.sin(th)
            return u.astype(np.float32), icol
        if style == 'feu':
            th = np.radians(38.0)                    # en pointe vers le haut (r croît vers le haut)
            u = r * np.cos(th) + np.abs(t) * np.sin(th)
            return u.astype(np.float32), icol
        # feuilles : le long de la tige, des feuilles en amande ; dedans, des nervures en V ; dehors, des traits le
        # long de la tige
        lf = 250.0 * ech
        dec = rng.random(int(icol.max()) + 1).astype(np.float32)[icol]
        a = r / lf + dec
        ia, fa = np.floor(a), a - np.floor(a)
        dedans = np.abs(t) < .46 * large * np.sin(np.pi * fa) ** .7
        th = np.radians(42.0)
        u = np.where(dedans, r * np.cos(th) - np.abs(t) * np.sin(th), t)
        sect = icol * 4000 + (ia - ia.min()).astype(np.int32) * 2 + dedans
        return u.astype(np.float32), sect.astype(np.int32)
    if style == 'eau':
        pts = [(centre[0] + rng.uniform(-.1, .1) * W, min(centre[1] + rng.uniform(.25, .4) * H, .9 * H))]
        pts += [(rng.uniform(.0, .35) * W, rng.uniform(.1, .5) * H), (rng.uniform(.65, 1.) * W, rng.uniform(.15, .6) * H),
                (rng.uniform(.2, .8) * W, rng.uniform(-.1, .12) * H)]
        d = np.stack([np.hypot(xx - x, yy - y) for x, y in pts])
        k = np.argmin(d, 0)
        r = np.take_along_axis(d, k[None], 0)[0]
        px, py = np.float32([p_[0] for p_ in pts])[k], np.float32([p_[1] for p_ in pts])[k]
        phi = np.arctan2(yy - py, xx - px)
        bande_l = 7.0 * lam * ech
        b = np.floor(r / bande_l)
        rb = (b + .5) * bande_l
        # un anneau sur deux en cercles ; les autres rayés en spirale, dans un sens puis dans l'autre
        al = np.where(b % 2 == 0, 0.0, np.radians(34.0)).astype(np.float32)
        n = np.round(np.sin(al) * 2 * np.pi * rb / lam)
        u = r * np.cos(al) + np.where((b // 2 + k) % 2 == 0, 1, -1) * n * lam * phi / (2 * np.pi)
        return u.astype(np.float32), (k * 1000 + b).astype(np.int32)
    if style == 'vent':
        cx, cy = centre[0] + rng.uniform(-.08, .08) * W, centre[1] + rng.uniform(-.12, .02) * H
        X, Y = xx - cx, yy - cy
        r = np.maximum(np.hypot(X, Y), 1.0)
        phi = np.arctan2(Y, X) * (1 if rng.random() < .5 else -1)
        pas_s, nb = 1.1, 8
        norme = np.sqrt(1 + pas_s ** 2)
        a = (phi + pas_s * np.log(r / 40.0)) * nb / (2 * np.pi)
        bras = np.mod(np.floor(a), nb).astype(np.int32)
        delta = (a - np.floor(a) - .5) * 2 * np.pi / nb          # l'écart au milieu du bras (angle)
        raf = np.floor(np.log(r / 40.0) * 2.2 + bras * .37).astype(np.int32)   # les rafales : le bras coupé en tronçons
        r_mil = 40.0 * np.exp((raf + .5 - bras * .37) / 2.2)     # le rayon au milieu du tronçon
        le_long = delta * r / norme                              # traits le long de la spirale
        travers = (pas_s * delta - norme ** 2 * np.log(r / r_mil)) * r_mil / norme   # traits de la spirale croisée
        u = np.where((bras + raf) % 2 == 0, le_long, travers)
        return u.astype(np.float32), (bras * 100 + (raf - raf.min())).astype(np.int32)
    # glace (et par défaut) : des éclats
    sect = _pavage(62.0 * ech, axe, 2.6, rng).astype(np.int32)
    n = int(sect.max()) + 1
    ang = (axe + np.radians(rng.choice([-60, -30, 0, 0, 30, 60, 90], n)))[sect].astype(np.float32)
    u = -xx * np.sin(ang) + yy * np.cos(ang) + (rng.random(n).astype(np.float32) * lam)[sect]
    return u.astype(np.float32), sect


def gravure_decor(f, perso, decor, lam, style='glace', graine=None):
    """Le fond gravé d'une carte dont on n'a pas le scan (demandé le 2026-12-11 : « pour ce qui est des gravures, on
    veut pas des hexagones partout, mais une gravure qui fait sens avec le décor et la carte en général » ; à la place
    de la maille d'hexagones au motif de l'élément, `maille_glyphe`). Comme sur les vraies cartes (gravures relevées
    sur les scans : chaque face d'un cube, chaque cadre du décor est un secteur rayé dans son sens ; entre eux, un
    pavage) :
      les formes de l'illustration du fond (les grosses zones de l'outil des masques hors du personnage et du décor
      dessiné : une lune, un bâtiment, un nuage, un rocher) sont chacune un secteur : rayé le long de sa longueur s'il
      est allongé, en anneaux s'il est rond, sinon dans un sens à lui ;
      le reste du fond porte le motif de l'élément (`motif_element`), posé d'après la carte : autour du personnage,
      dans le sens de son décor, d'un tirage propre à la carte.
    Un filet sombre aux joints. Rend (lignes 0 à 1, le foil : un niveau par sens des lignes, comme am.foil)."""
    import zlib
    rng = np.random.default_rng(zlib.crc32(CLE.encode()) if graine is None else graine)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ys, xs = np.nonzero(perso)
    centre = (float(xs.mean()), float(ys.mean())) if len(xs) else (W / 2.0, H / 2.0)
    # le sens de la carte : celui des formes de son décor ; sans décor qui ait un sens, la pose du personnage
    axe = np.radians(60.0)
    if len(xs) > 5000:
        pts = np.stack([xs[::7], ys[::7]], 1).astype(np.float32)
        _, vecs, vals = cv2.PCACompute2(pts, mean=None)
        if vals[0, 0] > 1.25 * vals[1, 0]:
            axe = float(np.arctan2(vecs[0][1], vecs[0][0]))
    yd, xd = np.nonzero(decor)
    if len(xd) > 3000:
        # le sens des formes du décor : la moyenne de leurs grands axes, pondérée par leur taille et leur allongement
        n, lbl, st, _ = cv2.connectedComponentsWithStats((decor > 0).astype(np.uint8), 8)
        c2 = s2 = 0.0
        for i in range(1, n):
            if st[i][4] < 400:
                continue
            x0, y0, w, h = st[i][:4]
            yi, xi = np.nonzero(lbl[y0:y0 + h, x0:x0 + w] == i)
            _, vecs, vals = cv2.PCACompute2(np.stack([xi, yi], 1).astype(np.float32), mean=None)
            poids = st[i][4] * (1 - np.sqrt(vals[1, 0] / (vals[0, 0] + 1e-6)))
            a = np.arctan2(vecs[0][1], vecs[0][0])
            c2, s2 = c2 + poids * np.cos(2 * a), s2 + poids * np.sin(2 * a)
        if np.hypot(c2, s2) > 6000:
            axe = .5 * np.arctan2(s2, c2)
    print(f'  fond : sens de la carte {np.degrees(axe) % 180:.0f}°')
    u, sect = motif_element(style, lam, centre, axe, rng)
    base = int(sect.max()) + 1
    # les formes de l'illustration du fond
    zp = am.ROOT / 'tools' / '.cache' / 'zones' / f'{am.CARTE}({am.RARETE}).gros.png'
    nz = 0
    if zp.exists():
        zi = cv2.imread(str(zp))
        zones = zi[..., 2].astype(np.int32) + 256 * zi[..., 1].astype(np.int32)
        fond = (perso == 0) & (decor == 0)
        ids, compte = np.unique(zones[fond], return_counts=True)
        for z, c in zip(ids, compte):
            if not (4000 <= c <= .045 * H * W):
                continue
            m = (zones == z) & fond
            n, lbl, st, cen = cv2.connectedComponentsWithStats(m.astype(np.uint8), 8)
            for i in range(1, n):
                x0, y0, w, h, a = st[i]
                if a < 4000:
                    continue
                sl = (slice(y0, y0 + h), slice(x0, x0 + w))
                mi = lbl[sl] == i
                yi, xi = np.nonzero(mi)
                _, vecs, vals = cv2.PCACompute2(np.stack([xi, yi], 1).astype(np.float32), mean=None)
                allonge = np.sqrt(vals[0, 0] / (vals[1, 0] + 1e-6))
                rond_ = a / (np.pi * (max(w, h) / 2.0) ** 2) > .72 and min(w, h) / max(w, h) > .75
                if rond_:
                    ui = np.hypot(xx[sl] - cen[i][0], yy[sl] - cen[i][1])
                else:
                    if allonge > 1.9:
                        ang = np.arctan2(vecs[0][1], vecs[0][0])
                    else:
                        ang = np.radians(float(rng.choice([0, 30, 60, 90, 120, 150])))
                    ui = -xx[sl] * np.sin(ang) + yy[sl] * np.cos(ang) + rng.random() * lam
                u[sl] = np.where(mi, ui, u[sl])
                nz += 1
                sect[sl] = np.where(mi, base + nz, sect[sl])
    lignes = _trait(u / lam)
    # le sens des lignes (perpendiculaire à la pente de u), par pas de 15° : un niveau de foil par sens
    gy, gx = np.gradient(u)
    sens = (np.degrees(np.arctan2(gy, gx)) + 90) % 180
    niveau = ((np.round(sens / 15) * 15 + 30) % 180) / 180
    niveau = cv2.medianBlur((niveau * 255).astype(np.uint8), 5).astype(np.float32) / 255
    # un filet sombre aux joints des secteurs
    sf = sect.astype(np.float32)
    joint = cv2.morphologyEx(sf, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    lignes = np.where(joint, 0, lignes)
    print(f"  fond : gravure d'après le décor, motif « {style} », {nz} formes de l'illustration en secteurs, traits de {lam:.1f} px")
    return lignes.astype(np.float32), niveau.astype(np.float32)


def cristal_de_neige(lam, perso, anneau=150.0, haut=250.0):
    """Le fond en un grand cristal de neige (Chongyun R3 et R4, demandé le 2026-12-12 : « son fond hexagonal n'est pas
    terrible, trouve une texture convenable ? » ; à la place de la maille de flocons, `maille_flocons` : une maille
    serrée de petits hexagones, hachée par les arbres) : un seul cristal à six branches, grand comme la carte, posé
    derrière le personnage (son milieu, remonté de `haut` px : derrière ses épaules), une branche vers le haut. Entre
    deux branches, par anneaux de `anneau` px, tour à tour : des rameaux (des lignes parallèles à la branche voisine,
    qui se rejoignent en V sur la bissectrice, comme sur un cristal en étoile) et une plaque (des hexagones
    concentriques, comme ceux de Noëlle) ; chaque branche est une bande rayée dans sa longueur. Trois sens pour les
    rameaux et les branches, les trois autres pour les plaques : les anneaux s'allument tour à tour. Un filet sombre
    aux joints. Rend (lignes 0 à 1, le foil : un niveau par sens des lignes, comme am.foil)."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ys, xs = np.nonzero(perso)
    cx, cy = (float(xs.mean()), float(ys.mean()) - haut) if len(xs) else (W / 2.0, H / 2.0 - haut)
    r0, pas = np.pi / 2, np.pi / 3
    X, Y = xx - cx, yy - cy
    phi = np.arctan2(Y, X) - r0
    s = np.floor(phi / pas)                              # le secteur, entre la branche s et la branche s + 1
    t = phi - (s + .5) * pas                             # l'écart à sa bissectrice
    bis = r0 + (s + .5) * pas
    hexa = X * np.cos(bis) + Y * np.sin(bis)             # la distance au centre le long de la bissectrice
    an = np.floor(hexa / anneau).astype(np.int32)
    plaque = (an % 2) == 1
    # rameaux : près de la branche s, des lignes parallèles à la branche s + 1, et inversement
    a_par = np.where(t < 0, r0 + (s + 1) * pas, r0 + s * pas)
    ram = -X * np.sin(a_par) + Y * np.cos(a_par)
    # la branche la plus proche : une bande de 7 pas de gravure, rayée dans sa longueur
    a_br = np.where(t < 0, r0 + s * pas, r0 + (s + 1) * pas)
    br = -X * np.sin(a_br) + Y * np.cos(a_br)
    branche = np.abs(br) < 3.5 * lam
    u = np.where(branche, br, np.where(plaque, hexa, ram))
    sect = (np.mod(s, 6).astype(np.int32) * 1000 + an * 4 + ((t > 0) & ~plaque) * 2) * (1 - branche) + branche * (90000 + np.mod(np.round((a_br - r0) / pas), 6).astype(np.int32))
    lignes = _trait(u / lam)
    gy, gx = np.gradient(u)
    sens = (np.degrees(np.arctan2(gy, gx)) + 90) % 180
    niveau = ((np.round(sens / 15) * 15 + 30) % 180) / 180
    niveau = cv2.medianBlur((niveau * 255).astype(np.uint8), 5).astype(np.float32) / 255
    joint = cv2.morphologyEx(sect.astype(np.float32), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    print(f'  fond : un grand cristal de neige, centre ({cx:.0f}, {cy:.0f}), anneaux de {anneau:.0f} px, traits de {lam:.1f} px')
    return np.where(joint, 0, lignes).astype(np.float32), niveau.astype(np.float32)


def stalactites(lam, graine=None, pointe=.85):
    """Le fond en stalactites (Chongyun R3 et R4, demandé le 2026-12-12 : « sur chongyun essaye texture stalactites
    peut etre ? » ; son déchaînement fait tomber des lames de glace du ciel) : des pointes de glace qui pendent toutes du
    haut de la carte, sur trois rangs, du fond vers l'avant : les plus longues et les plus larges derrière (jusqu'au bas
    de la carte, rayées en travers), puis des moyennes (en chevrons serrés, à 30° de leur axe), puis les courtes de
    devant (en chevrons ouverts, à 60°) ; chaque rang cache celui de derrière. Les chevrons pointent vers le bas et
    leurs deux moitiés, rayées dans deux sens, ne s'allument pas ensemble : une arête au milieu de la pointe. Entre
    les pointes, des lignes verticales d'un seul tenant. Cinq sens en tout, à 30° l'un de l'autre : les rangs
    s'allument tour à tour. Un filet sombre au bord de chaque pointe et sur son arête. Tirage propre à la carte.
    Rend (lignes 0 à 1, le foil : un niveau par sens des lignes, comme am.foil)."""
    import zlib
    rng = np.random.default_rng(zlib.crc32(CLE.encode()) if graine is None else graine)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    u = xx.copy()
    sect = np.zeros((H, W), np.int32)
    n = 0
    for large, long_, beta, vide in (((130, 230), (1250, 2100), 0.0, (.2, 1.0)), ((110, 200), (700, 1300), 30.0, (.1, .8)),
                                     ((85, 165), (300, 720), 60.0, (.0, .6))):
        b = np.radians(beta)
        x = -rng.uniform(0, large[1])
        while x < W:
            w, L = rng.uniform(*large), rng.uniform(*long_)
            x0, x1, y1 = max(int(x), 0), min(int(x + w) + 1, W), min(int(L) + 1, H)
            if x1 > x0:
                sl = (slice(0, y1), slice(x0, x1))
                dx = xx[sl] - (x + w / 2)
                dedans = np.abs(dx) < .5 * w * (1 - np.clip(yy[sl] / L, 0, 1)) ** pointe
                if beta:
                    ui = np.abs(dx) * np.cos(b) + yy[sl] * np.sin(b) + rng.random() * lam
                else:
                    ui = yy[sl] + rng.random() * lam
                n += 1
                u[sl] = np.where(dedans, ui, u[sl])
                sect[sl] = np.where(dedans, n * 2 + ((dx > 0) & (beta > 0)), sect[sl])
            x += w + rng.uniform(*vide) * large[0]
    lignes = _trait(u / lam)
    gy, gx = np.gradient(u)
    sens = (np.degrees(np.arctan2(gy, gx)) + 90) % 180
    niveau = ((np.round(sens / 15) * 15 + 30) % 180) / 180
    niveau = cv2.medianBlur((niveau * 255).astype(np.uint8), 5).astype(np.float32) / 255
    joint = cv2.morphologyEx(sect.astype(np.float32), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    print(f'  fond : {n} stalactites sur trois rangs, traits de {lam:.1f} px')
    return np.where(joint, 0, lignes).astype(np.float32), niveau.astype(np.float32)


def gravure_gardee():
    """La gravure du fond relevée sur le scan de la carte à un passage d'avant, gardée sans perte dans le cache privé
    (tools/.cache/masques/<carte>(<r>).scan.gravure.png), pour une carte passée depuis aux calques (demandé le
    2026-12-11 : « ceux dont on avait déjà le motif de la gravure via scan, on adapte la gravure aux nouveaux
    calques »). Rend (gravure, où elle est relevée) ou None."""
    q = am.ROOT / 'tools' / '.cache' / 'masques' / f'{am.CARTE}({am.RARETE}).scan.gravure.png'
    if not q.exists():
        return None
    g = cv2.resize(cv2.imread(str(q), 0), (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255
    return g, cv2.GaussianBlur((g > .05).astype(np.float32), (0, 0), 6) > .3


def ciel_source(src):
    """Le ciel en chevrons et la période de la gravure de la carte `src` (sa clé de CARTES : une carte scannée), pour
    une carte sans scan (Xingqiu R4, 2026-12-10 : « base-toi sur la R3 pour les textures ») : les colonnes relevées sur
    sa face (chevrons), leurs trous comblés le long des rayons ; repère 1376 × 1920, le même pour toutes les cartes.
    Rend (lignes, sens, étiquettes, point de fuite) et la période (px) des traits de sa gravure."""
    global CLE
    garde = CLE, am.CARTE, am.RARETE
    try:
        CLE = src
        am.CARTE, am.RARETE = src.split('#')[0], CARTES[src]['r']
        f = am.face()
        dessin = calques_dessin()
        perso = dessin[0] if dessin is not None else (am.calque('perso') > .5).astype(np.uint8)
        autres = cv2.dilate(np.maximum.reduce([am.calque(k) for k in ('pv', 'nom', 'icones')]), np.ones((5, 5)))
        imprime = np.clip(np.maximum(cv2.dilate(am.calque('texte'), np.ones((5, 5))), autres) * 2, 0, 1)
        fond = (1 - cv2.dilate(perso, np.ones((25, 25), np.uint8))).astype(np.float32)
        if 'dos' in CARTES[src] or 'dos2' in CARTES[src]:
            cote = 'dos' if 'dos' in CARTES[src] else 'dos2'
            _, larged, serred, pd, bande = textures(cote, f, np.zeros((H, W), np.float32), fond, False)
            if cote == 'dos' and 'dos2' in CARTES[src]:
                _, serred, pd = deux_dos(f, fond, False, bande, larged, serred, pd)
            lam = periode_de(serred, fond * pd)
        _, _, serre, pf, _ = textures('face', f, imprime, fond, False)
        if 'dos' not in CARTES[src] and 'dos2' not in CARTES[src]:
            lam = periode_de(serre, fond * pf)
        lam_c = periode_de(serre, fond * pf)
        print(f'  textures de {src} : gravure de {lam:.1f} px, ciel de {lam_c:.1f} px')
        return chevrons(serre, pf * fond, lam_c, rayons=True), lam
    finally:
        CLE, am.CARTE, am.RARETE = garde


def mosaique_nette(g, lam, K=8, mini=260):
    """Le fond gravé en mosaïque de petits secteurs rayés, redessiné au propre (Chongyun R3, demandé le 2026-12-11 :
    « base-toi sur ce qu'on a fait sur Xingqiu et Noëlle ») : la gravure relevée sur le scan des R3 du booster 1 est un
    labyrinthe de petits morceaux d'une trentaine de px, rayés chacun dans un sens ; telle que relevée, sa force
    variait par plaques, ses lignes ondulaient et se cassaient aux joints, et son foil était un semis de miettes (les
    « taches » de Xingqiu et de Noëlle R3). Comme `chevrons` et `maille_nette` : le sens des lignes (tenseur de
    structure) rangé en K sens, chaque pixel au sens majoritaire autour de lui, les morceaux de moins de `mini` px
    rendus à leurs voisins ; dans chaque morceau, des lignes droites, au sens, au pas et à la phase ajustés sur le
    relevé, d'une épaisseur et d'une force égales ; le foil, un niveau par morceau d'après son sens. Rend (lignes,
    foil), sur toute la carte."""
    t = cv2.GaussianBlur(g.astype(np.float32), (0, 0), .8)
    gx, gy = cv2.Sobel(t, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(t, cv2.CV_32F, 0, 1, ksize=3)
    jxx, jyy, jxy = (cv2.GaussianBlur(a, (0, 0), 3.5) for a in (gx * gx, gy * gy, gx * gy))
    ligne = (np.degrees(.5 * np.arctan2(2 * jxy, jxx - jyy)) + 90) % 180  # le sens des lignes
    coh = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / (jxx + jyy + 1e-6)
    q = np.round(ligne / (180 / K)).astype(np.int32) % K
    votes = np.stack([cv2.GaussianBlur((q == k).astype(np.float32) * coh, (0, 0), 3.5) for k in range(K)], 2)
    lab = np.argmax(votes, 2).astype(np.int32)
    for _ in range(3):  # les miettes : au sens du voisinage, sans le leur
        for k in range(K):
            _, cc, st, _ = cv2.connectedComponentsWithStats((lab == k).astype(np.uint8), 4)
            petits = np.isin(cc, np.nonzero(st[:, 4] < mini)[0]) & (cc > 0)
            if petits.any():
                v = cv2.GaussianBlur(votes, (0, 0), 6)
                v[..., k] = -1
                lab = np.where(petits, np.argmax(v, 2), lab).astype(np.int32)
    # les morceaux (un numéro chacun), puis par morceau : sens, pas et phase ajustés sur le relevé
    piece = np.zeros((H, W), np.int32)
    n_p = 0
    for k in range(K):
        nb, cc = cv2.connectedComponents((lab == k).astype(np.uint8), connectivity=4)
        piece[cc > 0] = cc[cc > 0] + n_p
        n_p += nb - 1
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ordre = np.argsort(piece.ravel(), kind='stable')
    coupes = np.flatnonzero(np.diff(piece.ravel()[ordre])) + 1
    hp = (t - cv2.GaussianBlur(t, (0, 0), lam)).ravel()
    xr, yr, labr = xx.ravel(), yy.ravel(), lab.ravel()
    cosi = np.zeros(H * W, np.float32)
    niveau = np.zeros(H * W, np.float32)
    pas = lam * np.array([.92, .96, 1.0, 1.04, 1.08])
    ecarts = np.radians(np.arange(-10, 10.1, 2.5))
    for idx in np.split(ordre, coupes):
        x, y, v = xr[idx], yr[idx], hp[idx]
        a0 = np.radians(labr[idx[0]] * 180 / K)
        best = (-1., a0, lam, 0.)
        sel = slice(None, None, max(1, len(idx) // 1500))  # (un échantillon suffit pour l'ajustement)
        for da in ecarts:
            a = a0 + da
            d = -x[sel] * np.sin(a) + y[sel] * np.cos(a)
            ph = np.exp(-2j * np.pi * d[None] / pas[:, None]) @ v[sel]
            j = int(np.argmax(np.abs(ph)))
            if abs(ph[j]) > best[0]:
                best = (abs(ph[j]), a, pas[j], float(np.angle(ph[j])))
        _, a, p, phi = best
        cosi[idx] = np.cos(2 * np.pi * (-x * np.sin(a) + y * np.cos(a)) / p + phi)
        niveau[idx] = ((np.degrees(a) + 30) % 180) / 180
    cosi, niveau = cosi.reshape(H, W), niveau.reshape(H, W)
    lignes = np.clip((cosi - .5) / .5 * 1.6, 0, 1)  # un tiers de pas, bord adouci (comme les chevrons)
    # un filet sombre entre les morceaux : leurs lignes ne se touchent pas (des joints nets, comme la maille de Noëlle)
    joint = cv2.morphologyEx(piece.astype(np.float32), cv2.MORPH_GRADIENT, np.ones((2, 2), np.uint8)) > 0
    lignes = lignes * (1 - cv2.GaussianBlur(joint.astype(np.float32), (0, 0), .7))
    print(f'  fond : mosaïque redessinée au propre, {n_p} morceaux en {K} sens, lignes de {lam:.1f} px')
    return lignes.astype(np.float32), niveau


def comble_texture(tex, valide, zone, graine=5):
    """Remplit `zone` (là où `valide` manque) en y recopiant la texture voisine par morceaux (demandé le 2026-12-11 sur
    Chongyun R3 : pas les scans sur ce PC, « fais comme tu peux d'après les anciennes cartes ») : la gravure relevée
    sur le scan au premier passage s'arrêtait au bord de l'ancien personnage et à quelques px des branches ; chaque
    morceau du trou (composante coupée en cases de 64 px) reçoit la texture d'un décalage d'une vingtaine à 200 px
    choisi là où elle est valide sur presque tout le morceau (une translation : les traits gardent leur sens et leur
    pas ; pas de miroir), en plusieurs passes. Le motif du fond est un labyrinthe de traits : une couture ne s'y voit
    pas."""
    out, ok = tex.copy(), valide.astype(bool).copy()
    rng = np.random.default_rng(graine)
    cand = [(r * np.cos(a), r * np.sin(a)) for r in (24, 40, 64, 100, 150, 200) for a in np.linspace(0, 2 * np.pi, 24, endpoint=False)]
    for _ in range(8):
        reste = zone.astype(bool) & ~ok
        if not reste.any():
            break
        n, lbl = cv2.connectedComponents(reste.astype(np.uint8), connectivity=8)
        ys, xs = np.nonzero(reste)
        cle_ = lbl[ys, xs] * 100000 + (ys // 64) * 1000 + xs // 64
        ordre = np.argsort(cle_, kind='stable')
        ys, xs, cle_ = ys[ordre], xs[ordre], cle_[ordre]
        coupes = np.flatnonzero(np.diff(cle_)) + 1
        nouveau = ok.copy()
        for py, px in zip(np.split(ys, coupes), np.split(xs, coupes)):
            meilleur, sel = -1., None
            for i in rng.permutation(len(cand)):
                dx, dy = cand[i]
                sy, sx = np.round(py + dy).astype(int), np.round(px + dx).astype(int)
                dedans = (sy >= 0) & (sy < H) & (sx >= 0) & (sx < W)
                bon = np.zeros_like(dedans)
                bon[dedans] = ok[sy[dedans], sx[dedans]]
                s = bon.mean()
                if s > meilleur:
                    meilleur, sel = s, (sy, sx, bon)
                if s > .97:
                    break
            sy, sx, bon = sel
            out[py[bon], px[bon]] = tex[sy[bon], sx[bon]]
            nouveau[py[bon], px[bon]] = True
        ok = nouveau
    return out


def textures_du_scan():
    """Quand les scans de la carte ne sont pas sur ce PC (demandé le 2026-12-11, Chongyun R3) : la gravure du fond et
    celle du personnage telles que le premier passage les a relevées sur le scan, gardées sans perte dans le cache
    privé (tools/.cache/masques/<carte>(<r>).scan.gravure.png et .scan.gravure-perso.png, copiées des
    `.holo.gravure*.png` d'avant les calques dessinés). Rend (gravure du fond, où elle est relevée, texture du
    personnage rapportée à sa force locale, où elle est relevée) ou None (les scans sont là, ou rien de gardé)."""
    e = CARTES[CLE]
    if all((am.SCAN.parent / e[c][0]).exists() for c in ('face', 'dos', 'dos2') if c in e):
        return None
    d = am.ROOT / 'tools' / '.cache' / 'masques'
    p = [d / f'{am.CARTE}({am.RARETE}).scan.{n}.png' for n in ('gravure', 'gravure-perso')]
    if not all(q.exists() for q in p):
        return None
    lit = lambda q: cv2.resize(cv2.imread(str(q), 0), (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255
    g, gp = lit(p[0]), lit(p[1])
    # où chacune est relevée : la densité de ses traits (entre eux, le noir est de la texture aussi)
    val_g = cv2.GaussianBlur((g > .05).astype(np.float32), (0, 0), 6) > .3
    val_p = cv2.GaussianBlur((gp > .04).astype(np.float32), (0, 0), 6) > .3
    print(f'  scans absents : textures du premier passage (fond {val_g.mean():.0%} de la carte, personnage {val_p.mean():.0%})')
    return g, val_g, gp, val_p


def fais(carte, refaire):
    global CLE
    CLE = carte  # la clé de la table (« <carte>#3 » quand la R4 du même numéro y est aussi)
    am.CARTE, am.RARETE = carte.split('#')[0], CARTES[carte]['r']
    print(carte)
    f = am.face()
    dessin = calques_dessin()
    if dessin is not None:
        # les calques dessinés font foi : le personnage, le décor qui passe devant lui et celui de derrière (sans
        # gravure, ses formes brillent comme les cristaux de Noëlle) ; le contour est le tracé « Personnage » lui-même
        perso, dessus, dessous, brillance, sans_traits, sans_texture, scintille, texture_decor = dessin
        cont_d, grav_d, zones_d = traces_dessines()
        if cont_d.any() or grav_d.any() or zones_d.any():
            print(f"  traits tracés : contour {int((cont_d > .5).sum())} px, gravure {int((grav_d > .5).sum())} px, zones de gravure {int((zones_d > .5).sum())} px")
        scintille = scintille | (zones_d > .5).astype(np.uint8)
        lame_lt = scintille
        if 'lame' in VISAGES.get(CLE, {}):
            # la lame entière (relevé le 2026-12-10 sur Xingqiu R4 : sans calque « Scintille », seule la rainure est
            # gravée ; le contour de l'épée et son raccord sous l'épée d'eau suivaient ce calque) : la bande le long de
            # son axe, de sa demi-largeur, jusqu'à la garde, dans le personnage ou sous l'épée d'eau de devant
            g = VISAGES[CLE]['lame']
            yy_l, xx_l = np.mgrid[0:H, 0:W].astype(np.float32)
            dx_l, dy_l = xx_l - g['centre'][0], yy_l - g['centre'][1]
            ux_l, uy_l = g['axe']
            lame_g = ((dx_l * ux_l + dy_l * uy_l <= g['fin']) & (np.abs(-dx_l * uy_l + dy_l * ux_l) <= g['demi'])).astype(np.uint8)
            lame_lt = scintille | (lame_g & (perso | (dessus & texture_decor)))
        if scintille.any():
            # la lame jusqu'au tracé « Personnage » (relevé le 2026-12-10 : « il manque un peu de texture sur l'angle
            # droit de l'épée » : le calque « Scintille », ajusté à la main, s'arrêtait quelques px avant le tracé, qui
            # fait le contour vert ; entre les deux, ni texture ni contour) : élargi de 5 px, seulement vers le bord du
            # personnage (à moins de 10 px du tracé), pas sur le pommeau
            bord_p = cv2.distanceTransform(perso.astype(np.uint8), cv2.DIST_L2, 5) < 10
            ajout = cv2.dilate(scintille, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) & perso & bord_p.astype(np.uint8) & (1 - sans_texture)
            # (pas sur le bleu marine de la manche, où la lame passe dessous)
            lab_s = cv2.cvtColor(cv2.GaussianBlur(f, (0, 0), 1.2), cv2.COLOR_BGR2LAB).astype(np.float32)
            ajout &= (~((lab_s[..., 1] - 128 > -4) & (lab_s[..., 2] - 128 < -8))).astype(np.uint8)
            # et jusqu'à 10 px sur le vert de la lame (relevé le 2026-12-10 : « le coin plus sombre de l'épée » : le
            # calque coupait l'angle de l'épaulement droit, un coin de 8 px restait sans texture, le contour terne)
            ajout |= cv2.dilate(scintille, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))) & perso & bord_p.astype(np.uint8) & (1 - sans_texture) & (lab_s[..., 1] - 128 < -10).astype(np.uint8)
            print(f'  scintille : {int((ajout & (1 - scintille)).sum())} px ajoutés jusqu’au tracé')
            scintille = scintille | ajout
        decor = np.maximum(dessus, dessous)
        print(f'  calques dessinés : personnage {int(perso.sum())} px, décor devant {int(dessus.sum())} px, derrière {int(dessous.sum())} px, brillance {int(brillance.sum())} px')
    else:
        perso = (am.calque('perso') > .5).astype(np.uint8)
        perso = cv2.morphologyEx(perso, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        dessus = decor = texture_decor = np.zeros((H, W), np.uint8)
    autres = imprime_dessus()
    imprime = np.clip(np.maximum(cv2.dilate(am.calque('texte'), np.ones((5, 5))), autres) * 2, 0, 1)
    if dessin is not None and VISAGES.get(CLE, {}).get('sous_texte'):
        f = sans_texte(f, perso, dessus, dessous)
        imprime = np.clip(autres * 2, 0, 1)
    libre = 1 - imprime
    fond = (1 - cv2.dilate(perso, np.ones((25, 25), np.uint8))).astype(np.float32)

    src = CARTES[carte].get('depuis')
    du_scan = textures_du_scan() if src is None else None
    if du_scan is not None:
        # les scans ne sont pas là : la gravure relevée au premier passage, comblée là où elle manque (l'ancien
        # personnage, le pourtour des anciens traits) ; l'image de la carte tient lieu de scan recalé
        reg, a_dos = f, False
        g_s, val_g, gp_s, val_p = du_scan
        # le fond : seulement dans le cadre où le scan a été relevé (pas sur la marge de la carte)
        cols, rows = np.flatnonzero(val_g.mean(0) > .2), np.flatnonzero(val_g.mean(1) > .2)
        cadre_s = np.zeros((H, W), bool)
        cadre_s[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1] = True
        a_combler = cadre_s & (perso == 0) & (libre > .5) & ~val_g
        g_scan = comble_texture(g_s, val_g, a_combler)
        print(f'  fond : {int((a_combler & ~val_g).sum())} px comblés par la texture du scan voisine')
        # le personnage : sa texture du scan, comblée dans tout le calque, rapportée à sa force locale
        zone_p = cv2.dilate(perso, np.ones((9, 9), np.uint8)) > 0
        gp_c = comble_texture(gp_s, val_p, zone_p & ~val_p, graine=7)
        hp = cv2.GaussianBlur(gp_c, (0, 0), 1.0) - cv2.GaussianBlur(gp_c, (0, 0), 8)
        zt = hp / (np.sqrt(cv2.GaussianBlur(hp * hp, (0, 0), 15)) + 1e-3)
        # sa période : la médiane des pics du spectre de cases de 128 px bien couvertes (sur toute la carte, un pic
        # étroit à 4,75 px l'emportait ; les cases vont de 4,75 à 6,75 px selon la zone)
        n_c = 128
        fen = np.outer(np.hanning(n_c), np.hanning(n_c))
        r = np.hypot(np.fft.fftfreq(n_c)[:, None], np.fft.fftfreq(n_c)[None])
        per = np.arange(4.5, 9.01, .25)
        pics = []
        for y in range(0, H - n_c, 64):
            for x in range(0, W - n_c, 64):
                if val_g[y:y + n_c, x:x + n_c].mean() > .7:
                    t_c = g_s[y:y + n_c, x:x + n_c]
                    P = np.abs(np.fft.fft2((t_c - t_c.mean()) * fen)) ** 2
                    pics.append(per[int(np.argmax([P[(r >= 1 / (p + .25)) & (r < 1 / (p - .25))].mean() for p in per]))])
        lam = float(np.median(pics)) if pics else am.PERIODE
        lignes = np.clip(.45 + .4 * zt, 0, 1) ** 1.5 * libre
        print(f'  personnage : texture du scan sur {int(zone_p.sum())} px ({int((zone_p & ~val_p).sum())} comblés), traits de {lam:.1f} px')
    elif src is None:
        bande = None
        # un dos, debout ou couché (ou les deux) : la gravure du fond vient de lui
        a_dos = 'dos' in CARTES[carte] or 'dos2' in CARTES[carte]
        if 'dos' in CARTES[carte]:  # le dos d'abord : sa gravure est nette, sa période sûre
            regd, larged, serred, pd, bande = textures('dos', f, np.zeros((H, W), np.float32), fond, refaire)
            if 'dos2' in CARTES[carte]:
                larged, serred, pd = deux_dos(f, fond, refaire, bande, larged, serred, pd)
        elif a_dos:  # le dos couché seul
            regd, larged, serred, pd, bande = textures('dos2', f, np.zeros((H, W), np.float32), fond, refaire)
        reg, large, serre, pf, _ = textures('face', f, imprime, fond, refaire, bande)
        dans = cv2.GaussianBlur(perso.astype(np.float32), (0, 0), 6)
        tf = large * dans + serre * (1 - dans)  # le personnage : bande large ; le fond : bande serrée
        t, source = tf, np.zeros((H, W), np.float32)
        if a_dos:
            # seulement le personnage : sur le dos, sa gravure suit le dessin, comme sur la face (mesuré le 2026-12-08 sur
            # Keqing : même place à 3 px près), mais le nid d'abeilles du fond y est posé autrement (aucun recalage rigide
            # ne le ramène sur celui de la face) : le fond vient donc de la face seule
            for nom, zone, a, b in (('personnage', dans, large, larged),):
                m, corr = recale_dos(a, b, pf * zone, pd * zone)
                if m is None:
                    continue
                aff = lambda im: cv2.warpAffine(im, m, (W, H), flags=cv2.INTER_LINEAR)
                # le dos recalé là où il est sûr : il vient de la même zone de sa carte, et la face le confirme autour
                sur = np.clip(aff(pd * zone) * 2, 0, 1) * np.clip((corr - .08) / .12, 0, 1) * zone
                tz = aff(b)
                tz *= np.sqrt((a * a * sur).sum() / ((tz * tz * sur).sum() + 1e-9))
                t = tz * sur + t * (1 - sur)
                source = np.maximum(source, sur)
                print(f'  {nom} : dos repris sur {sur.sum() / zone.sum():.0%} ; corrélation face/dos {(corr * zone).sum() / zone.sum():.2f}')
        np.save(cache('texture2.npy'), t.astype(np.float16))

        # traits de gravure : la texture rapportée à sa force locale ; sa présence suit la force que la face montre
        force = np.sqrt(cv2.GaussianBlur(t * t, (0, 0), 15))
        zt = t / (force + 1e-3)
        force_f = np.sqrt(cv2.GaussianBlur(tf * tf, (0, 0), 25))
        def presence(zone):
            q = np.percentile(force_f[(zone > 0) & (pf > .5)], [20, 90])
            return np.clip((force_f - q[0] * .6) / (q[1] - q[0] * .6 + 1e-6), 0, 1) ** 1.2
        loin_traits = cv2.GaussianBlur(cv2.erode((pf > .5).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(np.float32), (0, 0), 3)
        loin_traits = np.maximum(loin_traits, cv2.GaussianBlur(source, (0, 0), 3) * (1 - imprime))  # le dos n'a pas le texte
        lignes = np.clip(.45 + .4 * zt, 0, 1) ** 1.5 * loin_traits * libre
        # la période de la gravure, dès ici : le décor texturé s'en sert avant le fond (2026-12-19, cartes relevées
        # d'office relues sur leurs scans ; le fond la recalcule de même plus bas)
        lam = periode_de(serred, fond * pd) if a_dos else periode_de(serre, fond * pf)
    else:
        # sans scan : l'image de la carte tient lieu de scan recalé ; ciel et période viennent de la carte `src`
        reg, a_dos = f, False
        if 'periode' in CARTES[carte]:
            lam = float(CARTES[carte]['periode'])  # (rien à relever sur la carte `src` : fond et tissu dessinés)
        else:
            (lignes_c, ang_c, cote_c, vp_c), lam = ciel_source(src)
    dans_perso = cv2.GaussianBlur(perso.astype(np.float32), (0, 0), 1.5)

    silhouette = perso
    vide = np.zeros((H, W), np.uint8)
    bloc = cv2.morphologyEx((am.calque('texte') > .3).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((81, 81), np.uint8))
    hors_bloc = 1 - cv2.GaussianBlur(cv2.dilate(bloc, np.ones((13, 13), np.uint8)).astype(np.float32), (0, 0), 2)
    sans_decor = 1 - cv2.GaussianBlur(decor.astype(np.float32), (0, 0), 1.5)
    # le décor texturé de devant tel qu'il est imprimé : son calque déborde de quelques px sur la lame (relevé le
    # 2026-12-10 : « pourquoi le lineart ne touche pas jusqu'à l'épée ») ; là où l'impression est encore la lame (pas le
    # bleu de l'eau : b* au-dessus de −6, près du calque Scintille), le contour et la brillance de la lame continuent
    td_devant = (dessus & texture_decor) if dessin is not None else vide
    pas_eau = vide
    if dessin is not None and td_devant.any() and lame_lt.any() and style_decor() == 'eau':
        lab_td = cv2.cvtColor(cv2.GaussianBlur(f, (0, 0), .7), cv2.COLOR_BGR2LAB).astype(np.float32)
        pas_eau = td_devant & (lab_td[..., 2] - 128 > -6).astype(np.uint8) & cv2.dilate(lame_lt, np.ones((15, 15), np.uint8))
        pas_eau = cv2.morphologyEx(pas_eau, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        print(f"  décor texturé de devant : {int(pas_eau.sum())} px de lame imprimée sous son calque")
        td_devant = td_devant & (1 - pas_eau)
    if dessin is not None:
        # le tracé « Personnage », sous le texte aussi (le texte est reposé par-dessus), pas sous le décor de devant
        sous_decor = cv2.GaussianBlur(cv2.dilate(dessus & (1 - texture_decor), np.ones((5, 5), np.uint8)).astype(np.float32), (0, 0), 3)
        # (sous un décor texturé, coupé net à son bord : l'épée verte collée à l'épée d'eau, demandé le 2026-12-10)
        # (le contour entre de 2 px sous l'eau : il la touche sans jour ; la texture de l'eau passe par-dessus)
        sous_decor = np.maximum(sous_decor, cv2.GaussianBlur(cv2.erode(td_devant, np.ones((5, 5), np.uint8)).astype(np.float32), (0, 0), .6))
        propre = CLE not in LINEART_GARDE
        ct = am.contour_dessine(lineart.bord_lisse(perso) if propre else perso) * (1 - sous_decor)
        if VISAGES.get(CLE, {}).get('contour_hors_bloc'):
            # (une carte relevée d'office : sous le texte, son détourage automatique est incertain ; pas de contour là)
            ct = ct * hors_bloc
        if cont_d.any():
            # le contour tracé à la main remplace celui trouvé tout près (6 px)
            pres_c = cv2.GaussianBlur(cv2.dilate((cont_d > .2).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))).astype(np.float32), (0, 0), 1.5)
            ct = np.maximum(ct * (1 - pres_c), cont_d)
        zone_tr = cv2.dilate(perso, np.ones((9, 9), np.uint8)) * (cv2.dilate(am.calque('texte'), np.ones((9, 9))) < .3) * (dessus == 0)
        zone_tr = zone_tr * (1 - filigrane()) * (1 - sans_traits)
        # (le bord du calque « Personnage » contre un décor texturé de devant n'est pas son contour : les traits de la
        # lame y vont jusqu'à l'épée d'eau, relevé le 2026-12-10 : « prolonge le trait vert jusqu'à la lame d'eau »)
        tr = vide if propre else sans_traits_au_bord(am.traits(f, reg, zone_tr.astype(np.uint8), ct, decor, vide.astype(np.float32), bloc_texte=None), perso | (dessus & texture_decor))
        tr = tr.astype(np.float32)
        if td_devant.any():
            # jusqu'à l'eau : la détection s'arrête à une dizaine de px du bord de sa zone ; près d'un décor texturé de
            # devant (16 px), l'encre imprimée (clarté < 95) reliée à un trait le prolonge jusqu'à lui, hors du contour
            L_tr = cv2.cvtColor(cv2.GaussianBlur(f, (0, 0), .6), cv2.COLOR_BGR2LAB)[..., 0]
            pres_eau = cv2.dilate(td_devant, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (33, 33))) & (1 - td_devant) & perso
            encre_e = ((L_tr < 95) & (pres_eau > 0) & (cv2.dilate((ct > .3).astype(np.uint8), np.ones((5, 5), np.uint8)) == 0)).astype(np.uint8)
            n_e, lbl_e = cv2.connectedComponents(encre_e | ((tr > .5) & (pres_eau > 0)).astype(np.uint8), connectivity=8)
            relie = np.unique(lbl_e[(tr > .5) & (pres_eau > 0)])
            ajout_tr = np.isin(lbl_e, relie[relie > 0]) & (encre_e > 0)
            print(f"  traits : {int((ajout_tr & (tr <= .5)).sum())} px prolongés jusqu'au décor texturé de devant")
            tr = np.maximum(tr, cv2.GaussianBlur(ajout_tr.astype(np.float32), (0, 0), .6))
        tr, claires = sans_doubles(f, tr, perso)
        courbes = None
        if propre:
            peau_l = cv2.erode(sans_texture.astype(np.uint8) & (1 - DECOR_PLUS[(am.CARTE, am.RARETE)]['cheveux']), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
            vis_l = np.zeros((H, W), np.uint8)
            if CLE in VISAGES:
                x0, y0, x1, y1 = VISAGES[CLE]['visage']
                vis_l[y0:y1, x0:x1] = 1
            if VISAGES.get(CLE, {}).get('peau_traits'):
                peau_l[:] = 0
            # pas de traits intérieurs sous le texte, comme sur Noëlle et Xingqiu : le bloc entier (lettres, liseré blanc,
            # interlignes), dont chaque ligne laissait des traits à l'horizontale ; le contour, lui, y passe
            encre_t = cv2.morphologyEx((am.calque('texte') > .3).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((67, 111), np.uint8))
            encre_t = cv2.dilate(encre_t, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))
            z_l = cv2.erode(perso, np.ones((5, 5), np.uint8)) & (dessus == 0).astype(np.uint8) & (1 - sans_traits).astype(np.uint8) & (1 - (peau_l & (1 - vis_l)))
            z_l &= (cv2.dilate((imprime_dessus() > .3).astype(np.uint8), np.ones((9, 9), np.uint8)) == 0).astype(np.uint8)
            cs, _ = lineart.traits(f, z_l, (ct > .3).astype(np.uint8), encre_t, amincit=am.amincit)
            courbes = lineart.dessine(cs, f, (H, W), (ct > .3).astype(np.uint8))
            print(f'  lineart propre : {len(cs)} courbes')
            tr = courbes[0].copy()
        # pas de lineart intérieur sur la peau (demandé le 2026-12-09 : « pas de lineart interne sur la peau, juste
        # l'externe ») : les morceaux des calques « Sans texture… » couleur peau (b* médian > 4 : les jambes de Xingqiu,
        # pas ses manchettes blanches), rognés de 4 px (le trait de l'ourlet du short reste)
        lab_f = cv2.cvtColor(cv2.GaussianBlur(f, (0, 0), 1.2), cv2.COLOR_BGR2LAB).astype(np.float32)
        # (pas les cheveux ; et pas sur une carte relevée d'office : sa « peau », relevée par sa couleur, peut prendre
        # un vêtement crème, qui garde ainsi ses traits)
        st_peau = sans_texture.astype(np.uint8) & (1 - DECOR_PLUS[(am.CARTE, am.RARETE)]['cheveux'])
        n_st, lbl_st = cv2.connectedComponents(st_peau, 8)
        peau_st = np.zeros((H, W), np.uint8)
        for i in range(1, n_st if not VISAGES.get(CLE, {}).get('peau_traits') else 1):
            m = lbl_st == i
            if np.median(lab_f[..., 2][m]) - 128 > 4:
                peau_st[m] = 1
        if peau_st.any():
            peau_st = cv2.erode(peau_st, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
            print(f'  peau : {int(((tr > .3) & (peau_st > 0)).sum())} px de traits retirés')
            tr = tr * (1 - cv2.GaussianBlur(peau_st.astype(np.float32), (0, 0), 1))
    vis = np.zeros((H, W), np.float32)
    if CLE in VISAGES:
        v = VISAGES[CLE]
        am.VISAGE = v['visage']
        vis = am.visage(f, perso)
        cou = np.zeros((H, W), np.float32)
        for r in v.get('peau', ()):
            cou = np.maximum(cou, peau_dans(f, perso, r))
        # une peau presque blanche, que sa couleur ne distingue pas du col ni du manteau (Chongyun R4, 2026-12-11) :
        # le visage (`visage_poly`) et d'autres morceaux de peau (`peau_poly`) donnés en polygones
        # (le visage garde ses traits, allégés ; la peau d'ailleurs n'en a pas, comme le cou)
        def poly_peau(poly_v):
            m_v = np.zeros((H, W), np.uint8)
            cv2.fillPoly(m_v, [np.array(poly_v, np.int32)], 1)
            return cv2.GaussianBlur((m_v & perso).astype(np.float32), (0, 0), 2)
        if 'visage_poly' in v:
            vis = np.maximum(vis, poly_peau(v['visage_poly']))
        for poly_v in v.get('peau_poly', ()):
            cou = np.maximum(cou, poly_peau(poly_v))
        vis = np.maximum(vis, cou)
        x0, y0, x1, y1 = v['sourcils']
        sourcils = np.zeros((H, W), np.float32)
        sourcils[y0:y1, x0:x1] = 1
        sourcils = cv2.GaussianBlur(sourcils, (0, 0), 4)
        # le visage : ses traits à 55 %, les sourcils à 25 % (demandé le 2026-12-09 : « diminue les linearts des
        # sourcils surtout »)
        tr = tr * (1 - .45 * np.maximum(vis, sourcils)) * (1 - .55 * sourcils)
        # pas de traits sur la peau du cou : le bord de son ombre passait pour un trait (relevé le 2026-12-09 : « line
        # interne du menton à retirer », sous la boucle d'oreille)
        tr = tr * (1 - np.clip(cv2.GaussianBlur(cv2.dilate((cou > .3).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(np.float32), (0, 0), 1.5), 0, 1))
        print(f'  visage : {int((vis > .5).sum())} px sans gravure, traits allégés')
        # le décor brille dans ses formes, comme les cristaux de Noëlle (sa force suit la clarté imprimée), et de même
        # les zones « Brillance » ; rien d'autre : plus aucune détection (demandé le 2026-12-09 : « si j'ai setup des
        # layers il faut annuler la détection automatique » ; les traits clairs détectés faisaient briller les yeux,
        # les doigts, le filigrane, le nuage, et doublaient les contours)
        _, ar_decor, orbes_d = am.cristaux(f, reg, decor=decor & DECOR_TRACE[(am.CARTE, am.RARETE)] & (1 - texture_decor))
        # le personnage passe devant le décor de derrière : la brillance de ce décor s'arrête au bord du personnage
        # (elle débordait d'un px, sur la bande du contour), celle du décor de devant passe sur lui
        hors_perso = (cv2.distanceTransform((1 - perso).astype(np.uint8), cv2.DIST_L2, 5) >= 1).astype(np.float32)
        # les bulles évidées (des anneaux) brillent à plein comme les bulles pleines (des orbes : ronds une fois remplies)
        anneaux = am.ronds(dessus) & DECOR_TRACE[(am.CARTE, am.RARETE)] & (1 - orbes_d) & (1 - texture_decor)
        if anneaux.any():
            ar_decor = np.maximum(ar_decor, cv2.GaussianBlur(anneaux.astype(np.float32), (0, 0), .7))
            orbes_d = orbes_d | anneaux
            print(f'  bulles évidées : {cv2.connectedComponents(anneaux, connectivity=8)[0] - 1} anneau(x), à plein')
        ar_decor = ar_decor * np.maximum(hors_perso, dessus)
        # les petites boules de neige brillent doucement (demandé le 2026-12-11 : « juste du shiny tranquilou »), et la
        # brillance de certains calques est atténuée (`decor_force` : les arbres de Chongyun, dont le contour ressort)
        boules_d = DECOR_PLUS.get((am.CARTE, am.RARETE), {}).get('boules')
        if boules_d is not None and boules_d.any():
            ar_decor = ar_decor * (1 - (1 - v['petits']['force']) * cv2.GaussianBlur(cv2.dilate(boules_d, np.ones((5, 5), np.uint8)).astype(np.float32), (0, 0), 1))
        for i_c, force_c in v.get('decor_force', {}).items():
            m_c = calque_seul(i_c) & (1 - calques_au_dessus(i_c))
            ar_decor = ar_decor * (1 - (1 - force_c) * cv2.GaussianBlur(m_c.astype(np.float32), (0, 0), 1))
        ar_br = am.cristaux(f, reg, decor=brillance)[1] if brillance.any() else np.zeros((H, W), np.float32)
        if CLE in BRILLANCE_DOREE and brillance.any():
            # seulement les dorures du calque (demandé le 2026-12-10 sur le nœud de Xingqiu : « trop de shiny sur le
            # nœud, ne rend shiny que les dorures du nœud et pas le reste ») : le jaune clair (b* > 15, clarté > 120)
            lab_b = cv2.cvtColor(cv2.GaussianBlur(f, (0, 0), 1.2), cv2.COLOR_BGR2LAB).astype(np.float32)
            or_b = ((lab_b[..., 2] - 128 > 15) & (lab_b[..., 0] > 120) & (brillance > 0)).astype(np.uint8)
            or_b = cv2.morphologyEx(or_b, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            ar_br = ar_br * cv2.GaussianBlur(or_b.astype(np.float32), (0, 0), 1)
            print(f'  brillance : seulement l’or, {int(or_b.sum())} px sur {int(brillance.sum())}')
        # le décor dessiné passe sur le calque du nom ou des PV là où il est blanc (relevé le 2026-12-10 sur Xingqiu R4 :
        # « l'oiseau derrière le bandeau de nom doit être shiny aussi », « et derrière les PV ») : l'oiseau qui passe
        # devant le bandeau, et le bord du calque, qui mordait sur l'aile de celui collé aux PV
        lab_o = cv2.cvtColor(cv2.GaussianBlur(f, (0, 0), 1), cv2.COLOR_BGR2LAB).astype(np.float32)
        # (le blanc teinté du reflet doré entre les barres du bandeau compte aussi, relevé le 2026-12-10 : « l'oiseau
        # n'est pas shiny de partout entre les dorures du bandeau nom » : chroma jusqu'à 45 ; les barres dorées, plus
        # sombres et plus colorées, restent dehors)
        blanc_d = (decor > 0) & (lab_o[..., 0] > 200) & (np.hypot(lab_o[..., 1] - 128, lab_o[..., 2] - 128) < 45)
        blanc_d = cv2.morphologyEx(blanc_d.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        # les orbes (bulles) restent des ronds entiers, même sur une icône (relevé le 2026-12-10 : la bulle collée à
        # l'icône Hydro « a une forme de yin yang », « fais juste un rond »)
        blanc_d = blanc_d | (orbes_d > 0)
        autres_d = autres * (1 - cv2.GaussianBlur(blanc_d.astype(np.float32), (0, 0), .7))
        if VISAGES.get(CLE, {}).get('bijou_or'):
            ar_br = np.zeros_like(ar_br)  # son or est rempli avec les dorures (lineart_texture)
        ar = np.maximum(ar_decor * (1 - autres_d), ar_br * (1 - autres))
    else:
        ct = am.contour_fin(f, silhouette)
        # pas dans le bloc de texte : le calque du personnage y est découpé par les lignes de texte, dont l'encre sombre
        # passerait pour son contour
        ct = ct * hors_bloc
        ar = traits_clairs(f, (1 - autres) * hors_bloc)
        tr = am.traits(f, reg, cv2.dilate(perso, np.ones((9, 9), np.uint8)), ct, vide, vide.astype(np.float32), bloc_texte=None)

    # le décor texturé (« Décor texturé… », demandé le 2026-12-10 : les épées d'eau de Xingqiu R4, « du décor qui prendra
    # une texture bleue ») : comme l'épée « Scintille » de la R3, des lignes fines le long de chaque forme (son grand
    # axe : la lame), au pas de la gravure, plus fortes sur ce qui est clair ; les liserés clairs imprimés (le dessin de
    # l'eau) brillent à plein. Calque à part (.am-db), dans la couleur de l'eau imprimée (5e champ d'AMAZING) ; ni
    # gravure ni brillance de cristal dessous
    tex_decor, couleur_decor, vague_m, vague_z = None, None, None, vide.copy()
    if texture_decor.any():
        lab_d = cv2.cvtColor(cv2.GaussianBlur(f, (0, 0), .8), cv2.COLOR_BGR2LAB).astype(np.float32)
        # le trait sombre imprimé au bord d'un décor texturé de devant (3 à 4 px, à cheval sur le bord du calque) : la
        # texture le couvre aussi, sinon il restait une bande sombre entre la lame et l'épée d'eau (relevé le
        # 2026-12-10 : « l'intérieur du lineart de l'épée ou sa texture ne colle pas l'épée d'eau »)
        td_ext = texture_decor.copy()
        st_d = style_decor()
        en_foudre = st_d == 'foudre'
        en_glace = st_d in ('glace', 'cristal')  # (les cristaux de roche : des facettes, comme la glace)
        if dessin is not None and not en_foudre:
            td_ext |= cv2.dilate(dessus & texture_decor, np.ones((7, 7), np.uint8)) & (lab_d[..., 0] < 150).astype(np.uint8)
        tds = cv2.GaussianBlur(td_ext.astype(np.float32), (0, 0), .9)
        # celles de derrière s'arrêtent au bord du personnage, celles de devant passent sur lui
        if dessin is not None:
            hors_p = (cv2.distanceTransform((1 - perso).astype(np.uint8), cv2.DIST_L2, 5) >= 1).astype(np.float32)
            tds = tds * np.maximum(hors_p, cv2.GaussianBlur((dessus | (td_ext & (1 - texture_decor))).astype(np.float32), (0, 0), .8))
        # (de la glace plutôt que de l'eau pour les calques `glace` de VISAGES : Chongyun R3, 2026-12-11 ; la glace de
        # devant et celle de derrière fendues chacune à part : elles se croisent ; pas les talismans)
        fant_d = DECOR_PLUS.get((am.CARTE, am.RARETE), {}).get('fantome', vide).astype(np.uint8) if dessin is not None else vide.astype(np.uint8)
        if en_glace:
            gl_devant = texture_decor & dessus & (1 - fant_d)
            lp = np.where(gl_devant > 0, glace(gl_devant, lam, graine=29), glace(texture_decor & (1 - gl_devant) & (1 - fant_d), lam))
        elif en_foudre:
            lp = foudre(texture_decor, lam)
        elif st_d in ('feu', 'vent', 'feuille'):
            lp = flux(texture_decor, lam, st_d)
        else:
            lp = eau(texture_decor, lam)
        q = np.percentile(lab_d[..., 0][texture_decor > 0], [30, 99])
        clair_d = np.clip((lab_d[..., 0] - q[0]) / (q[1] - q[0] + 1e-6), 0, 1)
        # plus shiny (demandé le 2026-12-10 : « rends les épées d'eau plus shiny ») : les lignes presque à plein partout,
        # le clair à plein, et un voile de fond sur toute la forme (l'eau brille d'un bloc, pas seulement ses lignes)
        # (le sombre imprimé dedans, traits et bords, brille plus que le voile : jusqu'à 0,85 sous une clarté de 90)
        sombre_d = np.clip((150 - lab_d[..., 0]) / 60, 0, 1)
        if en_glace:
            # la glace : ses facettes et leurs lignes d'abord ; le clair imprimé en voile (à plein, il aplatissait tout)
            tex_decor = tds * np.maximum.reduce([lp * (.6 + .4 * clair_d), .3 * clair_d ** 1.4, .2 + .35 * sombre_d]) * (1 - autres)
        elif en_foudre:
            # la foudre (Keqing, 2026-12-11) : ses lignes brisées et ses filaments ; le blanc des éclairs imprimés brille
            # à plein, les arcs d'énergie, plus sombres, par leur texture ; un voile léger sur toute la forme
            tex_decor = tds * np.maximum.reduce([lp * (.55 + .45 * clair_d), clair_d ** 1.3, np.full((H, W), .14, np.float32)]) * (1 - autres)
            # le courant qui la parcourt (calque .am-vg) : sur ses filaments et sur son blanc imprimé
            vague_m = tds * np.maximum(lp, clair_d ** 1.2) * (1 - autres)
            vague_z = vague_z | texture_decor
        else:
            tex_decor = tds * np.maximum.reduce([lp * (.75 + .25 * clair_d), clair_d ** 1.4, .35 + .5 * sombre_d]) * (1 - autres)
        if VISAGES.get(CLE, {}).get('courant') and not en_foudre:
            # le courant qui parcourt le décor d'une carte relevée d'office (l'eau qui coule, la flamme qui monte, le
            # vent qui file), comme celui de la foudre : sur ses lignes et sur son clair imprimé
            vague_m = tds * np.maximum(lp, clair_d ** 1.2) * (1 - autres)
            vague_z = vague_z | texture_decor
        phase_e = None
        if brillants() and dessin is not None:
            # les effets brillants des éléments (2026-12-22, tools/effets_elements.py) : l'arête, les lignes qui suivent
            # la forme, les facettes qui s'allument une par une ; devant et derrière à part, ils se croisent
            zp_e = am.ROOT / 'tools' / '.cache' / 'zones' / f'{am.CARTE}({am.RARETE}).gros.png'
            zi_e = cv2.imread(str(zp_e)) if zp_e.exists() else None
            zi_e = None if zi_e is None else zi_e[..., 2].astype(np.int32) + 256 * zi_e[..., 1].astype(np.int32)
            coupe = (autres > .5).astype(np.uint8)
            tex_e, lum_e, phase_e = (np.zeros((H, W), np.float32) for _ in range(3))
            for dev in (False, True):
                z_e = (texture_decor & (dessus if dev else 1 - dessus)).astype(np.uint8)
                if not z_e.any():
                    continue
                t_, l_, p_ = effets_elements.effet(f, z_e, coupe if dev else coupe | perso | dessus, lam, st_d, zi_e, phase_de_la_foudre(z_e), 29 if dev else 13, pleine=('devant' if dev else 'derriere') if VISAGES.get(CLE, {}).get('foudre_pleine') else None)
                # deux plans (2026-12-26 : « bien dissocier le personnage des effets […] surtout au niveau des premiers
                # plans et arrière plan ») : ce qui passe devant brille à plein, ce qui est derrière lui plus doucement
                recul = 1.0 if dev else (.72 if (texture_decor & dessus).any() else .92)
                t_, l_ = t_ * recul, l_ * recul
                pres_e = cv2.dilate(z_e, np.ones((7, 7), np.uint8)) & (1 - (texture_decor & (1 - z_e)))
                tex_e, lum_e, phase_e = (np.where(pres_e > 0, a, b) for a, b in ((t_, tex_e), (l_, lum_e), (p_, phase_e)))
            tex_decor = tds * tex_e * (1 - autres)
            vague_m = tds * lum_e * (1 - autres)
            vague_z = vide.copy()
        if fant_d.any():
            # les talismans : pas de texture dedans, la lueur de leur bord et leurs signes clairs imprimés en voile ;
            # la lumière qui les parcourt (calque .am-vg de l'appli) se voit à travers le masque « vague »
            w_f = cv2.GaussianBlur(fant_d.astype(np.float32), (0, 0), .8)
            tex_decor = tex_decor * (1 - w_f) + tds * np.maximum.reduce([fantome(fant_d), .5 * clair_d ** 2, np.full((H, W), .08, np.float32)]) * (1 - autres) * w_f
            vague_m = tds * w_f * (1 - autres)
            vague_z = vague_z | fant_d
        cache_td = (dessus & (1 - texture_decor)) if dessin is not None else vide.astype(np.uint8)
        if cache_td.any():
            # le décor de devant qui n'est pas texturé (flocons, boules de neige) cache la glace de derrière
            tex_decor = tex_decor * (1 - cv2.GaussianBlur(cache_td.astype(np.float32), (0, 0), .8))
            if vague_m is not None:
                vague_m = vague_m * (1 - cv2.GaussianBlur(cache_td.astype(np.float32), (0, 0), .8))
        if dessin is not None and VISAGES.get(CLE, {}).get('fantome_livre') and 'livre' in VISAGES[CLE]:
            # le talisman qu'il tient (`livre` : dans le calque « Personnage ») : de même, sur son bleu clair (pas sur
            # le doigt posé dessus ni sur le gant)
            lv = np.zeros((H, W), np.uint8)
            cv2.fillPoly(lv, [np.array(VISAGES[CLE]['livre'], np.int32)], 1)
            lab_l = cv2.cvtColor(cv2.GaussianBlur(f, (0, 0), 1.5), cv2.COLOR_BGR2LAB).astype(np.float32)
            lv &= perso & ((lab_l[..., 2] - 128 < -4) & (lab_l[..., 0] > 110)).astype(np.uint8)
            lv = am.composantes(cv2.morphologyEx(cv2.morphologyEx(lv, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)), lambda st: st[4] >= 400).astype(np.uint8)
            # (ses signes blancs, enfermés dans le bleu, en font partie : les trous sont bouchés ; le doigt, qui entre
            # par le bord, reste dehors)
            z_l = np.pad(lv, 1)
            cv2.floodFill(z_l, None, (0, 0), 2)
            lv = (z_l[1:-1, 1:-1] != 2).astype(np.uint8)
            w_l = cv2.GaussianBlur(cv2.erode(lv, np.ones((3, 3), np.uint8)).astype(np.float32), (0, 0), .8)
            tex_decor = np.maximum(tex_decor, w_l * np.maximum(fantome(lv), .5 * clair_d ** 2) * (1 - autres))
            vague_l = w_l * (1 - autres)
            vague_m = vague_l if vague_m is None else np.maximum(vague_m, vague_l)
            vague_z = vague_z | lv
            print(f'  talisman tenu : {int(lv.sum())} px, lueur du bord et vague')
        # (plus léger sur la lame imprimée sous son calque : son contour s'y voit jusqu'à l'eau)
        tex_decor = tex_decor * (1 - .7 * cv2.GaussianBlur(pas_eau.astype(np.float32), (0, 0), .7))
        # (coupé net à son bord, appliqué à la fin : la brillance de l'épée verte, ajoutée plus bas, s'y arrête aussi)
        tdh = (td_ext > 0) & ((hors_p > 0) | (dessus > 0)) if dessin is not None else td_ext > 0
        if dessin is not None:
            tdh &= ~((dessus & texture_decor & (1 - td_devant)) > 0)  # la lame imprimée sous le calque
            tdh &= ~(cache_td > 0)                                    # le décor de devant non texturé brille par-dessus
        # sa couleur : la médiane de ce qui est franchement coloré dedans
        chroma_d = np.hypot(lab_d[..., 1] - 128, lab_d[..., 2] - 128)
        sel = (texture_decor > 0) & (chroma_d > 20)
        bgr = np.median(f[sel], 0) if sel.sum() > 100 else np.median(f[texture_decor > 0], 0)
        if brillants():
            bgr = effets_elements.couleur(bgr, st_d)
        elif en_foudre:
            # la foudre : un violet électrique clair (la teinte du décor imprimé, souvent sombre : les arcs d'énergie sur
            # le ciel de nuit ; clarté portée à 175 au moins, un peu plus saturée)
            lab_c = cv2.cvtColor(np.uint8([[bgr]]), cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)
            lab_c = np.array([max(lab_c[0], 175), 128 + (lab_c[1] - 128) * 1.2, 128 + (lab_c[2] - 128) * 1.2])
            bgr = cv2.cvtColor(np.uint8([[np.clip(lab_c, 0, 255)]]), cv2.COLOR_LAB2BGR)[0, 0]
        couleur_decor = '#%02x%02x%02x' % tuple(int(v) for v in bgr[::-1])
        print(f'  décor texturé : {int(texture_decor.sum())} px, lignes de {lam:.1f} px, couleur {couleur_decor}')

    # le fond, comme celui de Noëlle (demandé le 2026-12-08 : le même effet, avec la gravure de chaque carte) : des
    # traits nets à la période de sa gravure (phase du meilleur filtre de Gabor, trous des traits du dessin comblés).
    # Avec le dos scanné : sa gravure, nette, comme pour Noëlle (les grands hexagones concentriques ; leur place est
    # celle du dos), avec la force que la face montre ; sinon la face seule, par secteurs (traits_reguliers) : plus
    # incertain, la face montre peu la gravure du fond
    foil_mos = None
    if du_scan is not None:
        if CLE in MOSAIQUE:
            g_scan, foil_mos = mosaique_nette(g_scan, lam)
        g_fond = g_scan * libre * (1 - dans_perso) * sans_decor
    elif src is None:
        _, f_face = am.gravure_scan(serre, pf, am.PERIODE if bande is None else float(np.mean(bande)) / 1.05, 1.5)
        if a_dos:
            lam = periode_de(serred, fond * pd)
            phase, f_fond = am.gravure_scan(serred, pd, lam)
            poids_fond = pd
            fl = cv2.GaussianBlur(f_face, (0, 0), 25)
            qf = np.percentile(fl[fond > 0], [15, 85])
            vue = .45 + .55 * np.clip((fl - qf[0]) / (qf[1] - qf[0] + 1e-9), 0, 1)
        else:
            # la face seule : ses secteurs y sont bien (netteté des directions 4 à 5, contre 1,8 à 2 pour une texture témoin
            # de même spectre aux phases tirées au hasard, mesuré le 2026-12-08), une fois écartées les lignes horizontales
            # du scan (traits_reguliers) ; lissage large : des secteurs d'un seul tenant, pas une mosaïque de petites
            # taches (elles faisaient un nuage de points) ; rien là où aucune direction ne ressort
            lam = periode_de(serre, fond * pf)
            phase, f_fond, net = am.traits_reguliers(serre, pf, lam, lissage=24.0)
            poids_fond, vue = pf, np.clip((net - 2.2) / 1.2, 0, 1)
            print(f'  netteté des secteurs : médiane {np.median(net[(fond > 0) & (pf > .5)]):.1f} ; gardé sur {vue[(fond > 0) & (pf > .5)].mean():.0%} du fond')
        q = np.percentile(f_fond[(fond > 0) & (poids_fond > .5)], [10, 90])
        sur_f = np.clip((f_fond - q[0]) / (q[1] - q[0] + 1e-9), 0, 1) * .6 + .4
        pres = cv2.GaussianBlur(np.clip(cv2.erode(pf, np.ones((3, 3))) * 1.6, 0, 1), (0, 0), 1)
        g_fond = np.clip((phase - .15) / .85, 0, 1) ** 1.4 * sur_f * pres * vue * libre * (1 - dans_perso) * sans_decor
        if CLE in MOSAIQUE or VISAGES.get(CLE, {}).get('mosaique'):  # (avec les scans : la même mosaïque, redessinée d'après la gravure du scan)
            lignes_m, foil_mos = mosaique_nette(np.clip((phase - .15) / .85, 0, 1) ** 1.4, lam)
            g_fond = lignes_m * libre * (1 - dans_perso) * sans_decor
        elif VISAGES.get(CLE, {}).get('gravure_scan'):
            # une carte qui avait la gravure gardée du premier passage (2026-12-19, relue sur ses scans) : à force égale
            # partout, comme la gravure gardée (le relevé, plus ou moins net d'un endroit à l'autre, faisait des plaques)
            # sous le texte, la gravure du dos (qui n'a pas de texte) passe sans s'interrompre, comme sur Noëlle, quand le
            # texte est reposé par-dessus dans l'appli (sinon des bandes vides suivaient chaque ligne)
            sous_txt = np.zeros((H, W), np.float32)
            if a_dos and (am.ROOT / 'img' / am.CARTE[:6] / 'holo' / f'{am.CARTE}({am.RARETE}).texte.webp').exists():
                sous_txt = cv2.GaussianBlur(cv2.dilate(bloc, np.ones((9, 9), np.uint8)).astype(np.float32), (0, 0), 3) * (1 - autres)
            g_s = np.clip((phase - .15) / .85, 0, 1) ** 1.4 * np.maximum(pres * vue, sous_txt)
            force_s = np.sqrt(cv2.GaussianBlur(g_s * g_s, (0, 0), 10))
            g_fond = np.clip(g_s / (2.0 * force_s + .03), 0, 1) * np.maximum(libre, sous_txt) * (1 - dans_perso) * sans_decor
    else:
        g_fond = np.zeros((H, W), np.float32)
    if VISAGES.get(CLE, {}).get('maille_flocons'):
        # le fond en maille de flocons (demandé le 2026-12-11 sur Chongyun R3 : « une gravure comme Noëlle mais avec des
        # flocons ») : dessinée, à la place de la gravure relevée ; son foil, un niveau net par sens
        l_m, foil_mos = maille_flocons(lam, **VISAGES[CLE]['maille_flocons'])
        g_fond = l_m * libre * (1 - dans_perso) * sans_decor
    if VISAGES.get(CLE, {}).get('maille_eclairs'):
        # le fond en maille d'éclairs (Keqing, 2026-12-11 : la foudre) : dessinée, comme la maille de flocons
        l_m, foil_mos = maille_eclairs(lam, **VISAGES[CLE]['maille_eclairs'])
        g_fond = l_m * libre * (1 - dans_perso) * sans_decor
    if VISAGES.get(CLE, {}).get('maille'):
        # le fond d'une carte relevée d'office : la même maille d'hexagones, avec le motif de son élément au centre
        l_m, foil_mos = maille_glyphe(lam, **VISAGES[CLE]['maille'])
        g_fond = l_m * libre * (1 - dans_perso) * sans_decor
    scene = textures_scene.scene_de(f'{am.CARTE}#{am.RARETE}')
    if scene or VISAGES.get(CLE, {}).get('gravure'):
        # le fond d'après le décor (2026-12-11 : « on veut pas des hexagones partout, mais une gravure qui fait sens
        # avec le décor et la carte ») : les formes de l'illustration en secteurs, le motif de l'élément entre elles
        # (2026-12-22 : « les textures du fond des personnages doivent matcher avec ce qu'il se passe sur la carte, la
        # direction, les points de fuite, les zones highlights des attaques » : la scène de la carte, si elle est décrite
        # dans tools/textures_scenes.json)
        # (une scène passe avant la gravure relevée sur le scan : 2026-12-27, « que les textures soient bien géométriques
        # sur toutes les cartes pour le décor » ; le relevé brouillon reste dans le cache)
        if scene:
            import zlib
            l_m, foil_mos = textures_scene.texture(f, perso, decor, texture_decor, lam, scene, zlib.crc32(CLE.encode()), autres)
            print(f"  fond : gravure d'après la scène, « {scene['m']} », traits de {lam:.1f} px")
        else:
            l_m, foil_mos = gravure_decor(f, perso, decor, lam, **VISAGES[CLE]['gravure'])
        g_fond = l_m * libre * (1 - dans_perso) * sans_decor
    if VISAGES.get(CLE, {}).get('cristal_neige'):
        # le fond en un grand cristal de neige (Chongyun, 2026-12-12 : à la place de la maille de flocons)
        l_m, foil_mos = cristal_de_neige(lam, perso, **VISAGES[CLE]['cristal_neige'])
        g_fond = l_m * libre * (1 - dans_perso) * sans_decor
    if VISAGES.get(CLE, {}).get('stalactites') is not None:
        # le fond en stalactites (Chongyun, 2026-12-12 : « essaye texture stalactites »)
        l_m, foil_mos = stalactites(lam, **VISAGES[CLE]['stalactites'])
        g_fond = l_m * libre * (1 - dans_perso) * sans_decor
    # (seulement sans les scans : avec eux, la gravure vient d'être relue, plus haut)
    gardee = gravure_gardee() if VISAGES.get(CLE, {}).get('gravure_scan') and du_scan is None and src is not None and not scene else None
    if gardee is not None:
        # la gravure relevée sur le scan de la carte, adaptée à ses nouveaux calques (2026-12-11) : comblée par la
        # texture voisine là où elle manque (l'ancien personnage, les anciens traits du décor), retirée sous le
        # personnage et le décor d'aujourd'hui
        g_s, val_g = gardee
        cols, rows = np.flatnonzero(val_g.mean(0) > .2), np.flatnonzero(val_g.mean(1) > .2)
        cadre_s = np.zeros((H, W), bool)
        cadre_s[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1] = True
        a_combler = cadre_s & (perso == 0) & (libre > .5) & ~val_g
        g_scan = comble_texture(g_s, val_g, a_combler)
        foil_mos = None
        if VISAGES[CLE].get('mosaique'):
            g_scan, foil_mos = mosaique_nette(g_scan, lam)
        else:
            # à force égale partout (le relevé du scan, plus ou moins net d'un endroit à l'autre, faisait des plaques
            # sombres) : la gravure rapportée à sa force locale
            force_s = np.sqrt(cv2.GaussianBlur(g_scan * g_scan, (0, 0), 10))
            g_scan = np.clip(g_scan / (2.0 * force_s + .03), 0, 1)
        g_fond = g_scan * libre * (1 - dans_perso) * sans_decor
        print(f'  fond : gravure du scan gardée, {int(a_combler.sum())} px comblés par la texture voisine')
    if CLE in CHEVRONS:
        # un fond en chevrons (Xingqiu R3 : son ciel, relevé le 2026-12-09 : « ça fait comme des taches au lieu des
        # lignes droites qui sont censées faire comme si ça tombait du ciel ») : la face le montre net, des colonnes
        # droites un peu inclinées, rayées chacune dans un sens, au pas de 5,5 px ; les dos, à peine. Le fond vient
        # donc de la face, colonne par colonne (chevrons)
        if src is None:
            lam_c = periode_de(serre, fond * pf)
            lignes_c, ang_c, cote_c, vp_c = chevrons(serre, pf * fond, lam_c)
        else:
            lam_c = lam
        print(f"  ciel : point de fuite à {100 * vp_c[0] / W:.1f}% {100 * vp_c[1] / H:.1f}% de la carte (--am-vp, 4e champ d'AMAZING)")
        g_fond = lignes_c * libre * (1 - dans_perso) * sans_decor
        if 'sol' in VISAGES.get(CLE, {}):
            # pas de gravure sur le sol (demandé le 2026-12-09 : « retirer la texture dans le sol », la bande pâle sous
            # les montagnes, derrière le texte : brume, mer, poissons) : rien sous la hauteur `sol`, fondu sur 60 px
            yy = np.arange(H, dtype=np.float32)[:, None]
            g_fond = g_fond * np.clip((VISAGES[CLE]['sol'] - yy) / 60, 0, 1)
            if 'ondes' in VISAGES[CLE]:
                # des ondes dans l'eau à ses pieds (demandé le 2026-12-10 : « une texture comme les rayons dans le ciel,
                # mais en forme d'onde qui se propage dans l'eau », centrée sur l'ovale dessiné dans l'eau) : des anneaux
                # gravés en chevrons (ondes), sous le sol, sous le texte aussi (reposé par-dessus), pas sur le
                # personnage ni le décor
                lignes_o, rayon_o = ondes(VISAGES[CLE]['ondes'], lam_c)
                zone_o = np.clip((yy - VISAGES[CLE]['sol']) / 60, 0, 1) * (1 - dans_perso) * sans_decor * (1 - autres)
                g_fond = np.maximum(g_fond, lignes_o * zone_o)
                print(f"  ondes : {int((zone_o > .5).sum())} px d'eau en anneaux autour de {VISAGES[CLE]['ondes']['centre']}")
        print(f'  fond : colonnes de la face, traits de {lam_c:.1f} px')
    print(f'  fond : traits de {lam:.1f} px, {"de " + src if src else "du premier passage sur le scan" if du_scan is not None else "du dos" if a_dos else "de la face seule"}')
    sous_dessus = 1 - cv2.GaussianBlur(dessus.astype(np.float32), (0, 0), 1.5)
    plis_lt = None  # les plis, dans le lineart par la texture
    if dessin is None:
        g_perso = lignes * presence(perso) * dans_perso * (1 - tr) * sous_dessus * (1 - vis)
        foil = am.foil((g_fond + g_perso).astype(np.float32))
    else:
        # avec les calques : la texture tissu remplit tout le personnage, d'une force égale (demandé le 2026-12-09 sur
        # Xingqiu : « retirer les taches […] remplir complètement l'effet de texture tissu, mais pas trop de brillance ») :
        # la texture rapportée à sa force locale (zt), sans la présence relevée sur la face ni les trous autour des
        # traits imprimés et sous le texte (reposé par-dessus dans l'appli), qui la tachaient ; à FORCE_TISSU ; et un
        # seul niveau de foil sur le personnage : la lumière y glisse d'un seul tenant (la mosaïque de niveaux d'après
        # la direction des lignes s'allumait par plaques). Rien sous le visage ni sous les calques « Sans texture… »
        sans_tex = cv2.GaussianBlur(cv2.dilate(sans_texture, np.ones((5, 5), np.uint8)).astype(np.float32), (0, 0), 1.5)  # (débordé de 2 px : pas de liseré de texture au bord)
        if SANS_GRAVURE():
            # une carte d'action ou d'accessoire (demandé le 2026-12-12 : « la seule différence est qu'ils n'ont pas de
            # gravure ») : ni tissu ni gravure sur le sujet ; son lineart par la texture prend les hachures
            tissu = np.zeros((H, W), np.float32)
        else:
            tissu = tissage(f, perso, sans_texture) if CLE in TISSAGE else np.clip(.45 + .4 * zt, 0, 1) ** 1.5
        # le long du lineart, la texture répétait les traits imprimés en bordures parallèles (relevé le 2026-12-09 :
        # « pourquoi ici j'ai lineart + bordures internes ») : à moins de ~9 px d'un trait ou du contour, elle s'aplatit
        # à son niveau moyen (pas de trou : le tissu reste éclairé d'un seul tenant)
        pres_trait = cv2.dilate((np.maximum(ct, tr) > .2).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
        pres_trait = np.clip(cv2.GaussianBlur(pres_trait.astype(np.float32), (0, 0), 3) * 1.4, 0, 1)
        if CLE not in TISSAGE and not SANS_GRAVURE():  # (le tissage dessiné ne répète pas les traits : pas besoin de l'aplatir)
            tissu = tissu * (1 - pres_trait) + .45 ** 1.5 * pres_trait
        g_perso = FORCE_TISSU * tissu * (1 - autres) * dans_perso * (1 - tr) * sous_dessus * (1 - vis) * (1 - sans_tex)
        foil = am.foil(g_fond.astype(np.float32))
        if foil_mos is not None:
            # la mosaïque : un niveau net par morceau (am.foil laissait des miettes aux joints), sauf sous les flocons
            if isinstance(foil_mos, tuple):
                foil = foil * foil_mos[1] + foil_mos[0] * (1 - foil_mos[1])
            else:
                foil = foil_mos
        # au noir, comme la robe rouge de Noëlle : la diagonale du reverse holo y glisse sur toute son amplitude (à un
        # gris moyen, 0,5, la différence restait presque constante : la texture ne réagissait plus à la souris ni à
        # l'inclinaison, relevé le 2026-12-09)
        foil = foil * (1 - dans_perso)
        if FOND_SEUL and 'sans_effet' not in VISAGES.get(CLE, {}):
            # (--fond : la gravure et son foil sont finis ici ; le lineart et les dorures n'y touchent pas)
            am.sauve(g_fond * VISAGES.get(CLE, {}).get('force_fond', 1.0), 'gravure')
            am.sauve(foil, 'gravure-foil')
            return
        print(f'  personnage : texture tissu pleine, à {FORCE_TISSU:.0%}, un seul niveau de foil')
        # pas d'éclat métallique sur le tissu (essayé le 2026-12-09, « très légère » puis « un peu de brillance », puis
        # retiré à la demande : « finalement retire le shiny sur ses vêtements »)
        # sous un calque « Scintille… » (l'épée de Xingqiu, demandé le 2026-12-09 : « j'aime pas l'effet lineart dans
        # l'épée, tu peux pas plutôt mettre une texture shiny avec les traits shiny ») : une texture de lignes fines,
        # parallèles à la forme, qui brillent du métal des arêtes (.am-ar).
        # Pas relevée sur le scan : la lame y est lisse ; la texture tissu n'y est pas.
        if scintille.any():
            sc = cv2.GaussianBlur(scintille.astype(np.float32), (0, 0), 1.5)
            lignes_sc = lignes_paralleles(scintille, lam)
            if grav_d.any():
                # les lignes de gravure tracées à la main remplacent les rayures automatiques autour d'elles (12 px)
                pres_g = cv2.GaussianBlur(cv2.dilate((grav_d > .2).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))).astype(np.float32), (0, 0), 2)
                lignes_sc = lignes_sc * (1 - pres_g) + grav_d * pres_g
            # pas de traits intérieurs dessous (demandé le 2026-12-09 : « retire le lineart interne de l'épée et à la place
            # mets une texture gravure shiny pour faire briller son lineart via la texture ») : la texture passe sur
            # les traits imprimés et y brille plus fort (encre) ; le contour reste celui du personnage
            encre = cv2.GaussianBlur(cv2.dilate((tr > .2).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32), (0, 0), 1.5) * sc
            tr = tr * (1 - sc)
            # (au ras du contour : retirée sur 5 px de plus, elle laissait deux bandes sombres le long des bords de la lame,
            # relevé le 2026-12-10 : « 2 zones sombres dans les côtés de la lame »)
            hors_ct = 1 - cv2.GaussianBlur((ct > .5).astype(np.float32), (0, 0), .8)
            # sur les traits imprimés, le motif brille à plein, en bande pleine, bien plus que le reste de la lame
            # (demandé le 2026-12-09 : « le motif gravure qui fait comme si c'était le lineart, à rendre beaucoup plus
            # shiny »)
            sur_encre = np.maximum(lignes_sc, .75) * encre
            # (le calque Scintille peut passer sous un décor de devant : la lame prolongée sous l'épée d'eau, demandée le
            # 2026-12-10 : « prolonger l'épée du personnage derrière le masque de l'épée d'eau » ; il y brille aussi)
            dans_sc = np.maximum(dans_perso, sc * (dessus > 0)) if dessin is not None else dans_perso
            # (un voile sous les lignes : entre elles, l'impression vert sombre de la lame faisait des rayures noires, de
            # loin ; relevé le 2026-12-10 : « on a encore quelques traits noirs ici »)
            ar = np.maximum(ar, np.maximum.reduce([SCINTILLE * .6 * lignes_sc * sc, sur_encre, .3 * sc]) * hors_ct * dans_sc * libre)
            g_perso = g_perso * (1 - sc)
            print(f'  scintille : texture de lignes brillantes sur {int(scintille.sum())} px')
        if dessin is not None and grav_d.any():
            # (les lignes tracées hors de la lame brillent aussi)
            ar = np.maximum(ar, SCINTILLE * .6 * grav_d * libre)
        # les plis des vêtements (lignes claires bleutées sur l'aplat sombre, sous la hauteur « plis » de VISAGES : pas
        # les reflets des cheveux ni les dessins du livre), en texture brillante discrète plutôt qu'en trait
        # (demandé le 2026-12-09 : « le pli du short au lieu d'être en lineart peut être en texture shiny, mais pas trop
        # shiny ») : une bande de ~4 px de part et d'autre de la ligne claire, de lignes fines parallèles au pli, au pas
        # de la gravure, à PLIS (bien moins que l'épée) ; la ligne claire elle-même un peu plus ; pas de tissu dessous
        y_plis = VISAGES.get(CLE, {}).get('plis')
        if y_plis is not None and claires.any():
            n_c, lbl_c = cv2.connectedComponents(claires, 8)
            plis = np.zeros((H, W), np.uint8)
            for i in range(1, n_c):
                m = lbl_c == i
                ys = np.nonzero(m)[0]
                if ys.mean() > y_plis and np.mean(lab_f[..., 2][m]) - 128 < -8:
                    plis[m] = 1
            bande = cv2.dilate(plis, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) & (sans_texture == 0).astype(np.uint8)
            bande_d = cv2.GaussianBlur(bande.astype(np.float32), (0, 0), 1.5)
            ligne_d = cv2.GaussianBlur(plis.astype(np.float32), (0, 0), 1)
            lignes_p = lignes_paralleles(bande, lam)
            # (pas dans les arêtes : dans le lineart texturé, à la couleur du vêtement)
            g_perso = g_perso * (1 - bande_d)
            print(f'  plis : {int(plis.sum())} px de lignes claires en texture brillante')
        if y_plis is not None and claires.any():
            plis_lt = plis
        # les mèches des cheveux (relevé le 2026-12-10 : « il manque des traits pour marquer les cheveux ») : leurs
        # reflets clairs fins sur le bleu sombre (les lignes claires de sans_doubles, dans le rectangle `cheveux` de
        # VISAGES, contre le bleu des cheveux), dans le lineart texturé, à leur couleur
        v_c = VISAGES.get(CLE, {})
        if 'cheveux' in v_c and claires.any():
            x0, y0, x1, y1 = v_c['cheveux']
            bleu = np.zeros((H, W), np.uint8)
            bleu[y0:y1, x0:x1] = ((lab_f[y0:y1, x0:x1, 2] - 128 < -12) & (lab_f[y0:y1, x0:x1, 0] < 150)).astype(np.uint8)
            meches = am.composantes(claires & cv2.dilate(bleu, np.ones((7, 7), np.uint8)) & (vis < .3).astype(np.uint8), lambda st: st[4] >= 25)
            print(f'  cheveux : {int(meches.sum())} px de mèches dans le lineart')
            plis_lt = meches if plis_lt is None else (plis_lt | meches)
    # le lineart par la texture, sur toutes les cartes
    if dessin is None:
        lt, couleur_lt, bande_l, ct, tr = lineart_texture(f, ct, tr, perso, vis, lam, libre * sous_dessus)
    else:
        lt, couleur_lt, bande_l, ct, tr = lineart_texture(f, ct, tr, perso, vis, lam, libre * sous_dessus, lame_lt, tissu, brillance, plis_lt, sans_texture, courbes=courbes)
    g_perso = g_perso * (1 - bande_l)
    ct = np.maximum(ct, lt)
    # un contour léger au bord de certains calques de décor (demandé le 2026-12-11 sur Chongyun R3 : « contour léger sur
    # les contours d'arbres ») : une bande de 2 px à l'intérieur de leur bord, à la force donnée, pas sous le personnage
    # ni sous le décor de devant
    bord_dec = np.zeros((H, W), np.float32)
    if dessin is not None:
        for i_c, force_c in VISAGES.get(CLE, {}).get('contour_decor', {}).items():
            large_c = 2.0
            if isinstance(force_c, dict):
                force_c, large_c = force_c['force'], force_c.get('large', 2.0)
            m_c = calque_seul(i_c)
            d_c = cv2.distanceTransform(m_c, cv2.DIST_L2, 5)
            b_c = cv2.GaussianBlur(((d_c >= .5) & (d_c < .5 + large_c)).astype(np.float32), (0, 0), .6)
            # (pas sous ce qui est rangé au-dessus de lui : le personnage, la glace, le décor de devant)
            b_c = b_c * (1 - cv2.GaussianBlur(np.maximum.reduce([perso, dessus, calques_au_dessus(i_c)]).astype(np.float32), (0, 0), 1)) * libre
            bord_dec = np.maximum(bord_dec, force_c * b_c)
        if bord_dec.any():
            print(f"  contour du décor : {int((bord_dec > .2).sum())} px")
            ct = np.maximum(ct, bord_dec)
    garde_e = 1
    if 'sans_effet' in VISAGES.get(CLE, {}) and dessin is not None:
        # une zone sans aucun effet (demandé le 2026-12-10 sur Xingqiu R4 : « retire les effets sur le pommeau de
        # l'épée ») : le calque « Sans texture » dans une boîte (x0, y0, x1, y1), son bord compris (2 px)
        x0, y0, x1, y1 = VISAGES[CLE]['sans_effet']
        boite = np.zeros((H, W), np.uint8)
        boite[y0:y1, x0:x1] = 1
        nul_e = cv2.dilate(sans_texture & boite, np.ones((5, 5), np.uint8))
        print(f"  sans effet : {int(nul_e.sum())} px")
        garde_e = 1 - cv2.GaussianBlur(nul_e.astype(np.float32), (0, 0), .8)
        g_fond, g_perso, foil, ct, tr = (a * garde_e for a in (g_fond, g_perso, foil, ct, tr))
    if SANS_GRAVURE():
        # (ni gravure du fond, ni gravure sur le sujet, ni foil : les masques ne sont pas écrits ; ceux d'un essai
        # d'avant sont retirés)
        g_fond, g_perso, foil = (np.zeros((H, W), np.float32) for _ in range(3))
        for nom_g in ('gravure', 'gravure-perso', 'gravure-foil'):
            for q in (am.ROOT / 'img' / am.CARTE.split('-')[0] / 'holo' / f'{am.CARTE}({am.RARETE}).{nom_g}.webp',
                      am.ROOT / 'img' / am.CARTE.split('-')[0] / 'holo' / 'petit' / f'{am.CARTE}({am.RARETE}).{nom_g}.webp',
                      am.ROOT / 'tools' / '.cache' / 'masques' / f'{am.CARTE}({am.RARETE}).holo.{nom_g}.png'):
                if q.exists():
                    q.unlink()
    else:
        g_fond = g_fond * VISAGES.get(CLE, {}).get('force_fond', 1.0)
        am.sauve(g_fond, 'gravure')
        if FOND_SEUL:
            am.sauve(foil, 'gravure-foil')
            return
    if CLE in CHEVRONS:
        # la gravure du ciel seule (demandé le 2026-12-09 : la lumière des rayons « uniquement sur la texture du
        # background dans le ciel ») : le masque du calque .am-pl
        ph_r = phase_des_rayons(cote_c, vp_c)
        ciel = ciel_de(f, dans_perso, sans_decor)
        if 'ondes' in VISAGES.get(CLE, {}):
            # la lumière part du centre des ondes et va vers le bord, d'un seul front (pas de décalage par anneau)
            ciel = np.maximum(ciel, zone_o)
            ph_r = np.where(zone_o > .01, np.mod(rayon_o / VISAGES[CLE]['ondes'].get('periode', 350.0), 1), ph_r).astype(np.float32)
        am.sauve(g_fond * ciel, 'gravure-ciel')
        sauve_rayons(ph_r)
    if not SANS_GRAVURE():
        am.sauve(g_perso, 'gravure-perso')
        am.sauve(foil, 'gravure-foil')
    if tex_decor is not None and dessin is not None:
        # pas de contour assombri sous un décor texturé de devant : il faisait une bande noire entre la lame et l'épée
        # d'eau (relevé le 2026-12-10)
        ct = ct * (1 - cv2.GaussianBlur(cv2.erode(td_devant, np.ones((5, 5), np.uint8)).astype(np.float32), (0, 0), .6))
    libre_ct = libre
    for x0_p, y0_p, x1_p, y1_p in VISAGES.get(CLE, {}).get('dorure_pale', ()):
        # (dans ces rectangles, l'or passe sous les lignes de texte sans s'interrompre : le texte est reposé par-dessus)
        libre_ct = libre_ct.copy()
        libre_ct[y0_p:y1_p, x0_p:x1_p] = np.maximum(libre_ct, 1 - np.clip(autres * 2, 0, 1))[y0_p:y1_p, x0_p:x1_p]
    am.sauve(ct * libre_ct, 'contour')
    am.sauve(tr * libre, 'traits')
    # le lineart dans la couleur de son trait imprimé, comme Noëlle (« c » dans AMAZING ; pas d'arc-en-ciel sur les
    # traits du personnage, demandé le 2026-12-08)
    cc = couleur_contour(f, ct, tr, perso, libre) if dessin is not None else am.couleur_trait(f, np.maximum(ct, tr) * libre)
    # le lineart par la texture : la couleur de la zone qu'il borde
    cc = (couleur_lt * bande_l[..., None] + cc * (1 - bande_l[..., None])).astype(np.uint8)
    if bord_dec.any():
        # sa couleur : celle du décor imprimé juste dedans, éclaircie (un trait clair, pas un trait d'encre)
        dedans_c = (cv2.GaussianBlur(bord_dec, (0, 0), 3) > .02).astype(np.float32)
        moy = cv2.GaussianBlur(f.astype(np.float32) * dedans_c[..., None], (0, 0), 4) / (cv2.GaussianBlur(dedans_c, (0, 0), 4)[..., None] + 1e-4)
        clair_c = np.clip(moy * 1.25 + 30, 0, 255)
        w_c = np.clip(bord_dec * 4, 0, 1)[..., None]
        cc = (clair_c * w_c + cc * (1 - w_c)).astype(np.uint8)
    am.sauve_couleur(cc, 'contour-couleur')
    if tex_decor is not None:
        # (sauf la lame « Scintille » prolongée dessous, qui brille à travers l'eau)
        garde_sc = cv2.GaussianBlur(scintille.astype(np.float32), (0, 0), 1.5) if scintille.any() else np.zeros((H, W), np.float32)
        if dessin is not None:
            garde_sc = np.maximum(garde_sc, grav_d)
        ar = ar * (1 - tdh * (1 - garde_sc))
    ar = ar * garde_e
    am.sauve(ar, 'aretes')
    if tex_decor is not None:
        am.sauve(tex_decor, 'decor-texture')
    if vague_m is not None:
        # là où passe la vague des talismans (« v » dans AMAZING, calque .am-vg), et où elle en est dans chacun
        # (des lignes fines le long de chaque talisman, comme la gravure du ciel de Xingqiu, plus fortes sur son
        # dessin imprimé : ses signes et ses traînées claires ; demandé le 2026-12-11 : « elle doit juste suivre la
        # texture du talisman », « la lumière qui se balade discrètement »)
        if phase_e is not None:
            ph_v = phase_e
        elif style_decor() == 'foudre' or VISAGES.get(CLE, {}).get('courant'):
            # la foudre : le courant suit chaque éclair de bout en bout (phase_de_la_foudre)
            ph_v = phase_de_la_foudre(vague_z)
        else:
            ph_v, lignes_v = phase_des_talismans(vague_z, lam)
            vague_m = vague_m * lignes_v * (.35 + .65 * cv2.GaussianBlur(dessin_imprime(f, vague_z), (0, 0), .6) ** 1.3)
        am.sauve(vague_m * garde_e, 'vague')
        sauve_phase(ph_v, 'vague-phase')
    j, c = couleurs(f, libre * (1 - np.clip(cv2.dilate(am.calque('nom'), np.ones((5, 5))) * 2, 0, 1)))  # (hors du bandeau du nom)
    # fond sombre : « s » (dans l'appli, la gravure du fond en lumière colorée plutôt qu'en éclaircissement)
    clair = cv2.cvtColor(f, cv2.COLOR_BGR2LAB)[..., 0][fond > 0].astype(np.float32) * 100 / 255
    plus = f"c{'s' if np.median(clair) < 58 else ''}{'p' if CLE in CHEVRONS else ''}t{'b' if couleur_decor else ''}{'v' if vague_m is not None else ''}{'n' if SANS_GRAVURE() else ''}"
    vp = f",{100 * vp_c[0] / W:.1f}% {100 * vp_c[1] / H:.1f}%" if CLE in CHEVRONS else (',' if couleur_decor else '')
    valeur = f"{j},{c},{plus}{vp}{',' + couleur_decor if couleur_decor else ''}"
    print(f"AMAZING : ['{am.CARTE}#{am.RARETE}', '{valeur}']")
    if CLE in AUTO:
        note_amazing(f'{am.CARTE}#{am.RARETE}', valeur)


def note_amazing(carte, valeur):
    """La ligne d'AMAZING d'une carte relevée d'office, dans js/amazing.js (AMAZING_AUTO, lu par js/app.js avant ses
    propres lignes) : elles sont trop nombreuses pour être reportées à la main. Sous verrou : plusieurs cartes se font
    en même temps."""
    import time
    p = am.ROOT / 'js' / 'amazing.js'
    verrou = p.with_suffix('.verrou')
    for _ in range(600):
        try:
            os.close(os.open(str(verrou), os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            break
        except FileExistsError:
            time.sleep(.1)
    try:
        d = dict(re.findall(r"\['([^']+)', '([^']*)'\]", p.read_text(encoding='utf-8'))) if p.exists() else {}
        d[carte] = valeur
        txt = ("// Généré par tools/amazing_faces.py : ne pas modifier à la main.\n// Holo « amazing » des cartes dont les calques sont relevés d'office (tools/calques_auto.py) : "
               "« carte#rareté » → couleur, couleur claire, lettres, point de fuite, couleur du décor (voir AMAZING dans js/app.js).\n'use strict';\n\nconst AMAZING_AUTO = [\n"
               + ''.join(f"  ['{k}', '{v}'],\n" for k, v in sorted(d.items())) + '];\n')
        tmp = p.with_suffix('.tmp')
        tmp.write_text(txt, encoding='utf-8', newline='\n')
        os.replace(tmp, p)
    finally:
        try:
            os.unlink(verrou)
        except OSError:
            pass


FOND_SEUL = False  # (--fond : n'écrit que la gravure du fond et son foil, les autres masques restent tels quels)


def main():
    global FOND_SEUL
    ap = argparse.ArgumentParser()
    ap.add_argument('--fond', action='store_true', help='ne refait que la gravure du fond (gravure, gravure-foil)')
    ap.add_argument('cartes', nargs='*', help='cartes à faire (toutes par défaut) : clé de CARTES ou « <carte>(<r>) »')
    ap.add_argument('--refaire', action='store_true', help='relit les scans (recalage, gravure)')
    args = ap.parse_args()
    FOND_SEUL = args.fond
    am.doux()
    for c in args.cartes or CARTES:
        if len(args.cartes) > 1:
            # (en lot : une carte qui échoue n'arrête pas les autres)
            try:
                fais(cle(c), args.refaire)
            except Exception:
                import traceback
                print(f'ERREUR {c}')
                traceback.print_exc()
            sys.stdout.flush()
        else:
            fais(cle(c), args.refaire)


def cle(c):
    """La clé de CARTES d'une carte donnée par son nom de fichier, « <carte>(<r>) » (l'outil des masques relance ainsi
    le holo de la carte quand on enregistre ses calques) ; une clé est rendue telle quelle."""
    m = re.fullmatch(r'(.+)\((\d)\)', c)
    if not m:
        return c
    for k, e in CARTES.items():
        if k.split('#')[0] == m[1] and e['r'] == int(m[2]):
            return k
    raise SystemExit(f'{c} : pas dans CARTES')


if __name__ == '__main__':
    main()
