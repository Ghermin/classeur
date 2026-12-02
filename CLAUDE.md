# Bored Dev Playground

Ce projet fait partie du Bored Dev Playground : https://ghermin.github.io/ (repo `Ghermin/Ghermin.github.io`, en local `../bored-dev-playground`).
Sa page GitHub (https://ghermin.github.io/classeur/, `index.html` : la page est l'appli elle-même) suit le kit commun du playground. Le repo s'appelle `Ghermin/classeur` ; le dossier local, `classeur-tcg`.

Avant de modifier la page ou le style, se demander si le changement est local ou global :

- **Global** (bandeau, cartes, boutons, puces, pied de page, couleurs neutres, comportement clair / sombre…) : ne pas le faire ici. `css/playground.css` est une copie de `kit/playground.css` du playground : modifier le kit là-bas, lancer `sh kit/sync.sh`, puis commiter dans chaque projet.
- **Local** (couleurs du projet) : le faire dans la page, en redéfinissant les variables `--pg-*` après le kit.
- Si le nom, la description, les tags, l'icône ou l'adresse du projet changent, mettre à jour sa carte dans `index.html` du playground.
- Icônes (favicons, icônes de la PWA, logo de la page) : générées par le playground à partir de `brand/icons/classeur.svg` (`node build.js classeur` dans `brand/`). Ne pas les redessiner ici : modifier le SVG là-bas, relancer, puis commiter dans les deux repos.

À garder sur la page : le bandeau `pg-strip` qui ramène au playground, le lien discret `pg-sig` en pied de page, le thème clair / sombre automatique, le responsive (pas de défilement horizontal sur mobile), les 2 polices du playground et aucune autre (Bricolage Grotesque via `--pg-font` du kit, JetBrains Mono via `--pg-mono`), les couleurs du dégradé de son icône (`--pg-accent` / `--pg-accent-2`) sans autre couleur décorative. Les reflets holo, or et arc-en-ciel des cartes portent un sens (la finition de la rareté) : ils restent.

Le bandeau est caché dans la PWA installée ; si un fichier change, augmenter `CACHE` dans `sw.js`. La CSP de `index.html` autorise le script du bandeau par son empreinte : le modifier = recalculer les empreintes.

## L'appli

- Cartes **physiques** Genius Invokation TCG (Shining Soul, Chine), pas le mode de jeu dans Genshin Impact. Seulement les boosters et les promos, en raretés R1 à R4 : pas les decks de démarrage (séries GCGxxS, rareté 0).
- Le catalogue est la seule source des cartes : `js/catalog.js`, généré par `node tools/catalogue.mjs` (Node 18+) depuis la liste communautaire publique (Google Sheets) ; `--frais` la retélécharge. Éléments des personnages : `tools/elements.json` (`--noms` liste ceux qui manquent). Pas d'ajout ni de modification de carte dans l'appli, pas de lien vers d'autres sites de cartes.
- Images des cartes incluses dans `img/<série>/<numéro>(<rareté>).webp` (430 px, ~65 Mo), converties par `python tools/images.py <dossier de PNG>` (Pillow), qui écrit aussi la liste `js/images.js`. Ce sont des images officielles (HoYoverse / Shining Soul), publiées avec la page par choix (décidé le 2026-12-02) : la licence MIT du repo ne couvre que le code, pas ces images. En cas de demande de retrait, les enlever (et de l'historique). Pas d'import ni de photo par l'utilisateur.
- Collection dans `localStorage` : une coche par carte et par rareté (pas de quantité), export / import JSON. Dans la fiche d'une carte, ses raretés sur une ligne : la carte en petit, R1 à R4 (sans nom), la coche.
- Effets de brillance par rareté dans `css/style.css`, calés sur des photos de vraies cartes (annonces eBay en lumière directe) et la fiche des finitions de Shining Soul : R1 holo « verre irisé » discret ; R2 grain scintillant fin et argenté + filet du cadre irisé ; R3 arc-en-ciel à points prismatiques, encre blanche, dorure à chaud ; R4 comme R3, avec une texture propre à chaque carte et une dorure plus marquée. Ils s'allument avec l'inclinaison (`--hyp`) ; les variables de lumière sont déclarées en `@property` pour revenir en douceur.
- Masques par carte R3 / R4, générés par `python tools/masques.py` (après `tools/images.py` ; `--refaire` pour tout refaire, `--apercu` pour vérifier) : `.m.webp` où se pose le holo (fond et zones sombres métallisés, personnage mat ; en R4 les vêtements clairs brillent aussi), `.f.webp` où se pose la dorure (pixels dorés du bandeau du nom et, sur les personnages, de la goutte des PV ; jamais le coût des cartes action). La forme du bandeau et de la goutte vient de toutes les cartes d'un même gabarit, pour ne pas prendre un fond jaune pour de l'or.
- Textures des R4 (逆向纹) : différentes d'une carte à l'autre (lignes à un certain angle, ondes concentriques, losanges, damier, paillettes). Relevées carte par carte dans `js/textures.js` ; celles qu'on n'a pas encore vues en photo prennent des lignes à 45°. En ajouter une : une ligne dans ce fichier.
- Service worker : `CACHE` pour les fichiers de l'appli, `IMG` pour les images et les masques (gardés d'une version à l'autre) ; changer le nom de `IMG` si des images ou des masques changent.
