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

- Cartes **physiques** Genius Invokation TCG (Shining Soul, Chine), pas le mode de jeu dans Genshin Impact.
- `js/catalog.js` est généré par `node tools/catalogue.mjs` (Node 18+) depuis la liste communautaire publique (Google Sheets) ; `--frais` la retélécharge. Éléments des personnages : `tools/elements.json` (`--noms` liste ceux qui manquent).
- Images des cartes incluses dans `img/<série>/<numéro>(<rareté>).webp` (430 px, ~120 Mo), converties par `python tools/images.py <dossier de PNG>` (Pillow), qui écrit aussi la liste `js/images.js`. Ce sont des images officielles (HoYoverse / Shining Soul), publiées avec la page par choix (décidé le 2026-12-02) : la licence MIT du repo ne couvre que le code, pas ces images. En cas de demande de retrait, les enlever (et de l'historique). Pas d'import ni de photo par l'utilisateur.
- Collection (coches, quantités, cartes ajoutées) dans `localStorage`, export / import JSON.
- Effets de brillance par rareté dans `css/style.css` (Lv1 holo discret, Lv2 micro-paillettes argentées, Lv3 holo arc-en-ciel à stries rayonnantes + dorure, Lv4 idem + texture tissée), calés sur des photos de vraies cartes. Ils s'allument avec l'inclinaison (`--hyp`) ; les variables de lumière sont déclarées en `@property` pour revenir en douceur. Sur les Lv3 / Lv4, le holo suit le dessin grâce à un masque par carte (`img/…(3).m.webp`, `(4).m.webp`, généré par `python tools/masques.py` après `tools/images.py`) : fond et zones sombres métallisés, personnage et blancs mats. Arc-en-ciel franc sur les cartes action, plutôt argenté derrière les personnages (`--hs`).
