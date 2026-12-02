# Classeur TCG

Projet **privé** : il n'est pas sur le Bored Dev Playground (pas de carte dans `../bored-dev-playground`, pas de page publique). Ne pas l'y ajouter sans qu'on le demande.
La page (`index.html`, la page est l'appli elle-même) reprend quand même le kit commun du playground.

Avant de modifier la page ou le style, se demander si le changement est local ou global :

- **Global** (bandeau, cartes, boutons, puces, pied de page, couleurs neutres, comportement clair / sombre…) : ne pas le faire ici. `css/playground.css` est une copie de `kit/playground.css` du playground : modifier le kit là-bas, lancer `sh kit/sync.sh`, puis commiter dans chaque projet.
- **Local** (couleurs du projet) : le faire dans la page, en redéfinissant les variables `--pg-*` après le kit.
- Icônes (favicons, icônes de la PWA) : générées une fois avec l'outil du playground (`brand/build.js`) à partir de `icons/icon.svg`. Le projet n'est pas dans ses `TARGETS` : pour les refaire, l'y ajouter le temps de lancer `node build.js classeur-tcg`, puis l'enlever.

À garder sur la page : le bandeau `pg-strip` qui ramène au playground, le thème clair / sombre automatique, le responsive (pas de défilement horizontal sur mobile), les 2 polices du playground et aucune autre (Bricolage Grotesque via `--pg-font` du kit, JetBrains Mono via `--pg-mono`), les couleurs du dégradé de son icône (`--pg-accent` / `--pg-accent-2`) sans autre couleur décorative. Les reflets holo, or et arc-en-ciel des cartes portent un sens (la finition de la rareté) : ils restent.

Le bandeau est caché dans la PWA installée ; si un fichier change, augmenter `CACHE` dans `sw.js`. La CSP de `index.html` autorise le script du bandeau par son empreinte : le modifier = recalculer les empreintes.

## L'appli

- Cartes **physiques** Genius Invokation TCG (Shining Soul, Chine), pas le mode de jeu dans Genshin Impact.
- `js/catalog.js` est généré par `node tools/catalogue.mjs` (Node 18+) depuis la liste communautaire publique (Google Sheets) ; `--frais` la retélécharge. Éléments des personnages : `tools/elements.json` (`--noms` liste ceux qui manquent).
- Images des cartes incluses dans `img/<série>/<numéro>(<rareté>).webp` (430 px, ~110 Mo), converties par `python tools/images.py <dossier de PNG>` (Pillow), qui écrit aussi la liste `js/images.js`. Ce sont des images officielles (HoYoverse / Shining Soul) : usage privé, ne jamais publier ce repo ni l'héberger publiquement (GitHub Pages est public même depuis un repo privé). Pas d'import ni de photo par l'utilisateur.
- Collection (coches, quantités, cartes ajoutées) dans `localStorage`, export / import JSON.
- Effets de brillance par rareté dans `css/style.css` (Lv1 holo discret, Lv2 micro-paillettes argentées, Lv3 holo arc-en-ciel à stries rayonnantes + dorure, Lv4 idem + texture tissée), calés sur des photos de vraies cartes. Ils s'allument avec l'inclinaison (`--hyp`) ; les variables de lumière sont déclarées en `@property` pour revenir en douceur. Sur les Lv3 / Lv4, le holo suit le dessin grâce à un masque par carte (`img/…(3).m.webp`, `(4).m.webp`, généré par `python tools/masques.py` après `tools/images.py`) : fond et zones sombres métallisés, personnage et blancs mats. Arc-en-ciel franc sur les cartes action, plutôt argenté derrière les personnages (`--hs`).
