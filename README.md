# Classeur TCG

Le classeur de tes cartes **physiques** Genius Invokation TCG (le jeu de cartes Genshin Impact imprimé par Shining Soul). Projet privé, à lancer en local.

- toutes les cartes des 5 boosters, des 40 decks de démarrage et des promos, rareté par rareté (Lv0 à Lv4) ;
- coche celles que tu as (et combien), filtre par série, deck, type, personnage, élément, rareté, possédées ou manquantes ;
- les images des cartes sont incluses et brillent selon leur finition (holo, paillettes, dorure, holo métallisé) ;
- tout reste sur l'appareil ; export / import en JSON pour sauvegarder ou changer d'appareil ;
- installable (PWA), marche hors ligne, téléphone et ordinateur.

Fan-made, non officiel, usage privé. Genshin Impact et Genius Invokation TCG appartiennent à HoYoverse, les cartes physiques sont éditées par Shining Soul ; les images des cartes (`img/`) sont les leurs : ne pas publier ce repo.

Images : à partir d'un dossier de PNG nommés `GCG01B-C006(4).png`… (Pillow requis) :

```bash
python tools/images.py "C:/chemin/vers/images"
```

Liste des cartes : liste communautaire publique (noms anglais non officiels), régénérée avec :

```bash
node tools/catalogue.mjs --frais
```

Pour la lancer en local :

```bash
python -m http.server 5190
```

Puis ouvrir http://localhost:5190/.
