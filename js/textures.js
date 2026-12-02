// Texture du pelliculage des cartes R3 et R4 (逆向纹) : elle change d'une carte à l'autre.
// Relevée sur des photos de vraies cartes (annonces eBay en lumière directe, décembre 2026), carte par carte.
//   grille     petits carrés en damier                    (Sucrose)
//   lignes     fines lignes parallèles ; angle = direction du dégradé CSS (45deg = lignes « \ », 135deg = « / », 0deg = horizontales)
//   losanges   losanges concentriques                    (Albedo)
//   ondes      lignes courbes concentriques, autour d'un centre (x y en %)
//   paillettes points prismatiques
//   chevrons   petits zigzags serrés, en arêtes de poisson
// Deuxième valeur facultative pour grille, losanges, paillettes et chevrons : la taille du motif (1 = normale).
// Une carte a la même texture en R3 et en R4 (la R4 ajoute la profondeur : le personnage ressort) : une seule liste.
// Les cartes qui n'y sont pas (pas de photo assez nette trouvée) en reçoivent une estimée, différente d'une carte à
// l'autre mais toujours la même pour une carte (tirée de son numéro, dans les proportions relevées sur les photos).
// Pour fixer la vraie : une ligne ici, rien d'autre.
'use strict';

const TEXTURES = {
  'GCG01B-C003': ['lignes', '45deg'],     // Kamisato Ayaka
  'GCG01B-C004': ['ondes', '60% 30%'],    // Barbara
  'GCG01B-C005': ['paillettes'],          // Mona
  'GCG01B-C006': ['lignes', '45deg'],     // Diluc
  'GCG01B-C007': ['ondes', '40% 55%'],    // Xiangling
  'GCG01B-C009': ['lignes', '50deg'],     // Kujou Sara
  'GCG01B-C010': ['paillettes'],          // Lisa
  'GCG01B-C011': ['grille'],              // Sucrose
  'GCG01B-C012': ['ondes', '30% 40%'],    // Jean
  'GCG01B-C013': ['paillettes'],          // Ningguang
  'GCG01B-C014': ['chevrons'],            // Noelle (photo de la R3 ; de loin, des lignes horizontales)
  'GCG01B-C015': ['lignes', '150deg'],    // Collei
  'GCG02B-C019': ['lignes', '0deg'],      // Diona
  'GCG02B-C021': ['lignes', '45deg'],     // Eula
  'GCG02B-C023': ['ondes', '50% 45%'],    // Sangonomiya Kokomi
  'GCG02B-C026': ['ondes', '45% 30%'],    // Hu Tao
  'GCG02B-C028': ['paillettes'],          // Venti
  'GCG02B-C031': ['losanges'],            // Albedo
  'GCG02B-C032': ['ondes', '35% 25%'],    // Yaoyao
  'GCG02B-C033': ['lignes', '10deg'],     // Baizhu
  'GCG03B-C038': ['ondes', '70% 35%'],    // Tartaglia
  'GCG04B-C056': ['lignes', '135deg'],    // Layla
};

// Texture d'une carte : la relevée, sinon une estimée (stable : dépend seulement du numéro).
function textureOf(id) {
  if (TEXTURES[id]) return TEXTURES[id];
  let h = 2166136261;
  for (const ch of id) h = Math.imul(h ^ ch.charCodeAt(0), 16777619) >>> 0;
  const pick = (list) => list[(h = Math.imul(h ^ (h >>> 15), 2246822519) >>> 0) % list.length];
  const kind = pick(['lignes', 'lignes', 'lignes', 'lignes', 'ondes', 'ondes', 'ondes', 'paillettes', 'paillettes', 'losanges', 'grille', 'chevrons']);
  if (kind === 'lignes') return [kind, `${pick([0, 15, 30, 45, 60, 75, 105, 120, 135, 150, 165])}deg`];
  if (kind === 'ondes') return [kind, `${pick([25, 35, 45, 55, 65, 75])}% ${pick([20, 30, 40, 50])}%`];
  return [kind, pick(['.7', '.85', '1', '1.2', '1.4'])]; // taille du motif
}
