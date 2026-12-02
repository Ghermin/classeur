// Texture du pelliculage de chaque carte R4 (逆向纹) : elle change d'une carte à l'autre.
// Relevée sur des photos de vraies cartes (annonces eBay en lumière directe, décembre 2026), carte par carte.
//   grille     petits carrés en damier                    (Sucrose)
//   lignes     fines lignes parallèles ; angle = direction du dégradé CSS (45deg = lignes « \ », 135deg = « / », 0deg = horizontales)
//   losanges   losanges concentriques                    (Albedo)
//   ondes      lignes courbes concentriques, autour d'un centre (x y en %)
//   paillettes points prismatiques
// Les R4 qui ne sont pas dans la liste (pas de photo assez nette trouvée) prennent la texture la plus
// courante, des lignes fines à 45°. Pour en ajouter une : une ligne ici, rien d'autre.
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
  'GCG01B-C014': ['lignes', '0deg'],      // Noelle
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
