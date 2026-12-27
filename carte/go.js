// Page d'une carte (écrite par tools/apercus.mjs) : elle ne sert qu'à l'aperçu du lien. On ouvre la carte dans le classeur.
location.replace('../?carte=' + encodeURIComponent(location.pathname.split('/').pop().replace(/\.html$/, '')));
