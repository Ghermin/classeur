// Envoi par lots à ezremove.ai (Text Remover), dans la page https://ezremove.ai/text-remover/ connectée, modèle V2
// coché. À coller une fois dans la page (console), puis :
//   ezSuite(["GCG01B-C003(3)", ...])  // liste donnée par : python tools/ezremove_lot.py suivantes N
//   ezEtat()                        // {carte: lien du résultat | "en cours" | "erreur: ..."} à donner à
//                                   // python tools/ezremove_lot.py recup <fichier.json>
// Une carte à la fois : l'image @2x est prise sur la page publiée du classeur, posée dans le champ de fichier de la
// page (comme un envoi à la main), puis on attend qu'un nouveau résultat (…/removetx/…/output/…) apparaisse.
// Le lot s'arrête à la première erreur (rien n'est renvoyé).
window.ezRes = window.ezRes || {};
// ezEtat : seulement ce qui n'est pas encore récupéré, liens raccourcis (« ~ », rallongé par recup).
window.ezEtat = () => JSON.stringify(Object.fromEntries(Object.entries(ezRes).filter(([k, v]) => v !== 'fait'))).replaceAll('https://pbs1.er2imgs.com/removetx/', '~');
// ezSuite : marque comme récupérés les résultats du lot précédent, puis lance le lot suivant.
window.ezSuite = (stems) => { for (const k in ezRes) if (ezRes[k].startsWith('http')) ezRes[k] = 'fait'; ezLot(stems); return 'lancé'; };
window.ezLot = async (stems) => {
  const outputs = () => new Set([...document.querySelectorAll('img')].map(i => i.src).filter(s => /\/removetx\/.*\/output\//.test(s)));
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  for (const stem of stems) {
    if (window.ezRes[stem]) continue; // déjà envoyée dans cette page
    window.ezRes[stem] = 'en cours';
    try {
      const v2 = [...document.querySelectorAll('input[type=radio]')].find(r => /Model V2/.test(r.parentElement.innerText));
      if (v2 && !v2.checked) throw new Error('modèle V2 pas coché');
      const before = outputs();
      const url = `https://ghermin.github.io/classeur/img/${stem.split('-')[0]}/${encodeURIComponent(stem + '@2x.webp')}`;
      const r = await fetch(url, { cache: 'reload' });
      if (!r.ok) throw new Error('image ' + r.status);
      const f = new File([await r.blob()], stem + '@2x.webp', { type: 'image/webp' });
      const dt = new DataTransfer(); dt.items.add(f);
      const inp = document.querySelector('input[type=file]');
      inp.files = dt.files; inp.dispatchEvent(new Event('change', { bubbles: true }));
      let got = null;
      for (let t = 0; t < 90 && !got; t++) {
        await sleep(2000);
        got = [...outputs()].find(s => !before.has(s));
      }
      if (!got) throw new Error('pas de résultat après 3 min');
      window.ezRes[stem] = got;
      await sleep(1500);
    } catch (e) {
      window.ezRes[stem] = 'erreur: ' + e.message;
      return;
    }
  }
};
'ok';
