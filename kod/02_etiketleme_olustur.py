"""veri/siirler_onarilmis.csv + etiketleme/sablon.html -> etiketleme.html

Şair adı ve LLM etiketi HTML'e bilerek konmaz; etiketleyici bunları kaynak kodda bile göremez.
Sıra sabittir: ilk 20 şiir iki etiketleyicide de aynı pilot settir.
"""
import json
import random
from pathlib import Path

import pandas as pd

KOK = Path(__file__).resolve().parent.parent
PILOT = 20

df = pd.read_csv(KOK / "veri" / "siirler_onarilmis.csv", encoding="utf-8-sig", keep_default_na=False)
gold = df[df.gold == 1]
idler = gold.siir_id.tolist()
random.Random(42).shuffle(idler)
ortak = set(gold.siir_id[gold.gold_cift == 1])
pilot = [i for i in idler if i in ortak][:PILOT]
sira = pilot + [i for i in idler if i not in pilot]
assert len(sira) == len(set(sira)) == len(gold)

g = gold.set_index("siir_id")
veri = [
    dict(id=i, baslik=g.siir_baslik[i], metin=g.siir_metni[i],
         ortak=int(i in ortak), pilot=int(i in pilot), kirpik=int(g.kirpik[i]))
    for i in sira
]
# "<" kaçırılır ki bir şiir metni <script> etiketini kapatamasın.
gomulu = json.dumps(veri, ensure_ascii=False).replace("<", "\\u003c")
sablon = (KOK / "etiketleme" / "sablon.html").read_text(encoding="utf-8")
assert sablon.count("/*VERI*/[]") == 1
(KOK / "etiketleme.html").write_text(sablon.replace("/*VERI*/[]", gomulu), encoding="utf-8")
print(f"etiketleme.html: A={len(veri)}, B={len(ortak)}, pilot={len(pilot)}")
