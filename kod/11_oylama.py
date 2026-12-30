"""siirler_v2.csv + Claude hakem cevapları -> siirler_v3.csv (yalnız EĞİTİM etiketleri oylanır; test ve doğrulama aynen kalır).

etiket_son: iki oy alan tema, üçü farklıysa Hydrogen'in son etiketi. uzlasi: ayni / hydrogen / eski / yok. agirlik: uzlaşma yoksa 0.5.
"""
import json
import re
import sys
from pathlib import Path

import pandas as pd

KOK = Path(__file__).resolve().parent.parent
sys.stdout.reconfigure(encoding="utf-8")
d = pd.read_csv(KOK / "veri" / "siirler_v2.csv", encoding="utf-8-sig", keep_default_na=False)
k = pd.read_csv(KOK / "veri" / "hakem_anahtari.csv", encoding="utf-8-sig").set_index("no").siir_id
c = {}
for metin in json.loads((KOK / "veri" / "hakem_claude" / "hakem_cevaplari.json").read_text(encoding="utf-8")).values():
    for s in metin.splitlines():
        x = [i.strip() for i in s.split("|")]
        if len(x) > 3 and re.fullmatch(r"S\d{4,5}", x[0]):
            c[k[x[0]]] = (x[1], x[2] if x[2] in set(d.yeni_etiket) else "")
assert set(c) == set(k) and {v[0] for v in c.values()} <= set(d.yeni_etiket)
d["claude_etiketi"] = d.siir_id.map(lambda i: c.get(i, ("", ""))[0])
d["claude_ikinci"] = d.siir_id.map(lambda i: c.get(i, ("", ""))[1])
oy = d.claude_etiketi != ""
assert set(d.split[oy]) == {"train"}
d["uzlasi"] = "ayni"
d.loc[d.yeni_etiket != d.etiket_v1, "uzlasi"] = "oylanmadi"
d.loc[oy, "uzlasi"] = "yok"
d.loc[oy & (d.claude_etiketi == d.yeni_etiket), "uzlasi"] = "hydrogen"
d.loc[oy & (d.claude_etiketi == d.etiket_v1), "uzlasi"] = "eski"
d["etiket_son"] = d.etiket_v1.where(d.uzlasi == "eski", d.yeni_etiket)
d["agirlik"] = (d.uzlasi == "yok").map({True: .5, False: 1.})
d.to_csv(KOK / "veri" / "siirler_v3.csv", index=False, encoding="utf-8-sig")
e = d[d.kapsamda == 1]
print(pd.crosstab(e.uzlasi, e.split), "\n", e[e.split == "train"].etiket_son.value_counts().to_string())
