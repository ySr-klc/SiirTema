"""Şairleri 5 dengeli gruba böler ve farklı şair adıyla kayıtlı (neredeyse) aynı şiirleri işaretler.
Çıktı: veri/katlar.csv (siir_id, sair, kat, benzer). Model sonucuna bakılmaz; yalnız şair, tema ve metin kullanılır."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

KAT, BENZERLIK = 5, 0.6
KOK = Path(__file__).resolve().parent.parent
d = pd.read_csv(KOK / "veri/siirler_v3.csv", encoding="utf-8-sig", keep_default_na=False)
d = d[(d.kapsamda == 1) & d.split.isin(["train", "val", "test"]) & ~((d.split == "train") & (d.train_kullan == 0))].reset_index(drop=True)

# En kalabalık şairden başlayarak her şairi, tema ve şiir sayısı dengesini en az bozan gruba koy.
S = pd.crosstab(d.sair, d.yeni_etiket)
S["toplam"] = S.sum(axis=1)
S = S.sort_values("toplam", ascending=False, kind="stable")
hedef, yuk, kat = S.sum().to_numpy() / KAT, np.zeros((KAT, S.shape[1])), {}
for sair, v in zip(S.index, S.to_numpy()):
    bedel = [(((yuk[k] + v) / hedef) ** 2 - (yuk[k] / hedef) ** 2).sum() for k in range(KAT)]
    kat[sair] = int(np.argmin(bedel))
    yuk[kat[sair]] += v
d["kat"] = d.sair.map(kat) + 1

X = TfidfVectorizer(analyzer="char_wb", ngram_range=(4, 5), min_df=2, sublinear_tf=True, dtype=np.float32).fit_transform(
    d.siir_metni.str.replace("İ", "i").str.replace("I", "ı").str.lower())
benzer = [set() for _ in range(len(d))]
sair = d.sair.to_numpy()
for i in range(0, len(d), 1000):
    q = (X[i:i + 1000] @ X.T).tocoo()
    for a, b in zip(q.row[q.data > BENZERLIK] + i, q.col[q.data > BENZERLIK]):
        if sair[a] != sair[b]:
            benzer[a].add(b); benzer[b].add(a)
d["benzer"] = [" ".join(d.siir_id[sorted(b)]) for b in benzer]

cikti = KOK / "veri/katlar.csv"
d[["siir_id", "sair", "kat", "benzer"]].to_csv(cikti, index=False, encoding="utf-8-sig")
print(pd.crosstab(d.yeni_etiket, d.kat, margins=True))
print("şair:", d.groupby("kat").sair.nunique().to_dict(), "| en kalabalık şairin payı:", {k: f"{g.sair.value_counts(normalize=True).iloc[0]:.0%} {g.sair.value_counts().index[0]}" for k, g in d.groupby("kat")})
kt = d.kat.to_numpy()
print("her turda eğitimden çıkacak benzer şiir:", {k: len({b for a in np.flatnonzero(kt == k) for b in benzer[a] if kt[b] != k}) for k in range(1, KAT + 1)})
sp = d.split.to_numpy()
print("eski bölmede eğitimde benzeri olan test şiiri:", sum(any(sp[b] == "train" for b in benzer[a]) for a in np.flatnonzero(sp == "test")))
