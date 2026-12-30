"""paket_cevaplari.json -> veri/siirler_v2.csv. Kullanım: python 06_cevaplari_isle.py [json yolu]

Yarım cevapla da çalışır: cevaplanmayan şiirin eski etiketi kalır, etiket_kaynagi sütununda görünür.
"""
import json
import re
import sys
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score

KOK = Path(__file__).resolve().parent.parent
sys.stdout.reconfigure(encoding="utf-8")
adaylar = [*KOK.glob("paket_cevaplari*.json"), *(Path.home() / "Downloads").glob("paket_cevaplari*.json")]
if len(sys.argv) < 2 and not adaylar:
    sys.exit("paket_cevaplari.json bulunamadı.")
yol = Path(sys.argv[1]) if len(sys.argv) > 1 else max(adaylar, key=lambda p: p.stat().st_mtime)
print("Okunan:", yol)
cikti = Path(sys.argv[2]) if len(sys.argv) > 2 else KOK / "veri" / "siirler_v2.csv"
kucuk = lambda t: str(t).replace("İ", "i").replace("I", "ı").lower()
sade = lambda t: re.sub(r"\W+", "", kucuk(t))

d = pd.read_csv(KOK / "veri" / "siirler_onarilmis.csv", encoding="utf-8-sig", keep_default_na=False)
k = pd.read_csv(KOK / "veri" / "paket_anahtari.csv", encoding="utf-8-sig", dtype=str)
temalar = {sade(x): x for x in d.yeni_etiket[d.split == "train"].unique()}
pak = dict(zip(k.no, k.paket))
c = {}
for p, metin in json.loads(yol.read_text(encoding="utf-8")).items():
    for satir in metin.splitlines():
        s = [x.strip() for x in re.sub(r"^[\s|`*]+", "", satir).split("|")]
        no = re.match(r"S\d{4,5}\b", s[0])
        if len(s) < 4 or not no or pak.get(no[0]) != p or sade(s[1]) not in temalar:
            continue
        iki = temalar.get(sade(s[2]), "")
        if not iki and sade(s[2]) not in ("", "yok"):
            continue
        ana = temalar[sade(s[1])]
        c[no[0]] = (ana, iki if iki != ana else "", "|".join(s[3:]))
k["ana"], k["iki"], k["dayanak"] = [k.no.map(lambda n: c.get(n, (None, "", ""))[i]) for i in range(3)]
m = k.drop(columns="split").merge(d, on="siir_id")
m = m[m.ana.notna()]
if m.empty:
    sys.exit("Dosyada okunabilen cevap yok.")
m["alinti"] = [len(sade(x)) >= 6 and sade(x) in sade("Başlık: " + b + t) for x, b, t in zip(m.dayanak, m.siir_baslik, m.siir_metni)]
for b in ("test", "train", "val"):
    print(f"{b:6s} cevaplanan {(m.split == b).sum()}/{(k.split == b).sum()}")

# sınıflandırıcı izi: eski etiketlerle eğitilen TF-IDF (şiirin kendisini görmeden), değişen etiketleri olağandışı iyi bilmemeli
eg = d[d.split == "train"].reset_index(drop=True)
birles = lambda x: (x.siir_baslik + " " + x.siir_metni).map(kucuk)
v = TfidfVectorizer(sublinear_tf=True, min_df=2, ngram_range=(1, 2), max_features=100000)
X, kat = v.fit_transform(birles(eg)), eg.index % 5
tahmin, dis = {}, m[m.split != "train"]
for i in range(5):
    model = LogisticRegression(C=3, max_iter=300).fit(X[kat != i], eg.yeni_etiket[kat != i])
    tahmin.update(zip(eg.siir_id[kat == i], model.predict(X[kat == i])))
    if i == 0 and len(dis):
        tahmin.update(zip(dis.siir_id, model.predict(v.transform(birles(dis)))))
m["tahmin"] = m.siir_id.map(tahmin)
deg = m[m.ana != m.yeni_etiket]
print(f"\nDayanak şiirde geçiyor: {m.alinti.mean():.0%} (en az %90 olmalı)")
print(f"Değişen {len(deg)} etikette TF-IDF ile aynı: {(deg.tahmin == deg.ana).mean():.0%} (en çok %70 olmalı; şüpheli dosyada %97'ydi)")
print(f"Eski etiketle uyum: {(m.ana == m.yeni_etiket).mean():.0%} | ikinci teması olan: {(m.iki != '').mean():.0%}")
g = m.groupby("paket").agg(siir=("no", "size"), alinti=("alinti", "mean"), uyum=("ana", lambda x: (x == m.loc[x.index, "yeni_etiket"]).mean()))
z = deg.assign(iz=deg.tahmin == deg.ana).groupby("paket").iz.agg(["mean", "size"])
kotu = sorted(set(g.index[g.alinti < .9]) | set(z.index[(z["mean"] > .7) & (z["size"] >= 15)]), key=int)
print("Yeniden yapılması gereken paketler:", ", ".join(kotu) or "yok")

# kör testteki cevaplarla tekrar tutarlılığı
e = {}
for p in (1, 2, 3):
    y = KOK / "hydrogen_test" / f"yanit_{p}.txt"
    for x in re.finditer(r"^(T\d{3}) \| ([^|]+) \|", y.read_text(encoding="utf-8-sig") if y.exists() else "", flags=re.M):
        e[x[1]] = x[2].strip()
t = pd.read_csv(KOK / "hydrogen_test" / "ANAHTAR_GONDERME.csv", encoding="utf-8-sig")
t = t.assign(ilk=t.no.map(e))[["siir_id", "ilk"]].dropna().merge(m[["siir_id", "ana", "iki"]], on="siir_id")
if len(t) >= 20:
    print(f"Tekrar tutarlılığı (kör testte de olan {len(t)} şiir): ana tema {(t.ilk == t.ana).mean():.0%}, "
          f"ana veya ikinci {((t.ilk == t.ana) | (t.ilk == t.iki)).mean():.0%}, kappa {cohen_kappa_score(t.ilk, t.ana):.2f}")

m = m[~m.paket.isin(kotu)].set_index("siir_id")
d["etiket_v1"] = d.yeni_etiket
d["yeni_etiket"] = d.siir_id.map(m.ana).fillna(d.yeni_etiket)
d["ikinci_etiket"] = d.siir_id.map(m.iki).fillna("")
d["etiket_kaynagi"] = d.siir_id.isin(m.index).map({True: "hydrogen_v2", False: "eski"})
uz = d.siir_metni.str.len()
# 100'den kısa: çoğu iki şairin beyitleri; 1.200'den uzun: model sonunu göremez (girdi ilk 1.200 karakter)
d["kapsamda"] = (uz.between(100, 1200) & d.split.isin(["train", "val", "test"])).astype(int)
d.to_csv(cikti, index=False, encoding="utf-8-sig")
print(f"\nYazıldı: {cikti} | değişen ana etiket {(d.yeni_etiket != d.etiket_v1).sum()}")
