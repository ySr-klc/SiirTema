"""hydrogen_test/yanit_1..3.txt dosyalarını denetler. Kullanım: python 04_hydrogen_kontrol.py [klasör]"""
import re
import sys
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

KOK = Path(__file__).resolve().parent.parent
KLASOR = Path(sys.argv[1]) if len(sys.argv) > 1 else KOK / "hydrogen_test"
sys.stdout.reconfigure(encoding="utf-8")
kucuk = lambda t: str(t).replace("İ", "i").replace("I", "ı").lower()
sade = lambda t: re.sub(r"\W+", "", kucuk(t))

d = pd.read_csv(KOK / "veri" / "siirler_onarilmis.csv", encoding="utf-8-sig", keep_default_na=False)
k = pd.read_csv(KOK / "hydrogen_test" / "ANAHTAR_GONDERME.csv", encoding="utf-8-sig")
k = k.merge(d[["siir_id", "siir_baslik", "siir_metni"]], on="siir_id")
siniflar = {sade(x): x for x in k.yeni_etiket.unique()}

satirlar, bozuk = {}, []
for p in (1, 2, 3):
    yol = KLASOR / f"yanit_{p}.txt"
    for satir in (yol.read_text(encoding="utf-8-sig") if yol.exists() else "").splitlines():
        m = re.match(r"^[\s|`*]*(T\d{3})[\s*`]*\|([^|]*)(?:\|(.*))?$", satir)
        if not m:
            continue
        tema = siniflar.get(sade(m[2]))
        if tema is None:
            bozuk.append(satir)
        else:
            satirlar[m[1]] = (tema, (m[3] or "").strip(" |`\"“”'"))
if not satirlar:
    sys.exit("Yanıt bulunamadı: yanit_1.txt, yanit_2.txt ve yanit_3.txt dosyalarına yapıştırıp kaydet.")
k["cevap"] = k.no.map(lambda n: satirlar.get(n, (None, ""))[0])
k["dayanak"] = k.no.map(lambda n: satirlar.get(n, (None, ""))[1])
print(f"Cevap: {k.cevap.notna().sum()}/300 | tanınmayan tema: {len(bozuk)} {bozuk[:3]}")
if k.cevap.isna().any():
    print("Eksikler:", k.no[k.cevap.isna()].tolist())
tam = k.cevap.notna().all()
c = k[k.cevap.notna()].copy()

c["alinti"] = [len(sade(x)) >= 8 and sade(x) in sade(b + m) for x, b, m in zip(c.dayanak, c.siir_baslik, c.siir_metni)]
alinti = c.alinti.mean()
print(f"\n1) Dayanak şiirde birebir geçiyor: {alinti:.0%}")

h, a = c[c.kaynak == "hydrogen"], c[c.kaynak == "api"]
kendi = (h.cevap == h.yeni_etiket).mean()
hata = 1.96 * (kendi * (1 - kendi) / max(len(h), 1)) ** .5
print(f"2) Hydrogen'in kendi eski etiketiyle uyumu: {kendi:.0%} (±{hata:.0%}, n={len(h)})")
print(f"   API etiketiyle uyumu: {(a.cevap == a.yeni_etiket).mean():.0%} (n={len(a)})")

# 3) sınıflandırıcı izi: Hydrogen etiketleriyle eğitilen TF-IDF, değişen etiketleri olağandışı iyi bilmemeli
ap = pd.read_csv(KOK / "veri" / "etiketler_api.csv")
kaynak = dict(zip(ap.sair.map(sade) + "|" + ap.siir_metni.map(sade), ap.yeni_etiket.notna()))
eg = d[((d.sair.map(sade) + "|" + d.siir_metni.map(sade)).map(kaynak) == False) & ~d.siir_id.isin(k.siir_id) & d.yeni_etiket.isin(siniflar.values())]  # noqa: E712
birles = lambda x: (x.siir_baslik + " " + x.siir_metni).map(kucuk)
v = TfidfVectorizer(sublinear_tf=True, min_df=2, ngram_range=(1, 2), max_features=100000)
model = LogisticRegression(C=3, max_iter=300).fit(v.fit_transform(birles(eg)), eg.yeni_etiket)
a = a.assign(tahmin=model.predict(v.transform(birles(a))))
deg = a[a.cevap != a.yeni_etiket]
iz = (deg.tahmin == deg.cevap).mean() if len(deg) else 0
print(f"3) API'den farklı {len(deg)} cevapta TF-IDF ile aynı: {iz:.0%} (önceki şüpheli dosyada %97) | "
      f"tüm API şiirlerinde: yeni cevap {(a.tahmin == a.cevap).mean():.0%}, eski etiket {(a.tahmin == a.yeni_etiket).mean():.0%}")

print("\nPaket paket (yorgunluk veya kestirme var mı?)")
print(c.assign(uyum=c.cevap == c.yeni_etiket).groupby("paket")[["alinti", "uyum"]].mean().round(2))
print("\nTema sayıları"); print(pd.DataFrame({"eski": c.yeni_etiket.value_counts(), "cevap": c.cevap.value_counts()}).fillna(0).astype(int))

if not tam:
    karar = "EKSİK: önce bütün cevapları tamamla."
elif alinti < .9 or (len(deg) >= 15 and iz > .7):
    karar = "GEÇMEDİ: şiirler gerçekten okunmamış görünüyor."
elif kendi >= .8:
    karar = "GEÇTİ: kalan API şiirleri aynı yolla etiketlenebilir."
elif kendi >= .7:
    karar = "SINIRDA: farklı cevapları gözle inceleyip karar ver."
else:
    karar = "GEÇMEDİ: Hydrogen kendi eski etiketleriyle yeterince uyuşmuyor; hepsini tek kuralla baştan etiketlemek daha doğru."
print("\nKARAR:", karar)
c[c.cevap != c.yeni_etiket][["no", "kaynak", "siir_baslik", "yeni_etiket", "cevap", "dayanak", "siir_metni"]].to_csv(KLASOR / "farkli_cevaplar.csv", index=False, encoding="utf-8-sig")
