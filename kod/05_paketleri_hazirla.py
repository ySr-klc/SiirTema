"""Kapsamdaki bütün şiirler -> siir_paketleri.html (100'er şiirlik paketler).

Grup sırası değiştirilmemeli: 1-60 numaralı paketlerin içeriği buna bağlı.

Eski etiketler ve şair adları sayfaya konmaz. Numara-şiir eşlemesi veri/paket_anahtari.csv dosyasındadır.
"""
import json
import re
from pathlib import Path

import pandas as pd

KOK = Path(__file__).resolve().parent.parent
MAX_KARAKTER, MIN_KIRPIK, BOY = 1500, 100, 100
sade = lambda t: re.sub(r"\W+", "", str(t).replace("İ", "i").replace("I", "ı").lower())

d = pd.read_csv(KOK / "veri" / "siirler_onarilmis.csv", encoding="utf-8-sig", keep_default_na=False)
a = pd.read_csv(KOK / "veri" / "etiketler_api.csv")
a = a[a.yeni_etiket.notna()]
d["api"] = (d.sair.map(sade) + "|" + d.siir_metni.map(sade)).isin(set(a.sair.map(sade) + "|" + a.siir_metni.map(sade)))
uz = d.siir_metni.str.len()
d = d[d.split.isin(["train", "val", "test"]) & (uz <= MAX_KARAKTER) & ~((d.kirpik == 1) & (uz < MIN_KIRPIK))]

gruplar = [("Test", d[d.split == "test"]),
           ("Eğitim 1", d[(d.split == "train") & d.api]),
           ("Doğrulama 1", d[(d.split == "val") & d.api]),
           ("Eğitim 2", d[(d.split == "train") & ~d.api]),
           ("Doğrulama 2", d[(d.split == "val") & ~d.api])]
paketler, anahtar, no, pno = [], [], 0, 0
for ad, g in gruplar:
    g = g.sample(frac=1, random_state=42)
    sinir = list(range(0, len(g), BOY)) + [len(g)]
    if len(sinir) > 2 and sinir[-1] - sinir[-2] < 20:      # birkaç şiirlik artık paket olmasın
        del sinir[-2]
    for i, j in zip(sinir, sinir[1:]):
        pno += 1
        siir = {}
        for r in g.iloc[i:j].itertuples():
            no += 1
            siir[f"S{no:04d}"] = f"Başlık: {r.siir_baslik.strip()}\n{r.siir_metni.strip()}"
            anahtar.append((f"S{no:04d}", str(pno), r.split, r.siir_id))
        paketler.append(dict(no=str(pno), grup=f"{ad} ({len(g):,})".replace(",", "."), siir=siir))

html = (KOK / "etiketleme" / "sablon.html").read_text(encoding="utf-8")
temalar = [t for t in re.findall(r'^\s*\["([^"]+)","([^"]+)"\]', html, flags=re.M) if not t[0].startswith("Hiçbiri")]
assert len(temalar) == 9
PROMPT = """Aşağıda {adet} Türkçe şiir var. Her şiiri baştan sona kendin oku ve temasını belirle.

TEMALAR
""" + "\n".join(f"- {ad}: {ac}" for ad, ac in temalar) + """

KURALLAR
- Kod yazma, kod çalıştırma. Anahtar kelime listesi, betik veya sınıflandırma modeli kullanma. Her kararı şiiri okuyarak ver.
- Temayı tek tek kelimelere göre değil, şiirin bütününün ne anlattığına göre seç. Örneğin "sevmek" geçen her şiir aşk şiiri değildir.
- Şairi tanısan bile kararını yalnızca verilen metne göre ver.
- ANA TEMA: şiirin en baskın teması. Her şiir için tam olarak bir tane.
- İKİNCİ TEMA: yalnızca şiirde ana tema kadar güçlü, okurun rahatlıkla ana tema diyebileceği ikinci bir tema varsa yaz. Yoksa "-" yaz. Kararsızlığını gizlemek için kullanma.
- Tema adlarını yukarıdaki listeden aynen kopyala.
- DAYANAK: ana temayı en iyi gösteren 3-8 ardışık kelimeyi şiirden birebir kopyala. Değiştirme, özetleme, uydurma.
- Hiçbir şiiri atlama. Yetişemezsen kısaltma yapma; dur ve "devam" yazmamı bekle.

ÇIKTI
Yalnızca bir kod bloğunda, her şiir için bir satır, başka açıklama olmadan:
NO | ANA TEMA | İKİNCİ TEMA | DAYANAK

ŞİİRLER
"""
veri = json.dumps(dict(temalar=[t for t, _ in temalar], prompt=PROMPT, paketler=paketler), ensure_ascii=False).replace("</", "<\\/")
sablon = (KOK / "etiketleme" / "paket_sablon.html").read_text(encoding="utf-8")
assert sablon.count("/*VERI*/null") == 1
(KOK / "siir_paketleri.html").write_text(sablon.replace("/*VERI*/null", veri), encoding="utf-8")
k = pd.DataFrame(anahtar, columns=["no", "paket", "split", "siir_id"])
assert k.siir_id.is_unique
k.to_csv(KOK / "veri" / "paket_anahtari.csv", index=False, encoding="utf-8-sig")
print(k.groupby("split", sort=False).agg(siir=("no", "size"), paket=("paket", "nunique")), len(paketler), "paket")
