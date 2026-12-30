"""neon_cevaplari.json -> veri/neon_etiketleri.csv ve kısa özet. Kullanım: python 14_neon_isle.py [json yolu]

Yarım cevapla da çalışır. Neon etiketleri eğitime karışmaz; yalnızca test şiirlerinde kıyas içindir.
"""
import json
import re
import sys
from pathlib import Path

import pandas as pd

KOK = Path(__file__).resolve().parent.parent
IND = Path.home() / "Downloads"
sys.stdout.reconfigure(encoding="utf-8")
adaylar = [*KOK.glob("neon_cevaplari*.json"), *IND.glob("neon_cevaplari*.json")]
if len(sys.argv) < 2 and not adaylar:
    sys.exit("neon_cevaplari.json bulunamadı.")
yol = Path(sys.argv[1]) if len(sys.argv) > 1 else max(adaylar, key=lambda p: p.stat().st_mtime)
print("Okunan:", yol)
sade = lambda t: re.sub(r"\W+", "", str(t).replace("İ", "i").replace("I", "ı").lower())

d = pd.read_csv(KOK / "veri" / "siirler_v3.csv", encoding="utf-8-sig", keep_default_na=False, dtype=str).set_index("siir_id")
k = pd.read_csv(KOK / "veri" / "neon_anahtari.csv", encoding="utf-8-sig", dtype=str)
temalar = {sade(x): x for x in d.yeni_etiket[d.kapsamda == "1"].unique()}
assert len(temalar) == 9
pak = dict(zip(k.no, k.paket))
c = {}
for p, metin in json.loads(yol.read_text(encoding="utf-8")).items():
    for satir in metin.splitlines():
        s = [x.strip() for x in re.sub(r"^[\s|`*]+", "", satir).split("|")]
        no = re.match(r"S\d{4,5}\b", s[0])
        if len(s) < 5 or not no or pak.get(no[0]) != p or sade(s[3]) not in ("emin", "emindeğilim"):
            continue
        ana = temalar.get(sade(s[1])) or ("Hiçbiri" if sade(s[1]).startswith("hiçbiri") else None)
        iki = temalar.get(sade(s[2]), "")
        if not ana or (not iki and sade(s[2]) not in ("", "yok")):
            continue
        c[no[0]] = (ana, iki if iki != ana else "", sade(s[3]) == "emin", "|".join(s[4:]))
if not c:
    sys.exit("Dosyada okunabilen cevap yok.")
m = k[k.no.isin(c)].copy()
m["neon"], m["neon_iki"], m["emin"], m["dayanak"] = zip(*m.no.map(c))
m = m.join(d[["siir_baslik", "siir_metni", "yeni_etiket", "ikinci_etiket", "etiket_v1"]], on="siir_id")
m["alinti"] = [len(sade(x)) >= 6 and sade(x) in sade("Başlık: " + b + t) for x, b, t in zip(m.dayanak, m.siir_baslik, m.siir_metni)]
m.drop(columns=["siir_baslik", "siir_metni"]).to_csv(KOK / "veri" / "neon_etiketleri.csv", index=False, encoding="utf-8-sig")

yuzde = lambda x: f"%{100 * x.mean():.0f} (n={len(x)})" if len(x) else "-"
ortus = lambda a1, a2, b1, b2: (a1 == b1) | (a1 == b2) | ((a2 != "") & ((a2 == b1) | (a2 == b2)))
print(f"Cevaplanan {len(m)}/{len(k)} şiir, paket {m.paket.nunique()}/{k.paket.nunique()}")
print(f"Dayanak şiirde geçiyor: {yuzde(m.alinti)} (en az %90 olmalı)")
print(f"Emin değilim: {yuzde(~m.emin)} | Hiçbiri: {(m.neon == 'Hiçbiri').sum()} | ikinci teması olan: {yuzde(m.neon_iki != '')}")
h = m.neon == m.yeni_etiket
print(f"\nHydrogen ile ana tema aynı: {yuzde(h)} | ana/ikinci örtüşüyor: {yuzde(ortus(m.neon, m.neon_iki, m.yeni_etiket, m.ikinci_etiket))}")
print(f"  Neon emin dediğinde {yuzde(h[m.emin])}, emin değilim dediğinde {yuzde(h[~m.emin])}")
zor = m.yeni_etiket != m.etiket_v1
print(f"  Emin değilim oranı: kolay şiirlerde {yuzde(~m.emin[~zor])}, zor şiirlerde (iki Hydrogen etiketi farklı) {yuzde(~m.emin[zor])}")
bozuk = m.groupby("paket").alinti.mean()
print("Yeniden yapılması gereken paketler:", ", ".join(sorted(bozuk.index[bozuk < .9], key=int)) or "yok")

# İnsan etiketleri (varsa): Neon, Hydrogen ve insanlar
for kisi in "AB":
    y = IND / f"gold_{kisi}.csv"
    if not y.exists():
        continue
    g = pd.read_csv(y, encoding="utf-8-sig", keep_default_na=False, dtype=str)
    g = g[g.birincil_tema != ""].merge(m, on="siir_id")
    if len(g):
        print(f"\nİnsan {kisi} ({len(g)} şiir): Neon ile ana tema {yuzde(g.birincil_tema == g.neon)}, Hydrogen ile {yuzde(g.birincil_tema == g.yeni_etiket)}")
if (IND / "gold_A.csv").exists() and (IND / "gold_B.csv").exists():
    a, b = (pd.read_csv(IND / f"gold_{x}.csv", encoding="utf-8-sig", keep_default_na=False, dtype=str) for x in "AB")
    ab = a.merge(b, on="siir_id", suffixes=("_a", "_b"))
    ab = ab[(ab.birincil_tema_a != "") & (ab.birincil_tema_b != "")].merge(m, on="siir_id")
    if len(ab):
        anlasan = ab.birincil_tema_a == ab.birincil_tema_b
        print(f"İki insan anlaştığında Neon emin değilim: {yuzde(~ab.emin[anlasan])}, anlaşamadığında: {yuzde(~ab.emin[~anlasan])}")
