"""300 şiirlik kör Hydrogen testi: 200 API etiketli + 100 daha önce Hydrogen'in etiketlediği şiir.

hydrogen_test/paket_1..3.txt : prompt + 100 şiir (sohbete yapıştırılacak)
hydrogen_test/ANAHTAR_GONDERME.csv : eski etiketler (Hydrogen'e verilmez)
"""
import json
import re
from pathlib import Path

import pandas as pd

KOK = Path(__file__).resolve().parent.parent
CIKTI = KOK / "hydrogen_test"
CIKTI.mkdir(exist_ok=True)
MAX_KARAKTER = 1500
sade = lambda t: re.sub(r"\W+", "", str(t).replace("İ", "i").replace("I", "ı").lower())

d = pd.read_csv(KOK / "veri" / "siirler_onarilmis.csv", encoding="utf-8-sig", keep_default_na=False)
a = pd.read_csv(KOK / "veri" / "etiketler_api.csv")
kaynak = dict(zip(a.sair.map(sade) + "|" + a.siir_metni.map(sade), a.yeni_etiket.notna().map({True: "api", False: "hydrogen"})))
d["kaynak"] = (d.sair.map(sade) + "|" + d.siir_metni.map(sade)).map(kaynak)
d["iz"] = d.siir_metni.map(sade).str[:120]

uygun = d[d.split.isin(["train", "val", "test"]) & d.kaynak.notna()
          & (d.siir_metni.str.len() <= MAX_KARAKTER)
          & ~((d.kirpik == 1) & (d.siir_metni.str.len() < 100))
          & ~d.iz.duplicated(keep=False)]
s = pd.concat([uygun[uygun.kaynak == "api"].sample(200, random_state=42),
               uygun[uygun.kaynak == "hydrogen"].sample(100, random_state=42)]).sample(frac=1, random_state=7)
s["no"] = [f"T{i:03d}" for i in range(1, 301)]
s["paket"] = [(i // 100) + 1 for i in range(300)]

html = (KOK / "etiketleme" / "sablon.html").read_text(encoding="utf-8")
temalar = re.findall(r'^\s*\["([^"]+)","([^"]+)"\]', html, flags=re.M)
temalar = [t for t in temalar if not t[0].startswith("Hiçbiri")]      # eski etiketlerde bu seçenek yoktu
assert len(temalar) == 9 and set(s.yeni_etiket) <= {t for t, _ in temalar}, temalar

PROMPT = """Aşağıda 100 Türkçe şiir var. Her şiiri baştan sona kendin oku ve ana temasını seç.

TEMALAR
{temalar}

KURALLAR
- Kod yazma, kod çalıştırma. Anahtar kelime listesi, betik veya sınıflandırma modeli kullanma. Her kararı şiiri okuyarak ver.
- Temayı tek tek kelimelere göre değil, şiirin bütününün ne anlattığına göre seç. Örneğin "sevmek" geçen her şiir aşk şiiri değildir.
- Şairi tanısan bile kararını yalnızca verilen metne göre ver.
- Her şiir için yalnızca bir ana tema yaz ve adını yukarıdaki listeden aynen kopyala.
- DAYANAK: kararını en iyi gösteren 3-8 ardışık kelimeyi şiirden birebir kopyala. Değiştirme, özetleme, uydurma.
- Hiçbir şiiri atlama. Yetişemezsen kısaltma yapma; dur ve "devam" yazmamı bekle.

ÇIKTI
Yalnızca bir kod bloğunda, her şiir için bir satır, başka açıklama olmadan:
NO | TEMA | DAYANAK

ŞİİRLER
"""
for p, g in s.groupby("paket"):
    govde = "\n\n".join(f"=== {r.no} ===\nBaşlık: {r.siir_baslik.strip()}\n{r.siir_metni.strip()}" for r in g.itertuples())
    metin = (PROMPT.replace("{temalar}", "\n".join(f"- {ad}: {ac}" for ad, ac in temalar)) + "\n" + govde
             + f"\n\n=== BİTTİ ===\nŞimdi {g.no.iloc[0]} ile {g.no.iloc[-1]} arasındaki 100 şiirin hepsi için NO | TEMA | DAYANAK satırlarını yaz. Kod kullanma.\n")
    (CIKTI / f"paket_{p}.txt").write_text(metin, encoding="utf-8")
    yanit = CIKTI / f"yanit_{p}.txt"
    if not yanit.exists():
        yanit.write_text("", encoding="utf-8")
    print(f"paket_{p}.txt: {len(g)} şiir, {len(metin):,} karakter")
s[["no", "paket", "siir_id", "kaynak", "yeni_etiket"]].to_csv(CIKTI / "ANAHTAR_GONDERME.csv", index=False, encoding="utf-8-sig")
print(pd.crosstab(s.paket, s.kaynak))
