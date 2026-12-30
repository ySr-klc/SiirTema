"""Eski ve yeni Hydrogen etiketi ayrışan EĞİTİM şiirleri -> hakem_paketleri.html (üçüncü, Gemini dışı AI için).

Prompt, Hydrogen'e verilenin aynısıdır; eski/yeni etiketler pakete yazılmaz. Cevap gelmeye başladıktan sonra tekrar çalıştırma.
"""
import json
import sys
from pathlib import Path

import pandas as pd

KOK = Path(__file__).resolve().parent.parent
BOY = 50
sys.stdout.reconfigure(encoding="utf-8")
anahtar_yolu = KOK / "veri" / "hakem_anahtari.csv"
if anahtar_yolu.exists() and "--yeniden" not in sys.argv:
    sys.exit("Hakem paketleri zaten var. Yeniden üretmek için: --yeniden")

html = (KOK / "siir_paketleri.html").read_text(encoding="utf-8")
V, _ = json.JSONDecoder().raw_decode(html, html.index("const V=") + len("const V="))
metin = {n: s for p in V["paketler"] for n, s in p["siir"].items()}

d = pd.read_csv(KOK / "veri" / "siirler_v2.csv", encoding="utf-8-sig", keep_default_na=False)
k = pd.read_csv(KOK / "veri" / "paket_anahtari.csv", encoding="utf-8-sig", dtype=str)[["no", "siir_id"]]
f = d[(d.split == "train") & (d.etiket_kaynagi == "hydrogen_v2") & (d.kapsamda == 1) & (d.yeni_etiket != d.etiket_v1)].merge(k, on="siir_id")
f = f.sample(frac=1, random_state=7).reset_index(drop=True)      # karışık sıra: yarım kalsa da örnek dengeli olur
f["paket"] = (f.index // BOY + 1).where(f.index // BOY < round(len(f) / BOY), round(len(f) / BOY))      # artık şiirler son pakete eklenir
paketler = [dict(no=str(p), grup=f"Ayrışan eğitim şiirleri ({len(f)})", siir={n: metin[n] for n in g.no}) for p, g in f.groupby("paket")]

sablon = (KOK / "etiketleme" / "paket_sablon.html").read_text(encoding="utf-8")
for eski, yeni in [("<title>Şiir paketleri", "<title>Hakem paketleri"), ("<h1>Şiir paketleri", "<h1>Hakem paketleri (üçüncü AI)"),
                   ("Hydrogen'in cevabı\"", "Üçüncü AI'ın cevabı\""), ("Hydrogen'in cevabını", "Üçüncü AI'ın cevabını"),
                   ('"siir_paket_v1"', '"siir_hakem_v2"'), ('"paket_cevaplari.json"', '"hakem_cevaplari.json"')]:
    assert sablon.count(eski) == 1, eski
    sablon = sablon.replace(eski, yeni)
assert sablon.count("/*VERI*/null") == 1
veri = json.dumps(dict(temalar=V["temalar"], prompt=V["prompt"], paketler=paketler), ensure_ascii=False).replace("</", "<\\/")
(KOK / "hakem_paketleri.html").write_text(sablon.replace("/*VERI*/null", veri), encoding="utf-8")
f[["no", "paket", "siir_id", "etiket_v1", "yeni_etiket", "ikinci_etiket"]].to_csv(anahtar_yolu, index=False, encoding="utf-8-sig")
uz = [sum(map(len, p["siir"].values())) for p in paketler]
print(f"{len(f)} şiir, {len(paketler)} paket, son paket {len(paketler[-1]['siir'])} şiir; paket boyu ortalama {sum(uz)//len(uz)}, en çok {max(uz)} karakter")
