"""Test şiirleri (kapsamdaki 1.489) -> neon_paketleri.html (Neon ile ikinci, "emin değilim" seçenekli etiketleme).

Şiir metinleri ve numaraları Hydrogen'e verilenle birebir aynıdır (siir_paketleri.html).
Önce insan gold şiirleri gelir: etiketleme yarıda kalsa bile insanlarla kıyaslanacak şiirler bitmiş olur.
Etiketler ve şair adları pakete yazılmaz. Cevap gelmeye başladıktan sonra tekrar çalıştırma.
"""
import json
import sys
from pathlib import Path

import pandas as pd

KOK = Path(__file__).resolve().parent.parent
BOY = 100
sys.stdout.reconfigure(encoding="utf-8")
anahtar_yolu = KOK / "veri" / "neon_anahtari.csv"
if anahtar_yolu.exists() and "--yeniden" not in sys.argv:
    sys.exit("Neon paketleri zaten var. Yeniden üretmek için: --yeniden")

html = (KOK / "siir_paketleri.html").read_text(encoding="utf-8")
V, _ = json.JSONDecoder().raw_decode(html, html.index("const V=") + len("const V="))
metin = {n: s for p in V["paketler"] for n, s in p["siir"].items()}

d = pd.read_csv(KOK / "veri" / "siirler_v3.csv", encoding="utf-8-sig", keep_default_na=False, dtype=str)
k = pd.read_csv(KOK / "veri" / "paket_anahtari.csv", encoding="utf-8-sig", dtype=str)[["no", "siir_id"]]
f = d[(d.split == "test") & (d.kapsamda == "1")].merge(k, on="siir_id")
assert len(f) == 1489 and f.no.isin(metin.keys()).all()
f = f.sample(frac=1, random_state=11)
f = pd.concat([f[f.gold == "1"], f[f.gold != "1"]]).reset_index(drop=True)
son = round(len(f) / BOY)
f["paket"] = pd.Series(f.index // BOY + 1).clip(upper=son)      # artık şiirler son pakete eklenir
paketler = [dict(no=str(p), grup=("Önce insan gold şiirleri" if (g.gold == "1").any() else "Diğer test şiirleri"),
                 siir={n: metin[n] for n in g.no}) for p, g in f.groupby("paket")]

T = V["temalar"]
aciklama = {"Aşk & Romantizm": "Sevgiliye seslenme, sevgi, tutku, sevilenin güzelliği, kavuşma arzusu.",
            "Hüzün & Ayrılık": "Ayrılık, kayıp, yas, hasret, yalnızlık, keder. Ağırlık acıda.",
            "Yaşam & Felsefe": "Varoluş, zaman, ölümlülük, anlam arayışı, öğüt/hikmet, hayata bakış.",
            "İnanç & Maneviyat": "Tanrı, din, tasavvuf, dua, peygamber/evliya, ilahi aşk, ahiret.",
            "Toplum & Sitem": "Toplumsal/siyasi eleştiri, adaletsizlik, yoksulluk, hiciv, isyan, şikâyet.",
            "Doğa": "Doğa manzarası, mevsim, bitki, hayvan; doğa betimlemesi başat ise.",
            "Vatan & Tarih": "Vatan, millet, savaş, şehitlik, kahramanlık, tarihî olay/kişi.",
            "Şehir & Mekân": "Belirli bir şehir, semt, ev, sokak; yer duygusu başat ise.",
            "Aile & Çocuk": "Anne, baba, çocuk, evlat, aile bağları."}
assert list(aciklama) == T
# Hydrogen'e verilen yönergenin aynısı; yalnızca GÜVEN sütunu ve "Hiçbiri" eklendi.
PROMPT = """Aşağıda {adet} Türkçe şiir var. Her şiiri baştan sona kendin oku ve temasını belirle.

TEMALAR
""" + "\n".join(f"- {t}: {a}" for t, a in aciklama.items()) + """

KURALLAR
- Kod yazma, kod çalıştırma. Anahtar kelime listesi, betik veya sınıflandırma modeli kullanma. Her kararı şiiri okuyarak ver.
- Temayı tek tek kelimelere göre değil, şiirin bütününün ne anlattığına göre seç. Örneğin "sevmek" geçen her şiir aşk şiiri değildir.
- Şairi tanısan bile kararını yalnızca verilen metne göre ver.
- ANA TEMA: şiirin en baskın teması. Her şiir için tam olarak bir tane. Şiir dokuz temanın hiçbirine uymuyorsa yalnızca o zaman "Hiçbiri" yaz.
- İKİNCİ TEMA: yalnızca şiirde ana tema kadar güçlü, okurun rahatlıkla ana tema diyebileceği ikinci bir tema varsa yaz. Yoksa "-" yaz. Kararsızlığını gizlemek için kullanma.
- GÜVEN: Ana temadan eminsen "emin" yaz. Şiir birkaç temaya eşit derecede uyduğu için seçemediysen ya da şiirin ne anlattığı açık değilse "emin değilim" yaz. Bu durumda da ANA TEMA'ya en olası temayı yaz. Yalnızca temkinli görünmek için "emin değilim" deme.
- Tema adlarını yukarıdaki listeden aynen kopyala.
- DAYANAK: ana temayı en iyi gösteren 3-8 ardışık kelimeyi şiirden birebir kopyala. Değiştirme, özetleme, uydurma.
- Hiçbir şiiri atlama. Yetişemezsen kısaltma yapma; dur ve "devam" yazmamı bekle.

ÇIKTI
Yalnızca bir kod bloğunda, her şiir için bir satır, başka açıklama olmadan:
NO | ANA TEMA | İKİNCİ TEMA | GÜVEN | DAYANAK

ŞİİRLER
"""
sablon = (KOK / "etiketleme" / "neon_sablon.html").read_text(encoding="utf-8")
assert sablon.count("/*VERI*/null") == 1
veri = json.dumps(dict(temalar=T, prompt=PROMPT, paketler=paketler), ensure_ascii=False).replace("</", "<\\/")
(KOK / "neon_paketleri.html").write_text(sablon.replace("/*VERI*/null", veri), encoding="utf-8")
f[["no", "paket", "siir_id", "gold"]].to_csv(anahtar_yolu, index=False, encoding="utf-8-sig")
print(f"{len(f)} şiir, {len(paketler)} paket (gold {(f.gold == '1').sum()} şiir, paket 1-{f.paket[f.gold == '1'].max()}); "
      f"son paket {len(paketler[-1]['siir'])} şiir")
