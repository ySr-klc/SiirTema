"""Gold şiirleri -> etiketleme_A.html ve etiketleme_B.html (iki ayrı kişi için, telefonda da çalışır).

Her dosyada yalnız o kişinin şiirleri vardır; şair adı ve LLM etiketi yoktur. İlk 20 şiir (pilot) ikisinde de aynıdır.
Yeniden çalıştırmak güvenlidir: sıra sabit, etiketler siir_id ile saklanır.
"""
import json
import random
import sys
from pathlib import Path

import pandas as pd

KOK = Path(__file__).resolve().parent.parent
PILOT = 20
sys.stdout.reconfigure(encoding="utf-8")
d = pd.read_csv(KOK / "veri" / "siirler_v2.csv", encoding="utf-8-sig", keep_default_na=False)
idler = d.siir_id[d.gold == 1].tolist()
random.Random(42).shuffle(idler)                                   # 02 ile aynı sıra
g = d[(d.gold == 1) & (d.kapsamda == 1)].set_index("siir_id")
idler = [i for i in idler if i in g.index]
ortak = [i for i in idler if g.gold_cift[i] == 1]
pilot = ortak[:PILOT]
sablon = (KOK / "etiketleme" / "sablon.html").read_text(encoding="utf-8")
# A da önce B ile ortak şiirleri görür: zaman yetmezse iki kişinin uyumu yine ölçülebilir (2026-12-19).
for kisi, kume in (("A", ortak + [i for i in idler if i not in ortak]), ("B", ortak)):
    veri = [dict(id=i, baslik=g.siir_baslik[i], metin=g.siir_metni[i], ortak=1, pilot=int(i in pilot), kirpik=int(g.kirpik[i]))
            for i in pilot + [i for i in kume if i not in pilot]]
    diger = "B" if kisi == "A" else "A"
    satir = lambda k: f'    <button data-kisi="{k}"><strong>Etiketleyici {k}</strong><span></span></button>\n'
    s = sablon
    for eski, yeni in [
        ("<title>Şiir etiketleme", f"<title>Şiir etiketleme {kisi}"),
        (satir(diger), ""),
        (satir(kisi), satir(kisi).replace(f"Etiketleyici {kisi}", "Başla / devam et")),
        ("ve diğer etiketleyiciyle pilot bitmeden konuşma.", "ve kararını başka bir kişiye ya da yapay zekâya sorma."),
        ("bu yüzden her oturumun sonunda CSV indir.", "bu yüzden her oturumun sonunda sonucu indir ya da gönder. Şiirleri hep aynı telefonda ve aynı tarayıcıda etiketle."),
        ("Diğer etiketleyici de ilk 20 şiiri bitirince CSV'lerinizi karşılaştırın. Anlaşamadığınız şiirler üzerinden sınıf tanımlarını netleştirin, sonra devam edin.",
         "Sonucu buraya kadar olan hâliyle gönder ve devam etmeden önce haber bekle."),
        ("CSV indir düğmesiyle dosyanı al ve projedeki veri klasörüne koy.", "Teşekkürler! Sonucu indir ya da gönder."),
        (">Kişi değiştir</button>", ">Girişe dön</button>"),
        ("/*VERI*/[]", json.dumps(veri, ensure_ascii=False).replace("<", "\\u003c")),
    ]:
        assert s.count(eski) == 1, (eski, s.count(eski))
        s = s.replace(eski, yeni)
    (KOK / f"etiketleme_{kisi}.html").write_text(s, encoding="utf-8")
    print(f"etiketleme_{kisi}.html: {len(veri)} şiir (pilot {len(pilot)}), kelime {g.siir_metni[[v['id'] for v in veri]].str.split().str.len().sum()}, {len(s.encode()) // 1024} KB")
