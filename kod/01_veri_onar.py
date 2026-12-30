"""siirler_temiz.csv -> veri/siirler_onarilmis.csv

Kullanım:  python kod/01_veri_onar.py veri/siirler_temiz.csv

Ne yapar?
1. Yapışık dizeleri ayırır ("dokudumHer" -> "dokudum", boş satır, "Her"). Yapışmalar ağırlıkla
   4 ve 2 dize arayla geldiği için bunlar kaynakta silinmiş kıta/beyit boşlukları sayılır.
2. Kaynağın "devamı var" noktalarını siler, şiiri `kirpik=1` ile işaretler.
3. `ceviri=1`: şiiri Türkçe yazmamış şairler (elle hazırlanmış liste, aşağıda).
4. `train_kullan=0`: val/test'teki bir şiirle neredeyse aynı olan train şiirleri.
Etiketlere, siir_id'lere ve train/val/test bölmesine dokunmaz.
"""
import re
import sys
from pathlib import Path

import pandas as pd

KUCUK, BUYUK = "a-zçğıöşüâîû", "A-ZÇĞİÖŞÜÂÎÛ"
# Tek başına kesme işareti (Sar'Öküz, Al'Oğlu) ayırma noktası sayılmaz.
YAPISIK = re.compile(rf"(?<=[{KUCUK}])(?!['’][{BUYUK}])([.!?,;:…\"”’')\]]*)(?=[{BUYUK}])")
KORU = re.compile(rf"\b(?:Mc|Mac)(?=[{BUYUK}])")
KIRPIK = re.compile(r"\s*<?\.{15,}\s*$")

CEVIRI = set("""Adonis|Ahmed Şamlu|Alain Bosquet|Aleksandr Blok|Aleksandr Sergeyeviç Puşkin|Allen Ginsberg|Andre Breton|Andrey Voznesenski|Anna Ahmatova|Anne Sexton|Ante Popovski|Antonio Machado|Archibald Macleish|Arthur Rimbaud|Attila Jozsef|Bertolt Brecht|Blaga Dimitrova|Blaise Cendrars|Boris Vian|Carl Sandburg|Cesar Vallejo|Cesare Pavese|Charles Baudelaire|Charles Bukowski|Czeslaw Milosz|Dylan Thomas|Edgar Allan Poe|Edward Estlin Cummings|Eflatun|Emile Verhaeren|Endre Ady|Ernest Hemingway|Ernesto Che Guevara|Eugene Guillevic|Ezra Pound|Faiz Ahmad Faiz|Federico Garcia Lorca|Fernando Pessoa|François Villon|Friedrich Hölderlin|Friedrich Nietzsche|Friedrich Schiller|Füruğ Ferruhzad|Gabriela Mistral|Gary Snyder|Georg Trakl|Gerard De Nerval|Giuseppe Ungaretti|Gregory Corso|Guillaume Apollinaire|Gustavo Adolfo Becquer|Günter Grass|Halil Cibran|Hans Magnus Enzensberger|Henri Michaux|Hermann Hesse|Ingeborg Bachmann|Jacques Prevert|James Joyce|Jean Cocteau|Johann Wolfgang von Goethe|Jorge Luis Borges|Jose Marti|Konstantinos Kavafis|Lou Andreas Salome|Louis Aragon|Mahmud Derviş|Maya Angelou|Mevlana Celaleddin Rumi|Miguel Hernandez|Mihai Eminescu|Mihail Yuryeviç Lermontov|Nicolas Guillen|Nizar Kabbani|Octavio Paz|Oscar Wilde|Osip Mandelstam|Pablo Neruda|Paul Celan|Paul Eluard|Paul Valery|Paul Verlaine|Rabindranath Tagore|Rafael Alberti|Rainer Maria Rilke|Ralph Waldo Emerson|Rene Char|Resul Hamzatov|Robert Desnos|Robert Frost|Rudyard Kipling|Salvatore Quasimodo|Sergey Yesenin|Sohrab Sepehri|Stephane Mallarme|Sylvia Plath|Ted Hughes|Thomas Stearns Eliot|Tristan Tzara|Victor Hugo|Victor Jara|Vladimir Vladimiroviç Mayakovski|Walt Whitman|William Blake|William Butler Yeats|William Shakespeare|Yannis Ritsos|Yves Bonnefoy|Zahrad|Ömer Hayyam""".split("|"))


def onar(t: str) -> str:
    t = KIRPIK.sub("", t.replace("\r\n", "\n"))
    t = KORU.sub(lambda m: m.group() + "\0", t)          # McCarthy bölünmesin
    t = YAPISIK.sub(r"\1\n\n", t).replace("\0", "")
    t = "\n".join(re.sub(r"[ \t\xa0]+", " ", s).strip() for s in t.split("\n"))
    return re.sub(r"\n{3,}", "\n\n", t).strip()


def parmak_izi(t: str) -> str:
    return re.sub(r"[^a-zçğıöşü]", "", t.replace("İ", "i").replace("I", "ı").lower())[:120]


def main(kaynak):
    sys.stdout.reconfigure(encoding="utf-8")
    df = pd.read_csv(kaynak, encoding="utf-8-sig", keep_default_na=False)
    ham = df.siir_metni
    df["kirpik"] = ham.str.contains(KIRPIK).astype(int)
    df["siir_metni"] = ham.map(onar)
    df["dize_onarildi"] = ham.map(lambda t: int(bool(YAPISIK.search(t))))
    df["ceviri"] = df.sair.isin(CEVIRI).astype(int)
    eksik = CEVIRI - set(df.sair)
    assert not eksik, f"Listede olup veride olmayan şair: {eksik}"

    iz = df.siir_metni.map(parmak_izi)
    degerlendirme = set(iz[df.split.isin(["val", "test"])])
    df["train_kullan"] = ((df.split == "train") & ~iz.isin(degerlendirme)).astype(int)

    dizeler = df.siir_metni.map(lambda t: [s for s in t.split("\n") if s])
    df["n_satir"] = dizeler.map(len)
    df["n_karakter"] = df.siir_metni.str.len()
    df["n_kelime"] = df.siir_metni.str.split().map(len)
    unlu = "[aeıioöuüâîûAEIİOÖUÜÂÎÛ]"
    df["n_hece"] = df.siir_metni.str.count(unlu)
    df["ort_hece_satir"] = (df.n_hece / df.n_satir).round(2)
    df["ort_satir_karakter"] = (dizeler.map(lambda s: sum(map(len, s))) / df.n_satir).round(1)

    # Harfler aynı kalmalı: yalnızca boşluk ve sondaki noktalar değişebilir.
    sade = lambda s: re.sub(r"\s+", "", KIRPIK.sub("", s))
    assert (ham.map(sade) == df.siir_metni.map(sade)).all(), "Onarım metni bozdu"

    hedef = Path(__file__).resolve().parent.parent / "veri" / "siirler_onarilmis.csv"
    hedef.parent.mkdir(exist_ok=True)
    df.to_csv(hedef, index=False, encoding="utf-8-sig")
    print(f"{len(df)} şiir -> {hedef}")
    print(df[["kirpik", "dize_onarildi", "ceviri"]].sum().to_string())
    print("train'den çıkarılan kopya:", int(((df.split == "train") & (df.train_kullan == 0)).sum()))


if __name__ == "__main__":
    main(sys.argv[1])
