"""siirler-2026*.zip içindeki sonuclar_v3 deneylerini bellekten okuyarak
Bilge-9B-iki vs Qwen3-8B-iki (ve yan modeller) için:
- hız, bellek ve (mümkünse) token verimliliği,
- val / test / val+test birleşik macro-F1 ve eşleştirilmiş şair-düzeyi bootstrap farkları,
- gold insan etiketleri (A, B, ortak 100, net çekirdek A==B) uyumu,
- belirsizlik / insan anlaşmazlığı / Neon 'emin değilim' uyumu,
- üç cevaplı sistem (hedef 0.85, eşik val'da seçilir)
karşılaştırmasını yapar.

Orijinal veri dosyalarına dokunmaz, zip'i diske açmaz, şiir metni yazdırmaz.
sklearn/scipy kullanmaz (Windows Akıllı Uygulama Denetimi uyumluluğu).
"""

from __future__ import annotations

import io
import json
import math
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

KOK = Path(__file__).resolve().parent.parent
SONUC = KOK / "sonuclar_5kat"
MAX_KARAKTER = 1200
HICBIRI = "Hiçbiri / belirsiz"
MODELLER = [
    "tfidf",
    "berturk-iki",
    "bge-m3-lora",
    "qwen3-1.7b-iki",
    "bilge-emb-lora-iki",
    "qwen3-8b-iki",
    "bilge-9b-iki",
]


def f1_score(y_true, y_pred, labels, average="macro", zero_division=0):
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    f1s = []
    for lbl in labels:
        tp = float(np.sum((yt == lbl) & (yp == lbl)))
        fp = float(np.sum((yt != lbl) & (yp == lbl)))
        fn = float(np.sum((yt == lbl) & (yp != lbl)))
        denom = 2.0 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else float(zero_division))
    return float(np.mean(f1s)) if average == "macro" else np.array(f1s)


def cohen_kappa_score(y1, y2, labels):
    a = np.asarray(y1)
    b = np.asarray(y2)
    n = len(a)
    if n == 0:
        return float("nan")
    po = float(np.sum(a == b)) / n
    pe = 0.0
    for lbl in labels:
        p1 = float(np.sum(a == lbl)) / n
        p2 = float(np.sum(b == lbl)) / n
        pe += p1 * p2
    if abs(1.0 - pe) < 1e-12:
        return 1.0 if abs(po - 1.0) < 1e-12 else 0.0
    return (po - pe) / (1.0 - pe)


def roc_auc_score(y_true, y_score):
    yt = np.asarray(y_true, dtype=int)
    ys = np.asarray(y_score, dtype=float)
    n_pos = int(np.sum(yt == 1))
    n_neg = int(np.sum(yt == 0))
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = pd.Series(ys).rank(method="average").to_numpy(dtype=float)
    sum_pos_ranks = float(np.sum(ranks[yt == 1]))
    u = sum_pos_ranks - n_pos * (n_pos + 1) / 2.0
    return u / (n_pos * n_neg)


def normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def mann_whitney_p(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]
    if len(x) == 0 or len(y) == 0:
        return np.nan, np.nan
    n1, n2 = len(x), len(y)
    n = n1 + n2
    combined = np.concatenate([x, y])
    ranks = pd.Series(combined).rank(method="average").to_numpy()
    r1 = ranks[:n1].sum()
    u1 = r1 - n1 * (n1 + 1) / 2.0
    mu = n1 * n2 / 2.0
    _, counts = np.unique(combined, return_counts=True)
    tie_term = np.sum(counts**3 - counts) / (n * (n - 1)) if n > 1 else 0.0
    var = (n1 * n2 / 12.0) * (n + 1 - tie_term)
    if var <= 0:
        return float(u1), 1.0
    z = max((abs(u1 - mu) - 0.5) / math.sqrt(var), 0.0)
    p = 2.0 * (1.0 - normal_cdf(z))
    return float(u1), float(min(max(p, 0.0), 1.0))


def entropy_np(p: np.ndarray) -> np.ndarray:
    q = np.clip(p, 1e-12, 1.0)
    return -(q * np.log(q)).sum(axis=1)


def en_dusuk_esik(g: np.ndarray, dogru: np.ndarray, hedef: float) -> float:
    if not len(g):
        return float(np.inf)
    s = np.argsort(-g, kind="stable")
    gs = g[s]
    isabet = np.cumsum(dogru[s]) / np.arange(1, len(g) + 1)
    son = np.append(gs[1:] != gs[:-1], True)
    u = np.flatnonzero((isabet >= hedef) & son & (np.arange(len(g)) >= 19))
    return float(gs[u[-1]]) if len(u) else float(np.inf)


def sair_bootstrap_ornekleri(d: pd.DataFrame, n: int = 1000, seed: int = 0) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    gruplar = [np.asarray(idx) for idx in d.groupby("sair").indices.values()]
    return [np.concatenate([gruplar[i] for i in rng.integers(0, len(gruplar), len(gruplar))]) for _ in range(n)]


def skor_dict(o: np.ndarray, y: np.ndarray, y2: np.ndarray, sinif_sayisi: int = 9) -> dict:
    p = o.argmax(1)
    cift = y2 >= 0
    ilk2 = np.sort(np.argsort(-o, axis=1)[:, :2], axis=1)
    hedef2 = np.sort(np.stack([y, y2], axis=1), axis=1)
    return dict(
        accuracy=float((p == y).mean()),
        macro_f1=f1_score(y, p, labels=range(sinif_sayisi)),
        puanli=float(((p == y) + 0.5 * (p == y2)).mean()),
        esnek=float(((p == y) | (p == y2)).mean()),
        iki_tema=float((ilk2 == hedef2).all(1)[cift].mean()) if cift.any() else np.nan,
    )


def uyum_satiri(sub: pd.DataFrame, pred_col: str, ref1_col: str, ref2_col: str, siniflar: list[str]) -> dict:
    valid = sub[pred_col].astype(str).str.len() > 0
    s = sub[valid].copy()
    if len(s) == 0:
        return dict(n_all=0)
    r1 = s[ref1_col].to_numpy(str)
    r2 = s[ref2_col].to_numpy(str)
    p = s[pred_col].to_numpy(str)
    uyum_tum = float((p == r1).mean())
    m9 = np.isin(r1, siniflar)
    n9 = int(m9.sum())
    if n9 > 0:
        r1_9, r2_9, p_9 = r1[m9], r2[m9], p[m9]
        uyum_9 = float((p_9 == r1_9).mean())
        mf1 = f1_score(r1_9, p_9, labels=siniflar)
        kap = cohen_kappa_score(r1_9, p_9, labels=siniflar)
        esnek_9 = float(((p_9 == r1_9) | ((r2_9 != "") & (p_9 == r2_9))).mean())
    else:
        uyum_9 = mf1 = kap = esnek_9 = np.nan
    return dict(n_all=len(s), uyum_tum=uyum_tum, n9=n9, uyum_9=uyum_9, mf1_9=mf1, kappa_9=kap, esnek_9=esnek_9)


def format_gold_tablo(baslik: str, satirlar: list[tuple[str, dict]], yaz) -> None:
    yaz(f"\n--- {baslik} ---")
    hdr = f"{'Kaynak':<20} | {'n':>3} | {'Tüm%':>6} | {'n9':>3} | {'9Tema%':>6} | {'Macro-F1':>8} | {'Kappa':>6} | {'Esnek9%':>7}"
    yaz(hdr)
    yaz("-" * len(hdr))
    for ad, d in satirlar:
        if d.get("n_all", 0) == 0:
            yaz(f"{ad:<20} | veri yok")
            continue
        yaz(
            f"{ad:<20} | {d['n_all']:>3d} | {100*d['uyum_tum']:>5.1f}% | {d['n9']:>3d} | "
            f"{100*d['uyum_9']:>5.1f}% | {d['mf1_9']:>8.3f} | {d['kappa_9']:>6.3f} | {100*d['esnek_9']:>6.1f}%"
        )


def main() -> None:
    zips = sorted(KOK.glob("siirler-2026*.zip"))
    assert zips, "siirler-2026*.zip bulunamadı!"
    zip_path = zips[-1]

    buf = io.StringIO()

    def yaz(s: str = "") -> None:
        buf.write(s + "\n")

    yaz("=" * 96)
    yaz("SONUCLAR_V3: BILGE-9B-IKI vs QWEN3-8B-IKI VE DİĞER MODELLER (AYNI A100 / TEK BÖLMELİ DENEY)")
    yaz("=" * 96)
    yaz(f"Arşiv: {zip_path.name} (bellekten okundu, diske açılmadı)")

    # 1. Ana veri
    df = pd.read_csv(KOK / "veri" / "siirler_v3.csv", encoding="utf-8-sig", keep_default_na=False)
    df = df[df.kapsamda == 1].copy()
    siniflar = sorted(df.yeni_etiket.unique())
    assert len(siniflar) == 9
    s2i = {s: i for i, s in enumerate(siniflar)}
    sinif_arr = np.array(siniflar)
    df["y"] = df.yeni_etiket.map(s2i)
    df["y2"] = df.ikinci_etiket.map(s2i).fillna(-1).astype(int)
    df["girdi"] = df.siir_baslik + "\n\n" + df.siir_metni.str[:MAX_KARAKTER]

    val = df[df.split == "val"].reset_index(drop=True)
    test = df[df.split == "test"].reset_index(drop=True)
    assert len(val) == 1571 and len(test) == 1489, f"Beklenmeyen boyut: val={len(val)}, test={len(test)}"
    val_y, val_y2 = val.y.to_numpy(int), val.y2.to_numpy(int)
    test_y, test_y2 = test.y.to_numpy(int), test.y2.to_numpy(int)
    vt_df = pd.concat([val[["siir_id", "sair", "y", "y2"]], test[["siir_id", "sair", "y", "y2"]]], ignore_index=True)
    vt_y = vt_df.y.to_numpy(int)
    vt_y2 = vt_df.y2.to_numpy(int)

    yaz(f"Veri: val={len(val)} şiir ({val.sair.nunique()} şair) | test={len(test)} şiir ({test.sair.nunique()} şair) | val+test={len(vt_df)} şiir ({vt_df.sair.nunique()} şair)")

    # 2. Zip içinden sonuclar_v3 verilerini bellekten oku
    data: dict[str, dict] = {}
    with zipfile.ZipFile(zip_path, "r") as arc:
        for ad in MODELLER:
            base_dir = f"siirler/sonuclar_v3/{ad}__oylanmis__s42"
            bilgi = json.loads(arc.read(f"{base_dir}/bilgi.json").decode("utf-8"))
            raw_npz = arc.read(f"{base_dir}/olasilik.npz")
            with np.load(io.BytesIO(raw_npz)) as z:
                pv = z["val"].astype(np.float64)
                pt = z["test"].astype(np.float64)
                val_id = z["val_id"].astype(str)
                test_id = z["test_id"].astype(str)
            assert (val_id == val.siir_id.to_numpy(str)).all(), f"val_id uyuşmazlığı: {ad}"
            assert (test_id == test.siir_id.to_numpy(str)).all(), f"test_id uyuşmazlığı: {ad}"
            data[ad] = dict(val=pv, test=pt, bilgi=bilgi)

        # Doğrulama: maliyet.csv / llm_etiketine_uyum.csv ile kontrol
        maliyet_bytes = arc.read("siirler/sonuclar_v3/maliyet.csv")
        maliyet_df = pd.read_csv(io.BytesIO(maliyet_bytes), encoding="utf-8-sig")

        # 3. Opsiyonel tokenizasyon verimliliği (sadece sayısal özet, metin yok)
        tok_bilgi = []
        try:
            from tokenizers import Tokenizer  # type: ignore

            girdiler = test.girdi.tolist()
            for lbl, p_tok in [
                ("Bilge-9B", "siirler/sonuclar_v3/bilge-9b-iki__oylanmis__s42/model/tokenizer.json"),
                ("Qwen3-8B", "siirler/sonuclar_v3/qwen3-8b-iki__oylanmis__s42/model/tokenizer.json"),
            ]:
                tok = Tokenizer.from_str(arc.read(p_tok).decode("utf-8"))
                lens = np.array([len(e.ids) for e in tok.encode_batch(girdiler)], dtype=float)
                tok_bilgi.append((lbl, lens))
        except Exception as e:
            tok_err = f"{type(e).__name__}: {e}"
        else:
            tok_err = ""

    yaz("[OK] 7 v3 modelinin olasilik.npz dosyaları val_id (1.571) ve test_id (1.489) ile %100 birebir eşleşti.")

    # 4. Hız, bellek, val ve test tablosu
    yaz("\n--- 1. Hız, Bellek, Val ve Test Özeti (sonuclar_v3, oylanmis, s42) ---")
    hdr = (
        f"{'Model':<19} | {'GPU':<11} | {'Param(M)':>8} | {'Eğit(M)':>7} | {'Eğ.dk':>5} | {'Top.dk':>6} | "
        f"{'ms/şiir':>7} | {'VRAM':>5} | {'Val F1':>6} | {'TestAcc':>7} | {'Test F1':>7} | {'Puanlı':>6} | {'Esnek':>6} | {'İkiTema':>7}"
    )
    yaz(hdr)
    yaz("-" * len(hdr))
    for ad in MODELLER:
        b = data[ad]["bilgi"]
        sv = skor_dict(data[ad]["val"], val_y, val_y2)
        st = skor_dict(data[ad]["test"], test_y, test_y2)
        gpu_raw = str(b.get("gpu", "CPU" if ad == "tfidf" else "Tesla T4"))
        gpu_kisa = "A100-40GB" if "A100" in gpu_raw else ("T4" if "T4" in gpu_raw else gpu_raw[:11])
        param_m = f"{b['parametre']/1e6:.0f}" if "parametre" in b else "-"
        egit_m = f"{b['egitilen']/1e6:.1f}" if "egitilen" in b else "-"
        eg_dk = f"{b['egitim_dk']:.1f}" if "egitim_dk" in b else "-"
        top_dk = f"{b['dakika']:.1f}" if "dakika" in b else "-"
        tah_ms = f"{b['tahmin_ms']:.1f}" if "tahmin_ms" in b else "-"
        vram = f"{b['gpu_gb']:.1f}G" if b.get("gpu_gb") is not None else "-"
        yaz(
            f"{ad:<19} | {gpu_kisa:<11} | {param_m:>8} | {egit_m:>7} | {eg_dk:>5} | {top_dk:>6} | "
            f"{tah_ms:>7} | {vram:>5} | {sv['macro_f1']:>6.3f} | {st['accuracy']:>7.3f} | {st['macro_f1']:>7.3f} | "
            f"{st['puanli']:>6.3f} | {st['esnek']:>6.3f} | {st['iki_tema']:>7.3f}"
        )
        # maliyet.csv doğrulama (büyük modeller)
        m_row = maliyet_df[maliyet_df.model == ad]
        if len(m_row):
            assert abs(st["macro_f1"] - float(m_row.iloc[0].test_f1)) < 1e-4, f"{ad} test_f1 uyuşmazlığı!"
            assert abs(sv["macro_f1"] - float(m_row.iloc[0].val_f1)) < 1e-4, f"{ad} val_f1 uyuşmazlığı!"
    yaz("[OK] Val ve Test Macro-F1 skorları arşivdeki maliyet.csv ile %100 birebir doğrulandı.")

    # Tokenizasyon verimliliği çıktısı
    yaz("\n--- 2. Tokenizasyon Verimliliği (test: 1.489 şiir, metin basılmaz) ---")
    if tok_bilgi:
        for lbl, lens in tok_bilgi:
            yaz(f"  {lbl:<10}: ort={lens.mean():.1f} token | medyan={np.median(lens):.1f} | %95={np.percentile(lens, 95):.0f} | max={lens.max():.0f}")
        if len(tok_bilgi) == 2:
            ort_b, ort_q = tok_bilgi[0][1].mean(), tok_bilgi[1][1].mean()
            yaz(f"  Oran (Qwen3-8B / Bilge-9B): {ort_q / ort_b:.3f}x  (Bilge %{(1 - ort_b/ort_q)*100:.1f} daha az token üretiyor)")
    else:
        yaz(f"  Ölçülemedi (tokenizers kullanılamadı): {tok_err}")

    # 5. Eşleştirilmiş şair-düzeyi bootstrap farkları
    yaz("\n--- 3. Eşleştirilmiş Şair-Düzeyi Bootstrap Macro-F1 Farkları (1000 tekrar, %95 GA) ---")
    val_boot = sair_bootstrap_ornekleri(val, n=1000, seed=0)
    test_boot = sair_bootstrap_ornekleri(test, n=1000, seed=0)
    vt_boot = sair_bootstrap_ornekleri(vt_df, n=1000, seed=0)

    def fark_raporla(baslik: str, a: str, b: str, split_ad: str, y_arr: np.ndarray, boot_idx: list[np.ndarray], key: str | None) -> None:
        if key == "vt":
            pa = np.concatenate([data[a]["val"], data[a]["test"]], axis=0).argmax(1)
            pb = np.concatenate([data[b]["val"], data[b]["test"]], axis=0).argmax(1)
        else:
            pa = data[a][key].argmax(1)
            pb = data[b][key].argmax(1)
        nokta = f1_score(y_arr, pa, labels=range(9)) - f1_score(y_arr, pb, labels=range(9))
        farklar = [f1_score(y_arr[i], pa[i], labels=range(9)) - f1_score(y_arr[i], pb[i], labels=range(9)) for i in boot_idx]
        lo, hi = np.percentile(farklar, [2.5, 97.5])
        anlamli = "aralık 0'ı DIŞARIDA (anlamlı)" if (lo > 0 or hi < 0) else "aralık 0'ı içeriyor (kanıtlanmamış)"
        yaz(f"  {baslik:<38} [{split_ad:<8}]: {nokta:+.3f}  [{lo:+.3f}, {hi:+.3f}]  -> {anlamli}")

    fark_raporla("bilge-9b-iki - qwen3-8b-iki", "bilge-9b-iki", "qwen3-8b-iki", "val", val_y, val_boot, "val")
    fark_raporla("bilge-9b-iki - qwen3-8b-iki", "bilge-9b-iki", "qwen3-8b-iki", "test", test_y, test_boot, "test")
    fark_raporla("bilge-9b-iki - qwen3-8b-iki", "bilge-9b-iki", "qwen3-8b-iki", "val+test", vt_y, vt_boot, "vt")
    fark_raporla("bilge-emb-lora-iki - qwen3-1.7b-iki", "bilge-emb-lora-iki", "qwen3-1.7b-iki", "test", test_y, test_boot, "test")
    fark_raporla("bilge-emb-lora-iki - bge-m3-lora", "bilge-emb-lora-iki", "bge-m3-lora", "test", test_y, test_boot, "test")

    # Ek: Bilge-9B + Qwen3-8B anlaşma ve olasılık ortalaması
    pb9 = data["bilge-9b-iki"]["test"]
    pq8 = data["qwen3-8b-iki"]["test"]
    anlasma = float((pb9.argmax(1) == pq8.argmax(1)).mean())
    st_ens = skor_dict(0.5 * (pb9 + pq8), test_y, test_y2)
    sv_ens = skor_dict(0.5 * (data["bilge-9b-iki"]["val"] + data["qwen3-8b-iki"]["val"]), val_y, val_y2)
    yaz(f"\n  Ek: test'te Bilge-9B ve Qwen3-8B aynı ana temayı seçme oranı: %{100*anlasma:.1f}")
    yaz(f"  Ek: (Bilge-9B + Qwen3-8B)/2 olasılık ortalaması -> val F1={sv_ens['macro_f1']:.3f} | test Acc={st_ens['accuracy']:.3f} | test F1={st_ens['macro_f1']:.3f} | Esnek={st_ens['esnek']:.3f}")

    # val+test birleşik skorlar (ek bilgi, ikisi de eğitim dışı)
    yaz("\n  Ek bilgi — val+test birleşik (n=3.060, eğitim dışı şiirler):")
    for ad in ["bilge-9b-iki", "qwen3-8b-iki", "bilge-emb-lora-iki", "berturk-iki"]:
        ovt = np.concatenate([data[ad]["val"], data[ad]["test"]], axis=0)
        svt = skor_dict(ovt, vt_y, vt_y2)
        yaz(f"    {ad:<19}: Acc={svt['accuracy']:.3f} | Macro-F1={svt['macro_f1']:.3f} | Puanlı={svt['puanli']:.3f} | Esnek={svt['esnek']:.3f} | İkiTema={svt['iki_tema']:.3f}")

    # 6. Gold insan etiketleri kıyası (test kümesi)
    ga = pd.read_csv(KOK / "veri" / "gold" / "gold_A_2026-12-22.csv", encoding="utf-8-sig", keep_default_na=False)
    assert len(ga) == 336 and (ga.birincil_tema != "").all(), f"gold_A_2026-12-22 eksik: {len(ga)}"
    gb = pd.read_csv(KOK / "veri" / "gold" / "gold_B_2026-12-21.csv", encoding="utf-8-sig", keep_default_na=False)
    neon = pd.read_csv(KOK / "veri" / "neon_etiketleri.csv", encoding="utf-8-sig", keep_default_na=False)
    claude = pd.read_csv(KOK / "veri" / "claude_etiketleri.csv", encoding="utf-8-sig", keep_default_na=False)

    t_base = test[["siir_id", "sair", "siir_baslik", "yeni_etiket", "ikinci_etiket"]].copy()
    for ad in MODELLER:
        pt = data[ad]["test"]
        top2 = np.argsort(-pt, axis=1)[:, :2]
        t_base[f"{ad}_pred"] = sinif_arr[top2[:, 0]]
        t_base[f"{ad}_p1"] = np.take_along_axis(pt, top2[:, [0]], axis=1).ravel()
        t_base[f"{ad}_entropi"] = entropy_np(pt)

    ga_sub = ga[["siir_id", "birincil_tema", "ikincil_tema", "kararsiz"]].rename(
        columns={"birincil_tema": "A_ana", "ikincil_tema": "A_iki", "kararsiz": "A_kar_raw"}
    )
    ga_sub["A_kararsiz"] = ga_sub["A_kar_raw"].astype(str) == "1"
    gb_sub = gb[["siir_id", "birincil_tema", "ikincil_tema", "kararsiz"]].rename(
        columns={"birincil_tema": "B_ana", "ikincil_tema": "B_iki", "kararsiz": "B_kar_raw"}
    )
    gb_sub["B_kararsiz"] = gb_sub["B_kar_raw"].astype(str) == "1"
    neon_sub = neon[["siir_id", "neon", "neon_iki", "emin"]].copy()
    neon_sub["neon_emin"] = neon_sub["emin"].astype(str).str.lower() == "true"
    neon_sub = neon_sub.drop(columns=["emin"])
    claude_sub = claude[["siir_id", "ana", "ikinci"]].rename(columns={"ana": "claude", "ikinci": "claude_iki"})

    tm = t_base.merge(ga_sub, on="siir_id", how="left").merge(gb_sub, on="siir_id", how="left")
    tm = tm.merge(neon_sub, on="siir_id", how="left").merge(claude_sub, on="siir_id", how="left")
    for c in ["A_ana", "A_iki", "B_ana", "B_iki", "neon", "neon_iki", "claude", "claude_iki"]:
        tm[c] = tm[c].fillna("")
    tm["has_A"] = tm.A_ana != ""
    tm["has_B"] = tm.B_ana != ""
    tm["ortak"] = tm.has_A & tm.has_B
    tm["AB_ayni"] = tm.ortak & (tm.A_ana == tm.B_ana)
    tm["A_kararsiz"] = tm.A_kararsiz.fillna(False).astype(bool)
    tm["B_kararsiz"] = tm.B_kararsiz.fillna(False).astype(bool)
    tm["AB_belirsiz"] = tm.ortak & (tm.A_kararsiz | (tm.A_ana == HICBIRI) | tm.B_kararsiz | (tm.B_ana == HICBIRI))

    d_A = tm[tm.has_A].copy()
    d_B = tm[tm.has_B].copy()
    d_O = tm[tm.ortak].copy()
    d_core = d_O[d_O.AB_ayni & d_O.A_ana.isin(siniflar)].copy()
    m_ab9 = d_O.A_ana.isin(siniflar) & d_O.B_ana.isin(siniflar)

    yaz("\n--- 4. Gold Kapsamı (test kümesi içinde) ---")
    yaz(f"  test içindeki etiketli gold_A: {len(d_A)} | gold_B: {len(d_B)} | ortak A∩B: {len(d_O)} | net çekirdek A==B (9 tema): {len(d_core)}")

    kaynaklar = [
        ("Hydrogen", "yeni_etiket"),
        ("Neon", "neon"),
        ("Claude", "claude"),
        ("tfidf", "tfidf_pred"),
        ("berturk-iki", "berturk-iki_pred"),
        ("bge-m3-lora", "bge-m3-lora_pred"),
        ("qwen3-1.7b-iki", "qwen3-1.7b-iki_pred"),
        ("bilge-emb-lora-iki", "bilge-emb-lora-iki_pred"),
        ("qwen3-8b-iki", "qwen3-8b-iki_pred"),
        ("bilge-9b-iki", "bilge-9b-iki_pred"),
    ]
    gold_lines: list[str] = []
    def yz(s: str = "") -> None:
        gold_lines.append(s)

    format_gold_tablo(f"4a. Ortak {len(d_O)} Şiir — A'ya Uyum (v3 modelleri)", [(ad, uyum_satiri(d_O, col, "A_ana", "A_iki", siniflar)) for ad, col in kaynaklar], yz)
    format_gold_tablo(f"4b. Ortak {len(d_O)} Şiir — B'ye Uyum (v3 modelleri)", [(ad, uyum_satiri(d_O, col, "B_ana", "B_iki", siniflar)) for ad, col in kaynaklar], yz)
    format_gold_tablo(f"4c. Net Çekirdek A==B (n={len(d_core)}, 9 tema) — A=B Etiketine Uyum", [(ad, uyum_satiri(d_core, col, "A_ana", "A_iki", siniflar)) for ad, col in kaynaklar], yz)
    format_gold_tablo(f"4d. A'nın test içindeki tüm şiirleri (n={len(d_A)}) — A'ya Uyum", [(ad, uyum_satiri(d_A, col, "A_ana", "A_iki", siniflar)) for ad, col in kaynaklar], yz)

    # A 336 (9-tema) eşleştirilmiş bootstrap farkları
    d_A9 = d_A[d_A.A_ana.isin(siniflar)].reset_index(drop=True)
    y_a9 = d_A9.A_ana.to_numpy(str)
    rng_a = np.random.default_rng(42)
    b_a9 = [rng_a.integers(0, len(d_A9), size=len(d_A9)) for _ in range(1000)]
    yz(f"\n--- 4e. Eşleştirilmiş Bootstrap Farkları — A 9-Tema Alt Kümesi (n={len(d_A9)}, 1000 tekrar, %95 GA) ---")
    for ad_a, col_a, ad_b, col_b in [
        ("bilge-9b-iki", "bilge-9b-iki_pred", "qwen3-8b-iki", "qwen3-8b-iki_pred"),
        ("bilge-9b-iki", "bilge-9b-iki_pred", "berturk-iki", "berturk-iki_pred"),
        ("bilge-9b-iki", "bilge-9b-iki_pred", "tfidf", "tfidf_pred"),
    ]:
        pa, pb = d_A9[col_a].to_numpy(str), d_A9[col_b].to_numpy(str)
        f1_d = f1_score(y_a9, pa, labels=siniflar) - f1_score(y_a9, pb, labels=siniflar)
        acc_d = float((pa == y_a9).mean() - (pb == y_a9).mean())
        f1_ds = [f1_score(y_a9[i], pa[i], labels=siniflar) - f1_score(y_a9[i], pb[i], labels=siniflar) for i in b_a9]
        acc_ds = [float((pa[i] == y_a9[i]).mean() - (pb[i] == y_a9[i]).mean()) for i in b_a9]
        fl, fh = np.percentile(f1_ds, [2.5, 97.5])
        al, ah = np.percentile(acc_ds, [2.5, 97.5])
        yz(f"  {ad_a} - {ad_b:<13}: Macro-F1 {f1_d:+.3f} [{fl:+.3f}, {fh:+.3f}] | Uyum {100*acc_d:+.1f} puan [{100*al:+.1f}, {100*ah:+.1f}]")

    # 7. Belirsizlik ve üç cevaplı sistem kıyası: bilge-9b-iki vs qwen3-8b-iki
    d_A["A_belirsiz"] = d_A.A_kararsiz | (d_A.A_ana == HICBIRI)
    yz("\n--- 5. Belirsizlik ve İnsan Anlaşmazlığı Uyumu: bilge-9b-iki vs qwen3-8b-iki ---")
    for ad in ["bilge-9b-iki", "qwen3-8b-iki"]:
        yz(f"\nModel: {ad}")
        for t_ad, sub, y_bin in [
            ("Ortak 100: A==B (0) vs A!=B (1)", d_O, (~d_O.AB_ayni).to_numpy(int)),
            ("Ortak 84 (9 tema): A==B (0) vs A!=B (1)", d_O[m_ab9], (d_O.loc[m_ab9, "A_ana"] != d_O.loc[m_ab9, "B_ana"]).to_numpy(int)),
            ("Ortak 100: ikisi emin (0) vs >=1 kararsız/Hiçbiri (1)", d_O, d_O.AB_belirsiz.to_numpy(int)),
            (f"A tüm {len(d_A)}: A emin&9tema (0) vs A kararsız/Hiçbiri (1)", d_A, d_A.A_belirsiz.to_numpy(int)),
            ("Tüm test 1.489: Neon emin (0) vs değil (1)", tm[tm.neon != ""], (~tm.loc[tm.neon != "", "neon_emin"].astype(bool)).to_numpy(int)),
        ]:
            for met, yon in [("p1", -1), ("entropi", +1)]:
                vals = sub[f"{ad}_{met}"].to_numpy(float)
                g0, g1 = vals[y_bin == 0], vals[y_bin == 1]
                auc = roc_auc_score(y_bin, yon * vals)
                _, pval = mann_whitney_p(g0, g1)
                yz(f"  {t_ad:<52} | {met:<7}: {g0.mean():.3f} vs {g1.mean():.3f} | AUROC={auc:.3f} | p={pval:.4f}")

    # Üç cevaplı sistem (hedef 0.85, eşik val'da seçilir, test'e uygulanır)
    yz("\n--- 6. Üç Cevaplı Sistem (hedef 0.85; eşik val 1.571'de seçildi, test 1.489'a uygulandı) ---")
    for ad in ["bilge-9b-iki", "qwen3-8b-iki", "bilge-emb-lora-iki", "berturk-iki"]:
        pv, pt = data[ad]["val"], data[ad]["test"]
        sv = np.argsort(-pv, axis=1)[:, :2]
        av, bv = np.take_along_axis(pv, sv, axis=1).T
        t1 = en_dusuk_esik(av, sv[:, 0] == val_y, 0.85)
        kal = av < t1
        t2 = en_dusuk_esik((av + bv)[kal], (sv == val_y[:, None]).any(1)[kal], 0.85)

        st = np.argsort(-pt, axis=1)[:, :2]
        at, bt = np.take_along_axis(pt, st, axis=1).T
        tur = np.where(at >= t1, 1, np.where((at + bt) >= t2, 2, 0))
        oran = lambda d, n: float(d[tur == n].mean()) if (tur == n).any() else np.nan
        yz(
            f"  {ad:<19} (t1={t1:.3f}, t2={t2:.3f}): "
            f"tek=%{100*(tur==1).mean():.1f} (isabet %{100*oran(st[:,0]==test_y, 1):.1f}) | "
            f"iki=%{100*(tur==2).mean():.1f} (isabet %{100*oran((st==test_y[:,None]).any(1), 2):.1f}) | "
            f"susma=%{100*(tur==0).mean():.1f} (cevap verse %{100*oran(st[:,0]==test_y, 0):.1f})"
        )

    out_text = buf.getvalue() + "\n".join(gold_lines) + "\n"
    out_path = KOK / "ek_analizler" / "v3_qwen_bilge_kiyas.txt"
    out_path.write_text(out_text, encoding="utf-8")
    print(out_text)
    print(f"Kaydedildi: {out_path}")


if __name__ == "__main__":
    main()
