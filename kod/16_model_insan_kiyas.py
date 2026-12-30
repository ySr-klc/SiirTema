"""5 katlı model sonuçlarını (TF-IDF, BERTurk, Bilge 9B) insan (gold) ve LLM etiketleriyle karşılaştırır.

Kullanılan dosyalar (hiçbir orijinal veri dosyası değiştirilmez):
- veri/siirler_v3.csv, veri/katlar.csv
- sonuclar_5kat/{model}__tur{k}/olasilik.npz, tahminler.csv, tek_iki_susma.csv
- veri/gold/gold_A_2026-12-21.csv, veri/gold/gold_B_2026-12-21.csv
- veri/neon_etiketleri.csv, veri/claude_etiketleri.csv

Çıktılar (metin içermez, telif kuralına uygun):
- sonuclar_5kat/insan_kiyas_ozet.txt
- sonuclar_5kat/gold_model_kiyas.csv
"""

from __future__ import annotations

import io
import math
from pathlib import Path

import numpy as np
import pandas as pd

_scipy_mwu = None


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

KOK = Path(__file__).resolve().parent.parent
SONUC = KOK / "sonuclar_5kat"
MODELLER = ["tfidf", "berturk-iki", "bilge-9b-iki"]
KAT = [1, 2, 3, 4, 5]
HEDEF = 0.85
HICBIRI = "Hiçbiri / belirsiz"


def en_dusuk_esik(g: np.ndarray, dogru: np.ndarray, hedef: float) -> float:
    """siir_5kat.ipynb hücre 16 ile birebir aynı."""
    if not len(g):
        return float(np.inf)
    s = np.argsort(-g, kind="stable")
    gs = g[s]
    isabet = np.cumsum(dogru[s]) / np.arange(1, len(g) + 1)
    son = np.append(gs[1:] != gs[:-1], True)
    u = np.flatnonzero((isabet >= hedef) & son & (np.arange(len(g)) >= 19))
    return float(gs[u[-1]]) if len(u) else float(np.inf)


def uc_cevap(o: np.ndarray, kat_dizi: np.ndarray, y: np.ndarray, hedef: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Her turun eşiklerini öteki 4 kattan seçer. 1: tek tema, 2: iki tema, 0: susma."""
    s = np.argsort(-o, axis=1)[:, :2]
    a, b = np.take_along_axis(o, s, axis=1).T
    tur = np.zeros(len(o), dtype=int)
    esik_kaydi = []
    for k in KAT:
        q, m = (kat_dizi != k), (kat_dizi == k)
        t1 = en_dusuk_esik(a[q], (s[:, 0] == y)[q], hedef)
        kal = q & (a < t1)
        t2 = en_dusuk_esik((a + b)[kal], (s == y[:, None]).any(1)[kal], hedef)
        tur[m] = np.where(a[m] >= t1, 1, np.where((a + b)[m] >= t2, 2, 0))
        esik_kaydi.append((k, t1, t2))
    return tur, s, np.array(esik_kaydi)


def entropy_np(p: np.ndarray) -> np.ndarray:
    q = np.clip(p, 1e-12, 1.0)
    return -(q * np.log(q)).sum(axis=1)


def normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def mann_whitney_p(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """İki yönlü Mann-Whitney U (eşitlik düzeltmeli) ve p-değeri. scipy varsa onu kullanır."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]
    if len(x) == 0 or len(y) == 0:
        return np.nan, np.nan
    if _scipy_mwu is not None:
        res = _scipy_mwu(x, y, alternative="two-sided")
        return float(res.statistic), float(res.pvalue)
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
    z = (abs(u1 - mu) - 0.5) / math.sqrt(var)
    z = max(z, 0.0)
    p = 2.0 * (1.0 - normal_cdf(z))
    return float(u1), float(min(max(p, 0.0), 1.0))


def makro_f1(y_true: np.ndarray, y_pred: np.ndarray, siniflar: list[str]) -> float:
    return float(f1_score(y_true, y_pred, labels=siniflar, average="macro", zero_division=0))


def bootstrap_makro_f1(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    siniflar: list[str],
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    vals = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        vals[i] = makro_f1(y_true[idx], y_pred[idx], siniflar)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def oran_bootstrap(mask: np.ndarray, n_boot: int = 1000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    m = np.asarray(mask, dtype=float)
    n = len(m)
    vals = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        vals[i] = m[idx].mean()
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def uyum_satiri(
    sub: pd.DataFrame,
    pred_col: str,
    ref1_col: str,
    ref2_col: str,
    siniflar: list[str],
) -> dict:
    """pred_col için ref1_col/ref2_col'a uyum metriklerini döndürür."""
    valid = sub[pred_col].astype(str).str.len() > 0
    s = sub[valid].copy()
    n_all = len(s)
    if n_all == 0:
        return dict(n_all=0)

    r1 = s[ref1_col].to_numpy(str)
    r2 = s[ref2_col].to_numpy(str)
    p = s[pred_col].to_numpy(str)

    uyum_tum = float((p == r1).mean())
    lo_t, hi_t = oran_bootstrap(p == r1)

    m9 = np.isin(r1, siniflar)
    n9 = int(m9.sum())
    if n9 > 0:
        r1_9 = r1[m9]
        r2_9 = r2[m9]
        p_9 = p[m9]
        uyum_9 = float((p_9 == r1_9).mean())
        mf1 = makro_f1(r1_9, p_9, siniflar)
        mf1_lo, mf1_hi = bootstrap_makro_f1(r1_9, p_9, siniflar)
        kap_9 = float(cohen_kappa_score(r1_9, p_9, labels=siniflar))
        esnek_9 = float(((p_9 == r1_9) | ((r2_9 != "") & (p_9 == r2_9))).mean())
        puanli_9 = float(((p_9 == r1_9).astype(float) + 0.5 * ((r2_9 != "") & (p_9 == r2_9)).astype(float)).mean())
    else:
        uyum_9 = mf1 = mf1_lo = mf1_hi = kap_9 = esnek_9 = puanli_9 = np.nan

    esnek_tum = float(((p == r1) | ((r2 != "") & (p == r2))).mean())
    puanli_tum = float(((p == r1).astype(float) + 0.5 * ((r2 != "") & (p == r2)).astype(float)).mean())

    return dict(
        n_all=n_all,
        uyum_tum=uyum_tum,
        uyum_tum_lo=lo_t,
        uyum_tum_hi=hi_t,
        n9=n9,
        uyum_9=uyum_9,
        mf1_9=mf1,
        mf1_lo=mf1_lo,
        mf1_hi=mf1_hi,
        kappa_9=kap_9,
        esnek_9=esnek_9,
        puanli_9=puanli_9,
        esnek_tum=esnek_tum,
        puanli_tum=puanli_tum,
    )


def format_tablo_uyum(baslik: str, satirlar: list[tuple[str, dict]], out: list[str]) -> None:
    out.append(f"\n--- {baslik} ---")
    header = (
        f"{'Kaynak':<14} | {'n':>4} | {'Tüm%':>6} {'[%95]':>11} | "
        f"{'n9':>4} | {'9Tema%':>6} | {'Macro-F1 [%95]':>18} | {'Kappa':>6} | "
        f"{'Esnek9%':>7} | {'Puanlı9':>7}"
    )
    out.append(header)
    out.append("-" * len(header))
    for ad, d in satirlar:
        if d.get("n_all", 0) == 0:
            out.append(f"{ad:<14} | veri yok")
            continue
        out.append(
            f"{ad:<14} | {d['n_all']:>4d} | {100*d['uyum_tum']:>5.1f}% "
            f"[{100*d['uyum_tum_lo']:>4.1f}-{100*d['uyum_tum_hi']:>4.1f}] | "
            f"{d['n9']:>4d} | {100*d['uyum_9']:>5.1f}% | "
            f"{d['mf1_9']:>5.3f} [{d['mf1_lo']:>5.3f}-{d['mf1_hi']:>5.3f}] | "
            f"{d['kappa_9']:>6.3f} | {100*d['esnek_9']:>6.1f}% | {d['puanli_9']:>7.3f}"
        )


def main() -> None:
    buf = io.StringIO()

    def yaz(s: str = "") -> None:
        buf.write(s + "\n")

    # 1. Ana veri ve katlar
    df = pd.read_csv(KOK / "veri" / "siirler_v3.csv", encoding="utf-8-sig", keep_default_na=False)
    kat = pd.read_csv(KOK / "veri" / "katlar.csv", encoding="utf-8-sig", keep_default_na=False).drop(columns="sair")
    df = df.merge(kat, on="siir_id", how="inner", validate="1:1")
    assert len(df) == len(kat), f"Satır uyuşmazlığı: {len(df)} != {len(kat)}"
    assert (df.kapsamda == 1).all(), "Kapsam dışı şiir var"
    assert (df.groupby("sair").kat.nunique() == 1).all(), "Şair sızıntısı var"

    siniflar = sorted(df.yeni_etiket.unique())
    assert len(siniflar) == 9
    s2i = {s: i for i, s in enumerate(siniflar)}
    sinif_arr = np.array(siniflar)
    y = df.yeni_etiket.map(s2i).to_numpy()
    kat_dizi = df.kat.to_numpy(int)

    yaz("=" * 90)
    yaz("5 KATLI MODEL SONUÇLARI vs İNSAN (GOLD) VE LLM ETİKETLERİ — DOĞRULAMA & ANALİZ")
    yaz("=" * 90)
    yaz(f"Kapsam: {len(df)} şiir, {df.sair.nunique()} şair | scipy: {'var' if _scipy_mwu else 'yok (dahili rank testi)'}")

    # 2. Olasılıkları yükle ve tahminler.csv / tek_iki_susma.csv ile doğrula
    P: dict[str, np.ndarray] = {}
    for ad in MODELLER:
        tam = np.full((len(df), len(siniflar)), np.nan, dtype=np.float64)
        for k in KAT:
            npz_path = SONUC / f"{ad}__tur{k}" / "olasilik.npz"
            assert npz_path.exists(), f"Eksik: {npz_path}"
            z = np.load(npz_path)
            m = kat_dizi == k
            assert (z["test_id"] == df.loc[m, "siir_id"].to_numpy(str)).all(), f"ID sırası uyuşmuyor: {ad} tur {k}"
            tam[m] = z["test"]
        assert not np.isnan(tam).any(), f"NaN var: {ad}"
        P[ad] = tam

    tah = pd.read_csv(SONUC / "tahminler.csv", encoding="utf-8-sig", keep_default_na=False)
    assert (tah.siir_id.to_numpy(str) == df.siir_id.to_numpy(str)).all(), "tahminler.csv sırası farklı"
    for ad in MODELLER:
        pred_lbl = sinif_arr[P[ad].argmax(axis=1)]
        assert (pred_lbl == tah[ad].to_numpy(str)).all(), f"tahminler.csv uyuşmazlığı: {ad}"
    yaz("[OK] 15 olasilik.npz dosyası katlar.csv ve tahminler.csv ile %100 birebir eşleşti.")

    bir = pd.read_csv(SONUC / "birlesik.csv", encoding="utf-8-sig")
    tis = pd.read_csv(SONUC / "tek_iki_susma.csv", encoding="utf-8-sig")

    yaz("\n--- 1. Genel 5 Katlı Skorlar (Hydrogen etiketine göre, doğrulama) ---")
    UC: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for ad in MODELLER:
        p = P[ad]
        acc = float((p.argmax(1) == y).mean())
        mf1 = float(f1_score(y, p.argmax(1), labels=range(9), average="macro"))
        row_b = bir[bir.model == ad].iloc[0]
        assert abs(acc - float(row_b.accuracy)) < 1e-4, f"{ad} acc uyuşmazlığı"
        assert abs(mf1 - float(row_b.macro_f1)) < 1e-4, f"{ad} mf1 uyuşmazlığı"
        tur, top2, esikler = uc_cevap(p, kat_dizi, y, HEDEF)
        UC[ad] = (tur, top2)
        row_t = tis[(tis.model == ad) & (tis.hedef == HEDEF)].iloc[0]
        t_tek, t_iki, t_sus = (tur == 1).mean(), (tur == 2).mean(), (tur == 0).mean()
        assert abs(t_tek - float(row_t.tek_tema)) < 1e-4
        assert abs(t_iki - float(row_t.iki_tema)) < 1e-4
        assert abs(t_sus - float(row_t.susma)) < 1e-4
        yaz(
            f"  {ad:<13}: Doğruluk={acc:.3f} | Macro-F1={mf1:.3f} | "
            f"Üç cevap (hedef 0.85): tek=%{100*t_tek:.1f}, iki=%{100*t_iki:.1f}, susma=%{100*t_sus:.1f}"
        )
        if ad == "bilge-9b-iki":
            esik_str = ", ".join([f"tur{int(k)}:t1={t1:.3f}/t2={t2:.3f}" for k, t1, t2 in esikler])
            yaz(f"    (Bilge 9B kat eşikleri: {esik_str})")

    # 3. Gold ve LLM dosyalarını yükle
    ga_eski = pd.read_csv(KOK / "veri" / "gold" / "gold_A_2026-12-21.csv", encoding="utf-8-sig", keep_default_na=False)
    eski_dolu_ids = set(ga_eski.loc[ga_eski.birincil_tema != "", "siir_id"].astype(str))
    ga = pd.read_csv(KOK / "veri" / "gold" / "gold_A_2026-12-22.csv", encoding="utf-8-sig", keep_default_na=False)
    gb = pd.read_csv(KOK / "veri" / "gold" / "gold_B_2026-12-21.csv", encoding="utf-8-sig", keep_default_na=False)
    neon = pd.read_csv(KOK / "veri" / "neon_etiketleri.csv", encoding="utf-8-sig", keep_default_na=False)
    claude = pd.read_csv(KOK / "veri" / "claude_etiketleri.csv", encoding="utf-8-sig", keep_default_na=False)

    assert len(ga) == 336, f"gold_A satır sayısı beklenmeyen: {len(ga)}"
    assert (ga.birincil_tema != "").all(), f"gold_A boş etiket var: {(ga.birincil_tema == '').sum()}"
    assert ga.siir_id.is_unique, "gold_A duplicate siir_id"
    assert gb.siir_id.is_unique, "gold_B duplicate siir_id"

    # Ana tabloya model bilgilerini ekle (şiir metni ALINMAZ)
    base = df[
        ["siir_id", "sair", "siir_baslik", "kat", "split", "ceviri", "kirpik", "etiket_v1", "yeni_etiket", "ikinci_etiket"]
    ].copy()
    base["kolay"] = base.etiket_v1 == base.yeni_etiket
    for ad in MODELLER:
        p = P[ad]
        tur, top2 = UC[ad]
        base[f"{ad}_pred"] = sinif_arr[top2[:, 0]]
        base[f"{ad}_pred2"] = sinif_arr[top2[:, 1]]
        base[f"{ad}_p1"] = np.take_along_axis(p, top2[:, [0]], axis=1).ravel()
        base[f"{ad}_p2"] = np.take_along_axis(p, top2[:, [1]], axis=1).ravel()
        base[f"{ad}_p12"] = base[f"{ad}_p1"] + base[f"{ad}_p2"]
        base[f"{ad}_entropi"] = entropy_np(p)
        base[f"{ad}_karar"] = tur  # 1: tek, 2: iki, 0: susma

    neon_sub = neon[["siir_id", "neon", "neon_iki", "emin"]].copy()
    neon_sub["neon_emin"] = neon_sub["emin"].astype(str).str.lower() == "true"
    neon_sub = neon_sub.drop(columns=["emin"])

    claude_sub = claude[["siir_id", "ana", "ikinci", "kor"]].rename(
        columns={"ana": "claude", "ikinci": "claude_iki", "kor": "claude_kor"}
    )

    ga_sub = ga[["siir_id", "birincil_tema", "ikincil_tema", "kararsiz", "pilot"]].rename(
        columns={
            "birincil_tema": "A_ana",
            "ikincil_tema": "A_iki",
            "kararsiz": "A_kararsiz_raw",
            "pilot": "A_pilot",
        }
    )
    ga_sub["A_kararsiz"] = ga_sub["A_kararsiz_raw"].astype(str) == "1"

    gb_sub = gb[["siir_id", "birincil_tema", "ikincil_tema", "kararsiz", "pilot"]].rename(
        columns={
            "birincil_tema": "B_ana",
            "ikincil_tema": "B_iki",
            "kararsiz": "B_kararsiz_raw",
            "pilot": "B_pilot",
        }
    )
    gb_sub["B_kararsiz"] = gb_sub["B_kararsiz_raw"].astype(str) == "1"

    gold_ids = sorted(set(ga_sub.siir_id) | set(gb_sub.siir_id))
    g = base[base.siir_id.isin(gold_ids)].copy()
    g = g.merge(ga_sub, on="siir_id", how="left")
    g = g.merge(gb_sub, on="siir_id", how="left")
    g = g.merge(neon_sub, on="siir_id", how="left")
    g = g.merge(claude_sub, on="siir_id", how="left")
    for col in ["A_ana", "A_iki", "B_ana", "B_iki", "neon", "neon_iki", "claude", "claude_iki"]:
        g[col] = g[col].fillna("")

    g["has_A"] = g["A_ana"] != ""
    g["has_B"] = g["B_ana"] != ""
    g["ortak"] = g["has_A"] & g["has_B"]
    g["A_kararsiz"] = g["A_kararsiz"].fillna(False).astype(bool)
    g["B_kararsiz"] = g["B_kararsiz"].fillna(False).astype(bool)
    g["A_belirsiz_veya_hicbiri"] = g["has_A"] & (g["A_kararsiz"] | (g["A_ana"] == HICBIRI))
    g["B_belirsiz_veya_hicbiri"] = g["has_B"] & (g["B_kararsiz"] | (g["B_ana"] == HICBIRI))

    in_df_A = ga_sub.siir_id.isin(base.siir_id).sum()
    in_df_B = gb_sub.siir_id.isin(base.siir_id).sum()
    ortak_all = set(ga_sub.siir_id) & set(gb_sub.siir_id)
    ortak_in_df = g.ortak.sum()

    yaz("\n--- 2. Gold Veri Kapsam Kontrolü ---")
    yaz(f"gold_A: {len(ga_sub)} satır / {int((ga_sub.A_ana != '').sum())} etiketli (15.381 kapsamda: {in_df_A})")
    yaz(f"gold_B: {len(gb_sub)} satır / {int((gb_sub.B_ana != '').sum())} etiketli (15.381 kapsamda: {in_df_B})")
    yaz(f"Ortak A∩B (etiketli): {len(ortak_all)} satır içinde {ortak_in_df} kapsamda ve ikisi de etiketli")

    d_A = g[g.has_A].copy()
    d_B = g[g.has_B].copy()
    d_O = g[g.ortak].copy()

    yaz(f"Ortak {len(d_O)} şiir dağılımı:")
    yaz(f"  split: {d_O.split.value_counts().to_dict()}")
    yaz(f"  kat:   {d_O.kat.value_counts().sort_index().to_dict()}")
    yaz(f"  kolay (eski==yeni Hydrogen): {int(d_O.kolay.sum())} | zor: {int((~d_O.kolay).sum())}")
    yaz(f"  çeviri: {int((d_O.ceviri == 1).sum())} | kırpık: {int((d_O.kirpik == 1).sum())}")
    yaz(f"  Neon kaydı olan: {int((d_O.neon != '').sum())} | Claude kaydı olan: {int((d_O.claude != '').sum())}")

    # 4. A-B uyumu (sanity check)
    ab_same_all = float((d_O.A_ana == d_O.B_ana).mean())
    labels_10 = siniflar + [HICBIRI]
    ab_kappa_10 = float(cohen_kappa_score(d_O.A_ana, d_O.B_ana, labels=labels_10))
    m_ab9 = d_O.A_ana.isin(siniflar) & d_O.B_ana.isin(siniflar)
    ab_same_9 = float((d_O.loc[m_ab9, "A_ana"] == d_O.loc[m_ab9, "B_ana"]).mean())
    ab_kappa_9 = float(cohen_kappa_score(d_O.loc[m_ab9, "A_ana"], d_O.loc[m_ab9, "B_ana"], labels=siniflar))
    # İkinci temalarla örtüşme: {A1, A2} ∩ {B1, B2} != ∅ (Hiçbiri hariç)
    def ortusme_fn(row) -> bool:
        sa = {x for x in (row.A_ana, row.A_iki) if x and x != HICBIRI}
        sb = {x for x in (row.B_ana, row.B_iki) if x and x != HICBIRI}
        return bool(sa & sb)

    def ortusme_dahil_fn(row) -> bool:
        sa = {x for x in (row.A_ana, row.A_iki) if x}
        sb = {x for x in (row.B_ana, row.B_iki) if x}
        return bool(sa & sb)

    ab_ortusme_all = float(d_O.apply(ortusme_fn, axis=1).mean())
    ab_ortusme_dahil = float(d_O.apply(ortusme_dahil_fn, axis=1).mean())
    ab_ortusme_9 = float(d_O[m_ab9].apply(ortusme_fn, axis=1).mean())
    d_O["AB_ayni"] = d_O.A_ana == d_O.B_ana
    d_O["AB_kararsiz_veya_hicbiri"] = d_O.A_belirsiz_veya_hicbiri | d_O.B_belirsiz_veya_hicbiri

    # Aynı bayrakları g içine de yaz
    g["AB_ayni"] = g.ortak & (g.A_ana == g.B_ana)
    g["AB_kararsiz_veya_hicbiri"] = g.ortak & (g.A_belirsiz_veya_hicbiri | g.B_belirsiz_veya_hicbiri)

    yaz("\n--- 3. İnsan–İnsan (A–B) Uyumu (Doğrulama: özet %55, kappa 0.50, örtüşme %72) ---")
    yaz(f"  Tüm ortak (n={len(d_O)}): ana tema aynı = %{100*ab_same_all:.1f} | kappa(10 sınıf) = {ab_kappa_10:.3f} | ikinci temalarla örtüşme (Hiçbiri hariç) = %{100*ab_ortusme_all:.1f} | (Hiçbiri dahil) = %{100*ab_ortusme_dahil:.1f}")
    yaz(f"  İkisi de 9 temada (n={int(m_ab9.sum())}): ana tema aynı = %{100*ab_same_9:.1f} | kappa(9 sınıf) = {ab_kappa_9:.3f} | örtüşme = %{100*ab_ortusme_9:.1f}")
    yaz(f"  A kararsız={int(d_O.A_kararsiz.sum())}, A Hiçbiri={int((d_O.A_ana==HICBIRI).sum())}, B kararsız={int(d_O.B_kararsiz.sum())}, B Hiçbiri={int((d_O.B_ana==HICBIRI).sum())}")
    yaz(f"  En az bir insan kararsız veya 'Hiçbiri' (ortak 100): {int(d_O.AB_kararsiz_veya_hicbiri.sum())} şiir")
    yaz(f"  A'nın tümü (n={len(d_A)}): kararsız={int(d_A.A_kararsiz.sum())}, Hiçbiri={int((d_A.A_ana==HICBIRI).sum())}, kararsız veya Hiçbiri={int(d_A.A_belirsiz_veya_hicbiri.sum())}")
    yaz(f"  B'nin tümü (n={len(d_B)}): kararsız={int(d_B.B_kararsiz.sum())}, Hiçbiri={int((d_B.B_ana==HICBIRI).sum())}, kararsız veya Hiçbiri={int(d_B.B_belirsiz_veya_hicbiri.sum())}")

    # 5. Model & LLM uyum tabloları
    kaynaklar = [
        ("Hydrogen", "yeni_etiket"),
        ("Neon", "neon"),
        ("Claude", "claude"),
        ("TF-IDF", "tfidf_pred"),
        ("BERTurk", "berturk-iki_pred"),
        ("Bilge 9B", "bilge-9b-iki_pred"),
    ]
    out_lines: list[str] = []

    format_tablo_uyum(
        "4a. Ortak 100 Şiir — A'ya Uyum (Katı + 9-tema Macro-F1 + Ek Bilgi)",
        [(ad, uyum_satiri(d_O, col, "A_ana", "A_iki", siniflar)) for ad, col in kaynaklar],
        out_lines,
    )
    format_tablo_uyum(
        "4b. Ortak 100 Şiir — B'ye Uyum (Katı + 9-tema Macro-F1 + Ek Bilgi)",
        [(ad, uyum_satiri(d_O, col, "B_ana", "B_iki", siniflar)) for ad, col in kaynaklar],
        out_lines,
    )
    # Ek bilgi: A veya B'den en az biriyle uyum (ortak 100)
    out_lines.append("\n--- 4c. Ek Bilgi: Ortak 100 Şiirde A veya B'den EN AZ BİRİYLE ana tema uyumu ---")
    for ad, col in kaynaklar:
        valid = d_O[col].astype(str).str.len() > 0
        s = d_O[valid]
        oran = float(((s[col] == s["A_ana"]) | (s[col] == s["B_ana"])).mean())
        out_lines.append(f"  {ad:<12} (n={len(s):>3d}): %{100*oran:.1f}")

    # Çekirdek: A == B ve 9 temadan biri
    d_core = d_O[d_O.AB_ayni & d_O.A_ana.isin(siniflar)].copy()
    format_tablo_uyum(
        f"4d. Net Çekirdek (A == B ve 9 temada, n={len(d_core)}) — A=B Etiketine Uyum",
        [(ad, uyum_satiri(d_core, col, "A_ana", "A_iki", siniflar)) for ad, col in kaynaklar],
        out_lines,
    )

    # Tüm A ve tüm B
    format_tablo_uyum(
        f"4e. A'nın Tüm Şiirleri (n={len(d_A)}) — A'ya Uyum",
        [(ad, uyum_satiri(d_A, col, "A_ana", "A_iki", siniflar)) for ad, col in kaynaklar],
        out_lines,
    )
    # Eşleştirilmiş bootstrap farkları (A tüm 336, 9-tema alt kümesi, 1000 tekrar)
    d_A9 = d_A[d_A.A_ana.isin(siniflar)].reset_index(drop=True)
    y_a9 = d_A9.A_ana.to_numpy(str)
    rng_b = np.random.default_rng(42)
    b_idx_a9 = [rng_b.integers(0, len(d_A9), size=len(d_A9)) for _ in range(1000)]
    out_lines.append(f"\n--- 4e-2. Eşleştirilmiş Bootstrap Farkları — A 9-Tema Alt Kümesi (n={len(d_A9)}, 1000 tekrar, %95 GA) ---")
    for ad_a, col_a, ad_b, col_b in [
        ("Bilge 9B", "bilge-9b-iki_pred", "BERTurk", "berturk-iki_pred"),
        ("Bilge 9B", "bilge-9b-iki_pred", "TF-IDF", "tfidf_pred"),
        ("Hydrogen", "yeni_etiket", "Bilge 9B", "bilge-9b-iki_pred"),
    ]:
        pa = d_A9[col_a].to_numpy(str)
        pb = d_A9[col_b].to_numpy(str)
        f1_diff = f1_score(y_a9, pa, labels=siniflar) - f1_score(y_a9, pb, labels=siniflar)
        acc_diff = float((pa == y_a9).mean() - (pb == y_a9).mean())
        f1_ds = [f1_score(y_a9[i], pa[i], labels=siniflar) - f1_score(y_a9[i], pb[i], labels=siniflar) for i in b_idx_a9]
        acc_ds = [float((pa[i] == y_a9[i]).mean() - (pb[i] == y_a9[i]).mean()) for i in b_idx_a9]
        f_lo, f_hi = np.percentile(f1_ds, [2.5, 97.5])
        a_lo, a_hi = np.percentile(acc_ds, [2.5, 97.5])
        out_lines.append(
            f"  {ad_a} - {ad_b:<8}: Macro-F1 {f1_diff:+.3f} [{f_lo:+.3f}, {f_hi:+.3f}] | "
            f"Uyum {100*acc_diff:+.1f} puan [{100*a_lo:+.1f}, {100*a_hi:+.1f}]"
        )

    # A etiketleme kalite ve süre kontrolü (ilk 168 vs yeni 168)
    out_lines.append("\n--- 4e-3. A Etiketleme Kalite ve Süre Kontrolü (336 şiir: ilk 168 vs yeni 168) ---")
    out_lines.append("  Tema dağılımı (336 şiir):")
    vc_a = d_A.A_ana.value_counts()
    for t_ad in [*siniflar, HICBIRI]:
        out_lines.append(f"    {t_ad:<22}: {int(vc_a.get(t_ad, 0)):>3d}")
    ga_t = ga[["siir_id", "zaman"]].copy()
    ga_t["ts"] = pd.to_datetime(ga_t["zaman"], utc=True, errors="coerce")
    ga_t["grup"] = np.where(ga_t["siir_id"].isin(eski_dolu_ids), "ilk_168", "yeni_168")
    ga_t["toplu"] = ga_t["zaman"].astype(str).str.startswith("2026-12-20T06:43")
    # Oturum içi ardışık süreler (toplu aktarım hariç, >600 sn aralar oturum sonu sayılır)
    sure_kayit = []
    valid_t = ga_t[~ga_t["toplu"] & ga_t["ts"].notna()].sort_values("ts").reset_index(drop=True)
    valid_t["dt"] = valid_t["ts"].diff().dt.total_seconds()
    in_sess = valid_t[valid_t["dt"].notna() & (valid_t["dt"] >= 0) & (valid_t["dt"] <= 600)]

    # İlk 168 ile ortak 100 değişti mi kontrol et
    eski_map = ga_eski[ga_eski.birincil_tema != ""].set_index("siir_id")["birincil_tema"].to_dict()
    yeni_map = ga.set_index("siir_id")["birincil_tema"].to_dict()
    degisen_168 = [sid for sid, v in eski_map.items() if yeni_map.get(sid) != v]
    out_lines.append(f"  21 Aralık dosyasındaki 168 etiketten değişen: {len(degisen_168)} şiir")
    for gr_ad in ["ilk_168", "yeni_168"]:
        sg = d_A[d_A.siir_id.isin(ga_t.loc[ga_t.grup == gr_ad, "siir_id"])]
        dt_g = in_sess.loc[in_sess.grup == gr_ad, "dt"]
        hic_o = (sg.A_ana == HICBIRI).mean()
        kar_o = sg.A_kararsiz.mean()
        iki_o = (sg.A_iki != "").mean()
        hyd_o = (sg.yeni_etiket == sg.A_ana).mean()
        blg_o = (sg["bilge-9b-iki_pred"] == sg.A_ana).mean()
        out_lines.append(
            f"  {gr_ad:<8} (n={len(sg):>3d}): Hiçbiri=%{100*hic_o:.1f} ({int((sg.A_ana==HICBIRI).sum())}) | "
            f"kararsız=%{100*kar_o:.1f} ({int(sg.A_kararsiz.sum())}) | "
            f"2.tema=%{100*iki_o:.1f} ({int((sg.A_iki!='').sum())}) | "
            f"Hyd uyum=%{100*hyd_o:.1f} | Bilge uyum=%{100*blg_o:.1f}"
        )
        if len(dt_g):
            out_lines.append(
                f"    süre (n_aralık={len(dt_g):>3d}, <=600sn, toplu hariç): "
                f"medyan={dt_g.median():.1f} sn | ort={dt_g.mean():.1f} sn | <10 sn={int((dt_g < 10).sum())}"
            )
    format_tablo_uyum(
        f"4f. B'nin Tüm Şiirleri (n={len(d_B)}) — B'ye Uyum",
        [(ad, uyum_satiri(d_B, col, "B_ana", "B_iki", siniflar)) for ad, col in kaynaklar],
        out_lines,
    )

    # 3 LLM'in ortak 100'deki ve 24 belirsiz şiirdeki uyumu (özet kontrol)
    d_O_3 = d_O[(d_O.neon != "") & (d_O.claude != "")].copy()
    if len(d_O_3):
        uc_hem = (d_O_3.yeni_etiket == d_O_3.neon) & (d_O_3.neon == d_O_3.claude)
        d_O_24 = d_O_3[d_O_3.AB_kararsiz_veya_hicbiri]
        uc_hem_24 = (d_O_24.yeni_etiket == d_O_24.neon) & (d_O_24.neon == d_O_24.claude)
        out_lines.append(
            f"\n[Kontrol] 3 LLM ortak 100'de (n={len(d_O_3)}) tamamen hemfikir: %{100*uc_hem.mean():.1f} | "
            f"İnsan kararsız/Hiçbiri (n={len(d_O_24)}) içinde tamamen hemfikir: %{100*uc_hem_24.mean():.1f}"
        )

    # Hydrogen'e uyum (ortak 100 ve tüm A içinde, modellerin normal test zorluğuyla farkı görmek için)
    out_lines.append("\n--- 4g. Bağlam: Gold Şiirlerde Modellerin Hydrogen Etiketine Uyumu ---")
    for label, sub in [(f"Ortak {len(d_O)}", d_O), (f"A tüm {len(d_A)}", d_A), (f"B tüm {len(d_B)}", d_B)]:
        parts = []
        for ad in MODELLER:
            acc_h = (sub[f"{ad}_pred"] == sub["yeni_etiket"]).mean()
            parts.append(f"{ad}=%{100*acc_h:.1f}")
        out_lines.append(f"  {label:<12}: " + " | ".join(parts))

    # 6. İkinci araştırma sorusu: üç cevaplı sistem vs insan belirsizliği
    out_lines.append("\n" + "=" * 90)
    out_lines.append("5. ÜÇ CEVAPLI SİSTEM ('TEK TEMA / İKİ TEMA / EMİN DEĞİLİM') vs İNSAN KARARSIZLIĞI")
    out_lines.append("=" * 90)
    karar_isim = {1: "Tek tema", 2: "İki tema", 0: "Emin değilim"}

    for ad in MODELLER:
        kcol = f"{ad}_karar"
        p1col = f"{ad}_pred"
        p2col = f"{ad}_pred2"

        out_lines.append(f"\n--- 5a. {ad} — A'nın tüm şiirleri (n={len(d_A)}) ---")
        out_lines.append(
            f"{'Karar':<13} | {'n':>3} ({'%':>5}) | {'A ana%':>6} | {'A 2sec%':>7} | "
            f"{'A kararsız%':>11} | {'A Hiçbiri%':>10} | {'A bel/hiç%':>10} | {'A 2.tema%':>9}"
        )
        for kv in [1, 2, 0]:
            s = d_A[d_A[kcol] == kv]
            n = len(s)
            if n == 0:
                out_lines.append(f"{karar_isim[kv]:<13} | {0:>3d} ({0.0:>4.1f}%) |   -    |    -    |      -      |     -      |     -      |    -     ")
                continue
            a_hit = (s[p1col] == s["A_ana"]).mean()
            a_hit2 = ((s[p1col] == s["A_ana"]) | (s[p2col] == s["A_ana"])).mean()
            a_kar = s["A_kararsiz"].mean()
            a_hic = (s["A_ana"] == HICBIRI).mean()
            a_bh = s["A_belirsiz_veya_hicbiri"].mean()
            a_iki = (s["A_iki"] != "").mean()
            out_lines.append(
                f"{karar_isim[kv]:<13} | {n:>3d} ({100*n/len(d_A):>4.1f}%) | {100*a_hit:>5.1f}% | {100*a_hit2:>6.1f}% | "
                f"{100*a_kar:>10.1f}% | {100*a_hic:>9.1f}% | {100*a_bh:>9.1f}% | {100*a_iki:>8.1f}%"
            )

        out_lines.append(f"\n--- 5b. {ad} — B'nin tüm şiirleri (n={len(d_B)}) ---")
        out_lines.append(
            f"{'Karar':<13} | {'n':>3} ({'%':>5}) | {'B ana%':>6} | {'B 2sec%':>7} | "
            f"{'B kararsız%':>11} | {'B Hiçbiri%':>10} | {'B bel/hiç%':>10} | {'B 2.tema%':>9}"
        )
        for kv in [1, 2, 0]:
            s = d_B[d_B[kcol] == kv]
            n = len(s)
            if n == 0:
                out_lines.append(f"{karar_isim[kv]:<13} | {0:>3d} ({0.0:>4.1f}%) |   -    |    -    |      -      |     -      |     -      |    -     ")
                continue
            b_hit = (s[p1col] == s["B_ana"]).mean()
            b_hit2 = ((s[p1col] == s["B_ana"]) | (s[p2col] == s["B_ana"])).mean()
            b_kar = s["B_kararsiz"].mean()
            b_hic = (s["B_ana"] == HICBIRI).mean()
            b_bh = s["B_belirsiz_veya_hicbiri"].mean()
            b_iki = (s["B_iki"] != "").mean()
            out_lines.append(
                f"{karar_isim[kv]:<13} | {n:>3d} ({100*n/len(d_B):>4.1f}%) | {100*b_hit:>5.1f}% | {100*b_hit2:>6.1f}% | "
                f"{100*b_kar:>10.1f}% | {100*b_hic:>9.1f}% | {100*b_bh:>9.1f}% | {100*b_iki:>8.1f}%"
            )

        out_lines.append(f"\n--- 5c. {ad} — Ortak {len(d_O)} Şiir (A∩B) ---")
        out_lines.append(
            f"{'Karar':<13} | {'n':>3} ({'%':>5}) | {'A!=B%':>6} | {'EnAz1Bel/Hiç%':>13} | "
            f"{'A ana%':>6} | {'B ana%':>6} | {'A=B çek.(n)':>12} | {'Hyd%':>5}"
        )
        for kv in [1, 2, 0]:
            s = d_O[d_O[kcol] == kv]
            n = len(s)
            if n == 0:
                out_lines.append(f"{karar_isim[kv]:<13} | {0:>3d} ({0.0:>4.1f}%) |   -    |       -       |   -    |   -    |      -       |   -  ")
                continue
            ab_dis = (~s["AB_ayni"]).mean()
            ab_bh = s["AB_kararsiz_veya_hicbiri"].mean()
            a_hit = (s[p1col] == s["A_ana"]).mean()
            b_hit = (s[p1col] == s["B_ana"]).mean()
            sc = s[s["AB_ayni"] & s["A_ana"].isin(siniflar)]
            c_str = f"{100*(sc[p1col]==sc['A_ana']).mean():>5.1f}% ({len(sc):>2d})" if len(sc) else "  -    ( 0)"
            h_hit = (s[p1col] == s["yeni_etiket"]).mean()
            out_lines.append(
                f"{karar_isim[kv]:<13} | {n:>3d} ({100*n/len(d_O):>4.1f}%) | {100*ab_dis:>5.1f}% | {100*ab_bh:>12.1f}% | "
                f"{100*a_hit:>5.1f}% | {100*b_hit:>5.1f}% | {c_str:>12} | {100*h_hit:>4.1f}%"
            )

    # 7. Sürekli güven / belirsizlik analizi (Mann-Whitney U & AUROC)
    out_lines.append("\n--- 6. Sürekli Güven ve Entropi Analizi (Bilge 9B ağırlıklı + diğer modeller) ---")
    test_tanimlari = [
        ("Ortak 100: A==B (0) vs A!=B (1)", d_O, (~d_O.AB_ayni).to_numpy(int)),
        ("Ortak 100: Her ikisi emin&9tema (0) vs En az 1 kararsız/Hiçbiri (1)", d_O, d_O.AB_kararsiz_veya_hicbiri.to_numpy(int)),
        ("Ortak 100: A!=B (1) [ikisi de 9 temada]", d_O[m_ab9], (d_O.loc[m_ab9, "A_ana"] != d_O.loc[m_ab9, "B_ana"]).to_numpy(int)),
        ("A tüm 168: A emin&9tema (0) vs A kararsız/Hiçbiri (1)", d_A, d_A.A_belirsiz_veya_hicbiri.to_numpy(int)),
        ("B tüm 102: B emin&9tema (0) vs B kararsız/Hiçbiri (1)", d_B, d_B.B_belirsiz_veya_hicbiri.to_numpy(int)),
    ]
    for ad in ["bilge-9b-iki", "berturk-iki", "tfidf"]:
        out_lines.append(f"\nModel: {ad}")
        for t_ad, sub, y_bin in test_tanimlari:
            n0 = int((y_bin == 0).sum())
            n1 = int((y_bin == 1).sum())
            out_lines.append(f"  [{t_ad}]  (grup 0 n={n0}, grup 1 n={n1})")
            for met, yon in [("p1", -1), ("p12", -1), ("entropi", +1)]:
                vals = sub[f"{ad}_{met}"].to_numpy(float)
                g0 = vals[y_bin == 0]
                g1 = vals[y_bin == 1]
                # AUROC: pozitif sınıf (belirsiz/anlaşmaz) için yüksek skor = belirsiz olmalı -> yon*vals
                auc = float(roc_auc_score(y_bin, yon * vals)) if (n0 > 0 and n1 > 0) else np.nan
                _, pval = mann_whitney_p(g0, g1)
                out_lines.append(
                    f"    {met:<7}: g0 ort={g0.mean():.3f} (med {np.median(g0):.3f}) | "
                    f"g1 ort={g1.mean():.3f} (med {np.median(g1):.3f}) | AUROC={auc:.3f} | p={pval:.4f}"
                )

    # 8. Neon "emin değilim" ile Bilge 9B güven/susma kesişimi
    out_lines.append("\n--- 7. Neon 'emin değilim' ile Bilge 9B Karar/Güven İlişkisi ---")
    # (a) Tüm Neon test seti (1.489 şiir)
    neon_all = base.merge(neon_sub, on="siir_id", how="inner")
    out_lines.append(f"Tüm Neon test seti (n={len(neon_all)}): Neon emin={int(neon_all.neon_emin.sum())}, değil={int((~neon_all.neon_emin).sum())}")
    for kv in [1, 2, 0]:
        s = neon_all[neon_all["bilge-9b-iki_karar"] == kv]
        out_lines.append(
            f"  Bilge {karar_isim[kv]:<12} (n={len(s):>4d}): Neon emin değil = %{100*(~s.neon_emin).mean():.1f} ({int((~s.neon_emin).sum())}/{len(s)})"
        )
    y_ne = (~neon_all.neon_emin).to_numpy(int)
    p1_ne = neon_all["bilge-9b-iki_p1"].to_numpy(float)
    ent_ne = neon_all["bilge-9b-iki_entropi"].to_numpy(float)
    _, p_p1 = mann_whitney_p(p1_ne[y_ne == 0], p1_ne[y_ne == 1])
    _, p_ent = mann_whitney_p(ent_ne[y_ne == 0], ent_ne[y_ne == 1])
    out_lines.append(
        f"  Bilge p1 (Neon emin vs değil): ort {p1_ne[y_ne==0].mean():.3f} vs {p1_ne[y_ne==1].mean():.3f} | "
        f"AUROC={roc_auc_score(y_ne, -p1_ne):.3f} | p={p_p1:.2e}"
    )
    out_lines.append(
        f"  Bilge entropi (Neon emin vs değil): ort {ent_ne[y_ne==0].mean():.3f} vs {ent_ne[y_ne==1].mean():.3f} | "
        f"AUROC={roc_auc_score(y_ne, ent_ne):.3f} | p={p_ent:.2e}"
    )
    # Neon'un sustuğu şiirlerde Bilge'nin Hydrogen'e uyumu
    out_lines.append(
        f"  Bilge-Hydrogen uyumu: Neon eminken %{100*(neon_all.loc[neon_all.neon_emin, 'bilge-9b-iki_pred']==neon_all.loc[neon_all.neon_emin, 'yeni_etiket']).mean():.1f} | "
        f"Neon emin değilken %{100*(neon_all.loc[~neon_all.neon_emin, 'bilge-9b-iki_pred']==neon_all.loc[~neon_all.neon_emin, 'yeni_etiket']).mean():.1f}"
    )

    # (b) Ortak 100 gold içinde Neon kaydı olanlar
    d_O_n = d_O[d_O.neon != ""].copy()
    if len(d_O_n):
        d_O_n["neon_emin_bool"] = d_O_n["neon_emin"].astype(bool)
        out_lines.append(f"\nOrtak gold içinde Neon kaydı olan (n={len(d_O_n)}): Neon emin={int(d_O_n.neon_emin_bool.sum())}, değil={int((~d_O_n.neon_emin_bool).sum())}")
        for kv in [1, 2, 0]:
            s = d_O_n[d_O_n["bilge-9b-iki_karar"] == kv]
            if len(s):
                out_lines.append(
                    f"  Bilge {karar_isim[kv]:<12} (n={len(s):>3d}): Neon emin değil = %{100*(~s.neon_emin_bool).mean():.1f} ({int((~s.neon_emin_bool).sum())}/{len(s)})"
                )
        # Ek kontrol: Neon'un "emin değilim" dediği şiirlerde insanlar ne yapmış?
        ne_yes = d_O_n[d_O_n.neon_emin_bool]
        ne_no = d_O_n[~d_O_n.neon_emin_bool]
        if len(ne_no):
            out_lines.append(
                f"  İnsan anlaşmazlığı (A!=B): Neon eminken %{100*(~ne_yes.AB_ayni).mean():.1f} | Neon emin değilken %{100*(~ne_no.AB_ayni).mean():.1f}"
            )
            out_lines.append(
                f"  En az 1 insan kararsız/Hiçbiri: Neon eminken %{100*ne_yes.AB_kararsiz_veya_hicbiri.mean():.1f} | Neon emin değilken %{100*ne_no.AB_kararsiz_veya_hicbiri.mean():.1f}"
            )

    # 9. Gold içinde Bilge 9B'nin sustuğu ve en düşük güvenli 12 şiir (METİN YOK)
    g_lab = g[g.has_A | g.has_B].copy()
    out_lines.append("\n--- 8. Bilge 9B'nin Sustuğu (karar=0) ve En Düşük Güvenli 12 Etiketli Gold Şiiri (metin yok) ---")
    sus_gold = g_lab[g_lab["bilge-9b-iki_karar"] == 0].sort_values("bilge-9b-iki_p1")
    low_gold = g_lab.sort_values("bilge-9b-iki_p1").head(12)
    out_lines.append(f"Etiketli gold şiir (A∪B={len(g_lab)}) içinde Bilge 9B sustuğu şiir sayısı: {len(sus_gold)}")
    fmt_row = lambda r: (
        f"  {r.siir_id} | {str(r.siir_baslik)[:24]:<24} | A={r.A_ana or '-':<17}{'*' if r.A_kararsiz else ' '} | "
        f"B={r.B_ana or '-':<17}{'*' if r.B_kararsiz else ' '} | Hyd={r.yeni_etiket:<17} | "
        f"Bilge={r['bilge-9b-iki_pred']}({r['bilge-9b-iki_p1']:.2f}) / {r['bilge-9b-iki_pred2']}({r['bilge-9b-iki_p2']:.2f}) | "
        f"karar={karar_isim[int(r['bilge-9b-iki_karar'])]}"
    )
    if len(sus_gold):
        out_lines.append("  [Sustuğu tüm gold şiirler] (* = insan kararsız işaretledi)")
        for _, r in sus_gold.iterrows():
            out_lines.append(fmt_row(r))
    out_lines.append("  [En düşük p1 değerine sahip 12 gold şiir]")
    for _, r in low_gold.iterrows():
        out_lines.append(fmt_row(r))

    # 10. Gold içinde A veya B'nin 'Hiçbiri' veya kararsız dediği şiirlerde Bilge'nin karar dağılımı
    out_lines.append("\n--- 9. Bilge 9B Kararlarının Ters Çaprazı: İnsan Durumuna Göre ---")
    for grup_ad, mask in [
        ("Ortak: A==B (9 tema)", d_O.AB_ayni & d_O.A_ana.isin(siniflar)),
        ("Ortak: A!=B (tümü)", ~d_O.AB_ayni),
        ("Ortak: İkisi de emin & 9 tema", ~d_O.AB_kararsiz_veya_hicbiri),
        ("Ortak: En az 1 kararsız/Hiçbiri", d_O.AB_kararsiz_veya_hicbiri),
    ]:
        s = d_O[mask]
        vc = s["bilge-9b-iki_karar"].value_counts().to_dict()
        out_lines.append(
            f"  {grup_ad:<34} (n={len(s):>2d}): "
            f"tek={vc.get(1,0):>2d} (%{100*vc.get(1,0)/len(s):>4.1f}) | "
            f"iki={vc.get(2,0):>2d} (%{100*vc.get(2,0)/len(s):>4.1f}) | "
            f"sus={vc.get(0,0):>2d} (%{100*vc.get(0,0)/len(s):>4.1f}) | "
            f"ort p1={s['bilge-9b-iki_p1'].mean():.3f}"
        )

    # Hepsini birleştir, yazdır ve kaydet
    full_text = buf.getvalue() + "\n".join(out_lines) + "\n"
    ozet_path = KOK / "ek_analizler" / "insan_kiyas_ozet.txt"
    ozet_path.write_text(full_text, encoding="utf-8")

    # Metinsiz CSV kaydet
    csv_cols = [
        "siir_id", "sair", "siir_baslik", "kat", "split", "ceviri", "kirpik", "kolay",
        "has_A", "has_B", "ortak", "AB_ayni", "AB_kararsiz_veya_hicbiri",
        "A_ana", "A_iki", "A_kararsiz", "A_belirsiz_veya_hicbiri",
        "B_ana", "B_iki", "B_kararsiz", "B_belirsiz_veya_hicbiri",
        "yeni_etiket", "ikinci_etiket", "etiket_v1",
        "neon", "neon_iki", "neon_emin", "claude", "claude_iki", "claude_kor",
        "tfidf_pred", "tfidf_pred2", "tfidf_p1", "tfidf_p2", "tfidf_p12", "tfidf_entropi", "tfidf_karar",
        "berturk-iki_pred", "berturk-iki_pred2", "berturk-iki_p1", "berturk-iki_p2", "berturk-iki_p12", "berturk-iki_entropi", "berturk-iki_karar",
        "bilge-9b-iki_pred", "bilge-9b-iki_pred2", "bilge-9b-iki_p1", "bilge-9b-iki_p2", "bilge-9b-iki_p12", "bilge-9b-iki_entropi", "bilge-9b-iki_karar",
    ]
    csv_path = KOK / "ek_analizler" / "gold_model_kiyas.csv"
    g[csv_cols].to_csv(csv_path, index=False, encoding="utf-8-sig")

    print(full_text)
    print(f"\nKaydedildi:\n- {ozet_path}\n- {csv_path}")


if __name__ == "__main__":
    main()
