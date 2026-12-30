"""hakem_paketleri.html'deki her paketi ayrı, araçsız bir Claude Opus 5.5 sohbetine okutur.

python 10_hakem_calistir.py [1-66] [--tekrar]     kaldığı yerden devam eder; kullanım sınırı dolunca durur.
Sohbetler boş klasörde, araçsız ve hafızasız açılır: proje dosyalarını, eski etiketleri, öbür paketleri göremez; kod çalıştıramaz.
--tekrar: aynı paketleri ikinci kez etiketletir (tutarlılık ölçümü), ayrı klasöre yazar.
"""
import json
import re
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

KOK = Path(__file__).resolve().parent.parent
MODEL, CABA, AYNI_ANDA = "claude-opus-5-5", "medium", 3
EN_AZ_DUSUNME = 40      # şiir başına token; model bazen hiç düşünmeden yazıyor, o cevap sayılmaz
sys.stdout.reconfigure(encoding="utf-8")
sec = next((a for a in sys.argv[1:] if a[0].isdigit()), "1-999")
a, b = (int(x) for x in (sec.split("-") + [sec])[:2])
KLASOR = KOK / "veri" / ("hakem_claude_tekrar" if "--tekrar" in sys.argv else "hakem_claude")
KLASOR.mkdir(exist_ok=True)
html = (KOK / "hakem_paketleri.html").read_text(encoding="utf-8")
V, _ = json.JSONDecoder().raw_decode(html, html.index("const V=") + len("const V="))
sade = lambda t: re.sub(r"\W+", "", t.replace("İ", "i").replace("I", "ı").lower())
TEMA = {sade(t): t for t in V["temalar"]}
dur, kilit = threading.Event(), threading.Lock()


def metin(p):
    n = len(p["siir"])
    return (V["prompt"].replace("{adet}", str(n)) + "\n" + "\n\n".join(f"=== {k} ===\n{s}" for k, s in p["siir"].items())
            + f"\n\n=== BİTTİ ===\nŞimdi yukarıdaki {n} şiirin hepsi için NO | ANA TEMA | İKİNCİ TEMA | DAYANAK satırlarını yaz. Kod kullanma.\n")


def denetle(p, cevap):
    gecerli, alinti, iki = set(), 0, 0
    for satir in cevap.splitlines():
        s = [x.strip() for x in re.sub(r"^[\s|`*]+", "", satir).split("|")]
        if len(s) < 4 or s[0] not in p["siir"] or s[0] in gecerli or sade(s[1]) not in TEMA or (sade(s[2]) not in TEMA and sade(s[2]) not in ("", "yok")):
            continue
        gecerli.add(s[0])
        d = sade("|".join(s[3:]))
        alinti += len(d) >= 6 and d in sade(p["siir"][s[0]])
        iki += sade(s[2]) in TEMA
    n = len(p["siir"])
    return len(gecerli) == n and alinti >= .9 * n, f"{len(gecerli)}/{n} şiir, dayanak {alinti}, ikinci tema {iki}"


def calistir(p):
    yol = KLASOR / f"{p['no']}.txt"
    for deneme in range(1, 7):
        if yol.exists() or dur.is_set():
            return
        t0 = time.time()
        with tempfile.TemporaryDirectory() as bos:
            r = subprocess.run(["claude", "-p", "--model", MODEL, "--effort", CABA, "--tools", "", "--strict-mcp-config", "--safe-mode",
                                "--no-session-persistence", "--system-prompt", "Dikkatli bir Türk şiiri okurusun.", "--output-format", "json"],
                               input=metin(p), capture_output=True, text=True, encoding="utf-8", cwd=bos)
        try:
            j = json.loads(r.stdout)
        except ValueError:
            j = dict(is_error=True, result=(r.stdout + r.stderr)[-400:])
        if j.get("is_error"):
            with kilit:
                print(f"paket {p['no']} hata: {str(j.get('result'))[:300]}", flush=True)
            if re.search(r"limit|credit|auth|login|40[13]", str(j.get("result")), re.I):
                dur.set()
                return
            time.sleep(20 * deneme)
            continue
        tam, ozet = denetle(p, j["result"])
        u = j["usage"]
        dusunme = u.get("output_tokens_details", {}).get("thinking_tokens", 0)
        if dusunme < EN_AZ_DUSUNME * len(p["siir"]):
            tam, ozet = False, ozet + ", DÜŞÜNMEDEN"
        with kilit:
            with open(KLASOR / "kayit.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(dict(paket=p["no"], deneme=deneme, tam=tam, ozet=ozet, model=list(j["modelUsage"]), caba=CABA, sure=round(time.time() - t0),
                                        cikti=u["output_tokens"], dusunme=dusunme), ensure_ascii=False) + "\n")
            print(f"paket {p['no']} {'tamam' if tam else 'EKSİK'}: {ozet}, {time.time() - t0:.0f} sn, düşünme {dusunme}", flush=True)
        (yol if tam else KLASOR / f"{p['no']}_gecersiz_{int(time.time())}.log").write_text(j["result"], encoding="utf-8")


with ThreadPoolExecutor(AYNI_ANDA) as h:
    list(h.map(calistir, [p for p in V["paketler"] if a <= int(p["no"]) <= b]))
bitti = {p["no"]: (KLASOR / f"{p['no']}.txt").read_text(encoding="utf-8") for p in V["paketler"] if (KLASOR / f"{p['no']}.txt").exists()}
(KLASOR / "hakem_cevaplari.json").write_text(json.dumps(bitti, ensure_ascii=False), encoding="utf-8")
print(f"{'SINIR/HATA nedeniyle durdu. ' if dur.is_set() else ''}Tamam: {len(bitti)}/{len(V['paketler'])}")
