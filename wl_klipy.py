#!/usr/bin/env python3
"""Klipy treningowe prosto z Wolnych Lektur (DAISY), bez zbioru z Hugging Face.

Dlaczego: 11.11.2026 zbior datadriven-company/WolneLektury-TTS-Polish zniknal z HF (401 takze bez logowania).
WL publikuje kazda ksiazke audio jako pakiet DAISY: mp3 + HTML + SMIL z czasem kazdego akapitu (8 do 50 s).
Akapity dluzsze niz MAKS_S tniemy na granicach zdan wg znacznikow slow z Whispera; kazdy klip sprawdzamy:
WER Whispera vs tekst <= MAKS_WER i tempo 9 do 19 zn/s (zbior HF mial ~8% ucietych klipow, patrz README "Filtr danych").

Wejscie:  dane/wl_daisy/<slug>/ (content*.smil, book*.html, book*.mp3; pobierane z wolnelektury.pl/media/book/daisy.zip/<slug>.daisy.zip)
Wyjscie:  <OUT>/audio/<lektor>/wl_<slug>_<nr>.wav (24 kHz mono 16 bit) + <OUT>/wl_meta.jsonl (plik, tekst, sek, wer, slug)
Cache Whispera: dane/wl_whisper/<slug>__<mp3>.json (wznawialne).

Uzycie: python wl_klipy.py --lektor jan_staszczyk --out dane/A_jan_staszczyk_24h --godzin 13 \
            --pomin dane/A_jan_staszczyk_12h/metadata.csv  slug1 slug2 ...
"""
import argparse, html, json, re, subprocess, unicodedata
from difflib import SequenceMatcher
from pathlib import Path

BAZA = Path(__file__).resolve().parent
DAISY = BAZA / "dane" / "wl_daisy"
CACHE = BAZA / "dane" / "wl_whisper"
MIN_S, CEL_S, MAKS_S = 2.0, 11.0, 18.0
MAKS_WER = 0.15
ZN_S = (9.0, 19.0)


def slowa(t):
    t = unicodedata.normalize("NFKC", t.lower())
    return re.findall(r"\w+", t)


def zdania(t):
    """Zdania z zachowaniem interpunkcji; ciecie po . ! ? … (takze z cudzyslowem/nawiasem)."""
    return [z.strip() for z in re.findall(r".+?(?:[.!?…]+[»”\")]?(?=\s|$)|$)", t, re.S) if z.strip()]


def akapity(kat):
    """[(mp3, start, koniec, tekst)] w kolejnosci SMIL."""
    teksty = {}
    for h in kat.glob("book*.html"):
        s = h.read_text(encoding="utf-8", errors="replace")
        for m in re.finditer(r'<(\w+)[^>]*\bid="(sec\d+)"[^>]*>(.*?)</\1>', s, re.S):
            teksty[(h.name, m.group(2))] = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", m.group(3)))).strip()
    wynik = []
    for sm in sorted(kat.glob("content*.smil"), key=lambda p: int(re.sub(r"\D", "", p.stem) or 0)):
        s = sm.read_text(encoding="utf-8", errors="replace")
        for par in re.findall(r"<par\b.*?</par>", s, re.S):          # kolejnosc atrybutow <audio> rozni sie miedzy ksiazkami
            tx = re.search(r'<text src="([^"#]+)#([^"]+)"', par)
            au = re.search(r"<audio\b([^>]*)/?>", par)
            if not tx or not au:
                continue
            at = dict(re.findall(r'([\w-]+)="([^"]*)"', au.group(1)))
            t = teksty.get((tx.group(1), tx.group(2)))
            if t and "src" in at:
                wynik.append((kat / at["src"], float(at["clip-begin"][4:-1]), float(at["clip-end"][4:-1]), t))
    return wynik


def whisper_slowa(model, mp3, slug, od=0.0, do=None):
    """Znaczniki slow tylko w oknie [od, do] s (DAISY bywa jednym mp3 na cala ksiazke, a bierzemy z niej 1,5 h)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    c = CACHE / f"{slug}__{mp3.stem}__{int(od)}.json"
    if c.exists():
        return json.loads(c.read_text())
    seg, _ = model.transcribe(str(mp3), language="pl", word_timestamps=True, beam_size=1,
                              condition_on_previous_text=False, vad_filter=False,
                              clip_timestamps=[od] if do is None else [od, do])
    w = [[x.word.strip(), round(x.start, 3), round(x.end, 3)] for s in seg for x in (s.words or [])]
    c.write_text(json.dumps(w, ensure_ascii=False))
    return w


def klipy_akapitu(start, koniec, tekst, w):
    """Tnie akapit na kawalki zdan ~CEL_S; granica = srodek przerwy po ostatnim dopasowanym slowie zdania."""
    ww = [x for x in w if x[1] >= start - 0.3 and x[2] <= koniec + 0.3]
    if not ww:
        return []
    zd = zdania(tekst)
    tok, koniec_zd = [], []
    for z in zd:
        tok += slowa(z); koniec_zd.append(len(tok) - 1)
    wn = [(slowa(x[0]) or [""])[0] for x in ww]
    mapa = {}
    for b in SequenceMatcher(None, tok, wn, autojunk=False).get_matching_blocks():
        for k in range(b.size):
            mapa[b.a + k] = b.b + k
    kawalki, od_t, od_zd = [], start, 0
    for i, kz in enumerate(koniec_zd):
        ostatni = i == len(zd) - 1
        if ostatni:
            ciecie = koniec
        else:
            if kz not in mapa:
                continue                       # granica bez dopasowanego slowa: zdanie idzie razem z nastepnym
            j = mapa[kz]
            ciecie = (ww[j][2] + ww[j + 1][1]) / 2 if j + 1 < len(ww) else ww[j][2] + 0.15
        dl = ciecie - od_t
        if dl >= CEL_S or ostatni:
            kawalki.append((od_t, ciecie, " ".join(zd[od_zd:i + 1])))
            od_t, od_zd = ciecie, i + 1
    return [k for k in kawalki if MIN_S <= k[1] - k[0] <= MAKS_S]


def wer(tekst, slowa_w):
    r, h = slowa(tekst), slowa(" ".join(slowa_w))
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        p, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (r[i - 1] != h[j - 1]))
    return d[len(h)] / max(1, len(r))


def gonty(t, n=6):
    s = slowa(t)
    return {" ".join(s[i:i + n]) for i in range(max(1, len(s) - n + 1))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ksiazki", nargs="+")
    ap.add_argument("--lektor", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--godzin", type=float, default=12)
    ap.add_argument("--maks_na_ksiazke", type=float, default=1.5, help="godzin z jednej ksiazki (roznorodnosc)")
    ap.add_argument("--pomin", help="metadata.csv istniejacego zbioru: klipy z tym samym tekstem odpadaja (czysta walidacja)")
    ap.add_argument("--urzadzenie", default="cuda")
    ap.add_argument("--od", type=float, default=0.4, help="zacznij od tej czesci ksiazki (poczatki czesciej byly juz w zbiorze HF)")
    a = ap.parse_args()
    out = Path(a.out); kat_audio = out / "audio" / a.lektor; kat_audio.mkdir(parents=True, exist_ok=True)
    znane = set()
    if a.pomin:
        for l in Path(a.pomin).read_text(encoding="utf-8").splitlines():
            if "|" in l:
                znane |= gonty(l.split("|")[1])
    from faster_whisper import WhisperModel
    model = WhisperModel("medium", device=a.urzadzenie, compute_type="int8_float16" if a.urzadzenie == "cuda" else "int8")
    meta = out / "wl_meta.jsonl"
    gotowe = [json.loads(l) for l in meta.open()] if meta.exists() else []
    razem = sum(g["sek"] for g in gotowe); na_ks = {}
    for g in gotowe:
        na_ks[g["slug"]] = na_ks.get(g["slug"], 0) + g["sek"]
    odrz = {"wer": 0, "tempo": 0, "znane": 0}
    with meta.open("a", encoding="utf-8") as f:
        for slug in a.ksiazki:
            if razem >= a.godzin * 3600:
                break
            kat = DAISY / slug
            ak = akapity(kat)[2:-2]            # bez tytulu/autora na poczatku i stopki licencji na koncu
            ak = ak[int(len(ak) * a.od):]
            if not ak:
                print("brak akapitow:", slug, flush=True); continue
            nr = sum(1 for g in gotowe if g["slug"] == slug)
            if na_ks.get(slug, 0) >= a.maks_na_ksiazke * 3600:
                continue
            cache_w = {}
            for mp3, st, ko, tekst in ak:
                if na_ks.get(slug, 0) >= a.maks_na_ksiazke * 3600 or razem >= a.godzin * 3600:
                    break
                if mp3 not in cache_w:
                    cache_w[mp3] = whisper_slowa(model, mp3, slug, max(0.0, st - 1), st + 1.6 * a.maks_na_ksiazke * 3600)
                w = cache_w[mp3]
                for k0, k1, t in klipy_akapitu(st, ko, tekst, w):
                    plik = f"audio/{a.lektor}/wl_{slug[:40]}_{nr:05d}.wav"
                    if (out / plik).exists() or any(g["plik"] == plik for g in gotowe[-50:]):
                        nr += 1; continue
                    sek = k1 - k0; zns = len(t) / sek
                    e = wer(t, [x[0] for x in w if x[1] >= k0 - 0.1 and x[2] <= k1 + 0.1])
                    if e > MAKS_WER: odrz["wer"] += 1; continue
                    if not ZN_S[0] <= zns <= ZN_S[1]: odrz["tempo"] += 1; continue
                    g = gonty(t)
                    if znane and len(g & znane) >= 0.5 * len(g): odrz["znane"] += 1; continue
                    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", f"{k0:.3f}", "-to", f"{k1:.3f}", "-i", str(mp3),
                                    "-ar", "24000", "-ac", "1", "-sample_fmt", "s16", str(out / plik)], check=True)
                    r = {"plik": plik, "tekst": t, "sek": round(sek, 2), "wer": round(e, 3), "slug": slug}
                    f.write(json.dumps(r, ensure_ascii=False) + "\n"); f.flush()
                    gotowe.append(r); nr += 1; razem += sek; na_ks[slug] = na_ks.get(slug, 0) + sek
            print(f"{slug}: {na_ks.get(slug, 0)/3600:.2f} h | razem {razem/3600:.2f} h | odrzucone {odrz}", flush=True)
    print("KONIEC", f"{razem/3600:.2f} h", odrz, flush=True)


if __name__ == "__main__":
    main()
