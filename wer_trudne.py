"""WER na 20 trudnych zdaniach: synteza Kokoro PL z podanych wag + voicepacka, odczyt Whisperem large-v3-turbo.
Uzycie: python wer_trudne.py NAZWA WAGI.pth VOICEPACK.pt [NAZWA WAGI VP ...]
Wynik: WER na zdanie i razem, wav-y w dane/wer/<NAZWA>/."""
import re, sys, json
from pathlib import Path
import numpy as np, soundfile as sf, torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "app"))
ZDANIA = [
    "Chrząszcz brzmi w trzcinie w Szczebrzeszynie.",
    "W trzcinie wietrze szumiał cicho przez całą noc.",
    "Źdźbło trawy drżało na wietrze przy drodze.",
    "Trzydzieści trzy krzesła stały w trzech rzędach.",
    "Wszystko, co dobre, szybko się kończy.",
    "Pszczoła usiadła na źdźble i zaczęła brzęczeć.",
    "Zażółć gęślą jaźń, powiedział nauczyciel.",
    "Grzegorz Brzęczyszczykiewicz mieszka w Chrząszczyżewoszycach.",
    "Strzelec wystrzelił trzy strzały w stronę tarczy.",
    "Dżdżownice wyszły na mokry chodnik po deszczu.",
    "Książę zjechał do zamku późnym wieczorem.",
    "Przyszedł z wiadomością, że pociąg się spóźni.",
    "Szczęście sprzyja odważnym, mawiał dziadek.",
    "Wieczorem przeczytała dziecku bajkę o smoku.",
    "Zjadł śniadanie, wypił herbatę i wyszedł z domu.",
    "Na Mazurach jeziora skrzą się w słońcu.",
    "Trzeba przyznać, że wytrzymał wszystkie trudności.",
    "Jeżeli zechcesz, przyjdę jutro po południu.",
    "Ćma krążyła wokół lampy przez całą noc.",
    "Wrzesień przyniósł chłodne poranki i mgły nad łąkami.",
    "Czterech chłopców czytało czasopisma przy oknie.",
    "Patrzył przez okno na drzewa w ogrodzie.",
    "Jedli dżem z drożdżówką i pili mleko.",
    "Drzwi otworzyły się z trzaskiem.",
    "Mistrz wytrzymał trzy rundy bez przerwy.",
]


def norm(t):
    return re.sub(r"[^\w\s]", " ", t.lower()).split()


def wer(ref, hyp):
    r, h = norm(ref), norm(hyp)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
    return d[len(h)], len(r)


def syntezuj(nazwa, wagi, vp):
    from kokoro import KModel
    from pl_kokoro import pipeline_pl
    model = KModel(repo_id="hexgrad/Kokoro-82M", model=str(wagi)).eval()
    pipe = pipeline_pl(model=model)
    glos = torch.load(vp, map_location="cpu", weights_only=True)
    kat = Path("dane/wer") / nazwa; kat.mkdir(parents=True, exist_ok=True)
    for i, z in enumerate(ZDANIA):
        aud = np.concatenate([np.asarray(a) for _, _, a in pipe(z, voice=glos)])
        sf.write(kat / f"{i:02d}.wav", aud, 24000)
    return kat


def main():
    a = sys.argv[1:]
    przebiegi = [(a[i], a[i + 1], a[i + 2]) for i in range(0, len(a), 3)]
    katalogi = [(n, syntezuj(n, w, v)) for n, w, v in przebiegi]
    from faster_whisper import WhisperModel
    # CPU: GPU 6 GB zwykle zajete przez czytaj i rozmowe (OOM w encode, nie przy ladowaniu)
    m = WhisperModel("large-v3-turbo", device="cpu", compute_type="int8")
    wyniki = {}
    for n, kat in katalogi:
        bl = sl = 0; wiersze = []
        for i, z in enumerate(ZDANIA):
            seg, _ = m.transcribe(str(kat / f"{i:02d}.wav"), language="pl", beam_size=5, condition_on_previous_text=False)
            hyp = " ".join(s.text.strip() for s in seg)
            b, s = wer(z, hyp); bl += b; sl += s
            wiersze.append({"zdanie": z, "whisper": hyp, "bledy": b})
        wyniki[n] = {"wer": round(100 * bl / sl, 1), "zdania": wiersze}
        (kat / "wynik.json").write_text(json.dumps(wyniki[n], ensure_ascii=False, indent=1))
    for i, z in enumerate(ZDANIA):
        if len({wyniki[n]["zdania"][i]["whisper"] for n in wyniki}) > 1 or any(wyniki[n]["zdania"][i]["bledy"] for n in wyniki):
            print(f"\n{z}")
            for n in wyniki:
                w = wyniki[n]["zdania"][i]; print(f"  {n:6s} [{w['bledy']}] {w['whisper']}")
    print("\nWER: " + "  ".join(f"{n} {wyniki[n]['wer']}%" for n in wyniki))


main()
