#!/usr/bin/env python3
"""Godzinna proba przepisu kikiri/StyleTTS2 na karcie NVIDIA (cel: RTX 5090 32 GB). Uruchamia ja test_gpu.sh.

Instalacja zaleznosci i patche kikiri pochodza WPROST z trening.py (wyciagniete przez ast), wiec test sprawdza
ten sam kod, ktory pojdzie w prawdziwym treningu. Biegi na 120 nagraniach:
  S1a/S1b/S1c  Stage 1 (baza wielolektorowa): batch 3, 8, 16
  S2a/S2b      Stage 2 (jeden lektor, WavLM + dyskryminatory od razu): batch 3, 8
Mierzy s/krok, szczyt VRAM i RAM procesu. Wynik: raport.txt z prognoza godzin.
Pomiar konczy sie sam po LIMIT_CALOSC_MIN (60). Wszystko lezy w tym katalogu, nic nie idzie do systemu.
"""
import ast, glob, json, os, re, shutil, statistics, subprocess, sys, time
from pathlib import Path

BAZA = Path(__file__).resolve().parent
DANE = BAZA / "dane"; KONF = BAZA / "konfig"; PRACA = BAZA / "praca"
REPO = PRACA / "kikiri-tts"; ST2 = REPO / "StyleTTS2"
LIMIT_BIEGU_S = int(os.environ.get("LIMIT_BIEGU_S", "720"))
LIMIT_CALOSC_S = 60 * float(os.environ.get("LIMIT_CALOSC_MIN", "60"))
T0 = float(os.environ.get("T0", time.time()))      # start test_gpu.sh, zeby instalacja tez liczyla sie do limitu
CO_ILE = 2   # log_interval

MALY = os.environ.get("MALY") == "1"   # tylko sprawdzenie mechaniki testu na malej karcie (6 GB), nie pomiar
PRACA.mkdir(exist_ok=True)

# kroki na epoke przy batch 3 (zmierzone): Stage 1 na 20 h audio = 3268, Stage 2 Korzeniewski (4 h) = 487
KROKI_S1_20H_B3, KROKI_S2_B3 = 3268, 487


def funkcje_z_kaggle():
    """sh, przygotuj_srodowisko, dopisz_zapis_krokowy, poprawki_kikiri z trening.py - bez wykonywania reszty
    pliku (ta szuka /kaggle/input i od razu trenuje)."""
    zrodlo = (BAZA / "trening.py").read_text()
    potrzebne = {"sh", "przygotuj_srodowisko", "dopisz_zapis_krokowy", "poprawki_kikiri"}
    drzewo = ast.parse(zrodlo)
    drzewo.body = [n for n in drzewo.body if isinstance(n, ast.FunctionDef) and n.name in potrzebne]
    ns = {"Path": Path, "sys": sys, "shutil": shutil, "subprocess": subprocess, "glob": glob, "os": os,
          "json": json, "time": time, "REPO": REPO, "ST2": ST2, "KONF": KONF}
    exec(compile(drzewo, "trening.py", "exec"), ns)
    brak = potrzebne - ns.keys()
    assert not brak, f"w trening.py brak funkcji: {brak}"
    return ns


def konfig(nazwa, etap, batch, max_len, epoki, first_stage=None):
    """Jak konfig() w trening.py (Kaggle), ale na lokalne sciezki i malutkie listy."""
    import yaml
    log_dir = PRACA / "logs" / nazwa; log_dir.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((REPO / "configs" / "config_german_ft.yml").read_text())
    cfg.update({"batch_size": batch, "epochs_1st": epoki, "epochs_2nd": epoki, "save_freq": 1, "max_len": max_len,
                "log_dir": str(log_dir), "device": "cuda", "log_interval": CO_ILE,
                "pretrained_model": str(KONF / "kokoro_base.pth"), "load_only_params": True,
                "first_stage_path": "first_stage.pth", "second_stage_load_pretrained": False})
    cfg["data_params"].update({"train_data": str(DANE / "lista" / "train_list.txt"),
                               "val_data": str(DANE / "lista" / "val_list.txt"), "root_path": str(DANE),
                               "OOD_data": str(DANE / "OOD_texts.txt"), "min_length": 50, "num_workers": 4})
    cfg["model_params"]["multispeaker"] = etap == 1
    if etap == 2:
        shutil.copy(first_stage, log_dir / "first_stage.pth")
        cfg["loss_params"]["joint_epoch"] = 0      # SLM adv + dyskryminatory od pierwszego kroku (produkcja: 3)
        cfg["loss_params"]["lambda_slm"] = 1.0
    p = PRACA / f"config_{nazwa}.yml"   # NIE w log_dir (SameFileError w train_first)
    p.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
    return p, log_dir


def vram_uzyte_gb():
    try:
        t = subprocess.run(["nvidia-smi", "-i", os.environ.get("CUDA_VISIBLE_DEVICES", "0"), "--query-gpu=memory.used",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20).stdout
        return int(t.split()[0]) / 1024
    except Exception:
        return None


def rss_treningu_mb(skrypt):
    """RSS najwiekszego procesu treningu (glowny; workery dataloadera sa mniejsze)."""
    t = subprocess.run(["ps", "-eo", "rss,args"], capture_output=True, text=True).stdout
    rss = [int(l.split(None, 1)[0]) for l in t.splitlines()[1:] if skrypt in l]
    return max(rss) / 1024 if rss else None


def bieg(nazwa, etap, batch, max_len, epoki, first_stage=None):
    zostalo = LIMIT_CALOSC_S - (time.time() - T0)
    if zostalo < 180:
        print(f"\n=== {nazwa}: pominiety, koniec budzetu czasu", flush=True); return None
    limit = int(min(LIMIT_BIEGU_S, zostalo - 30)); vram0 = vram_uzyte_gb() or 0
    cfg, log_dir = konfig(nazwa, etap, batch, max_len, epoki, first_stage)
    skrypt = "train_first.py" if etap == 1 else "train_second.py"
    wyj = PRACA / f"{nazwa}.out"
    cmd = (f"cd {ST2} && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True timeout -k 20 {limit} "
           f"{sys.executable} -m accelerate.commands.launch --num_processes 1 --mixed_precision no {skrypt} --config_path {cfg}")
    print(f"\n=== {nazwa}: etap {etap}, batch {batch}, max_len {max_len}, epoki {epoki}", flush=True)
    t0 = time.time(); proc = subprocess.Popen(cmd, shell=True, stdout=open(wyj, "w"), stderr=subprocess.STDOUT)
    vram, rss = [], []          # rss: (krok, MB)
    log = log_dir / "train.log"
    while proc.poll() is None:
        time.sleep(10)
        v = vram_uzyte_gb(); r = rss_treningu_mb(skrypt)
        if v is not None: vram.append(v)
        if r is not None: rss.append((len(kroki_z_logu(log)), r))
    kod = proc.returncode; czas = time.time() - t0
    kroki = kroki_z_logu(log)
    # s/krok: czas miedzy liniami "Step" tej samej epoki, bez pierwszego odstepu (rozgrzewka)
    dt = [(b[0] - a[0]) / (b[2] - a[2]) for a, b in zip(kroki, kroki[1:]) if b[1] == a[1] and b[2] > a[2]][1:]
    wynik = {"bieg": nazwa, "kod": kod, "czas_min": round(czas / 60, 1), "linii_krokow": len(kroki),
             "s_na_krok": round(statistics.median(dt), 2) if dt else None,
             "batch": batch, "vram_max_gb": round(max(vram) - vram0, 1) if vram else None,
             "checkpointy": sorted(p.name for p in log_dir.glob("epoch_*.pth"))}
    if len(rss) >= 2 and rss[-1][0] > rss[0][0]:
        wynik["rss_mb"] = [round(rss[0][1]), round(rss[-1][1])]
        wynik["wyciek_mb_na_krok"] = round((rss[-1][1] - rss[0][1]) / ((rss[-1][0] - rss[0][0]) * CO_ILE), 1)
    if kod != 0:
        wynik["ogon_bledu"] = wyj.read_text(errors="replace")[-2500:]
    print(json.dumps({k: v for k, v in wynik.items() if k != "ogon_bledu"}, ensure_ascii=False), flush=True)
    if kod != 0:
        print(wynik["ogon_bledu"], flush=True)
    return wynik


def kroki_z_logu(log):
    """[(czas_unix, epoka, krok)] dla linii 'Epoch [e/E], Step [i/n]' z train.log (format logging: asctime)."""
    if not log.exists():
        return []
    out = []
    for m in re.finditer(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d),(\d{3}): Epoch \[(\d+)/\d+\], Step \[(\d+)/\d+\]", log.read_text(errors="replace")):
        out.append((time.mktime(time.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")) + int(m.group(2)) / 1000, int(m.group(3)), int(m.group(4))))
    return out


def prognoza(w):
    linie = []
    for n in ("S1a", "S1b", "S1c"):
        x = w.get(n)
        if x and x.get("s_na_krok") and x["kod"] == 0:
            h = KROKI_S1_20H_B3 * 3 / x["batch"] * x["s_na_krok"] / 3600
            linie.append(f"Stage 1 batch {x['batch']}: {x['s_na_krok']} s/krok, epoka 20 h audio {h:.2f} h, "
                         f"pelny plan (150 h audio, 15 epok) {h * 7.5 * 15:.0f} h")
    for n in ("S2a", "S2b"):
        x = w.get(n)
        if x and x.get("s_na_krok") and x["kod"] == 0:
            h = KROKI_S2_B3 * 3 / x["batch"] * x["s_na_krok"] / 3600
            linie.append(f"Stage 2 batch {x['batch']}: {x['s_na_krok']} s/krok, epoka (4 h lektora) {h * 60:.0f} min, 10 epok {h * 10:.1f} h")
    linie.append("Dla porownania: T4 Stage 2 3,7 s/krok, A10 okolo 1 s/krok, L4 Stage 1 2,1 s/krok (batch 3).")
    return linie


if __name__ == "__main__":
    if sys.argv[1:] == ["przygotuj"]:         # instalacja i pobranie WavLM, bez karty
        shutil.rmtree(REPO, ignore_errors=True)        # niepelny klon po przerwanym pobieraniu
        funkcje_z_kaggle()["przygotuj_srodowisko"]()   # clone kikiri, pip, monotonic_align, symbole, patche
        from transformers import AutoModel
        AutoModel.from_pretrained("microsoft/wavlm-base-plus"); print("WavLM pobrany", flush=True)
        sys.exit(0)
    import importlib.metadata as md
    wersje = {n: md.version(n) for n in ("torch", "torchaudio", "accelerate", "transformers", "librosa")}
    print("wersje:", wersje, flush=True)
    assert int(wersje["accelerate"].split(".")[0]) >= 1, f"accelerate {wersje['accelerate']}: pip cofnal sie do smiecia"
    w = {}
    w["S1a"] = bieg("S1a", 1, 2 if MALY else 3, 100 if MALY else 200, 1)
    ok1 = bool(w["S1a"] and w["S1a"]["kod"] == 0 and w["S1a"]["checkpointy"])
    if ok1:   # najpierw to, od czego zalezy werdykt (S2a), potem coraz wieksze batche
        ck = sorted((PRACA / "logs" / "S1a").glob("epoch_1st_*.pth"))[-1]
        w["S2a"] = bieg("S2a", 2, 3, 100 if MALY else 160, 1 if MALY else 2, first_stage=ck)
        if not MALY:
            w["S1b"] = bieg("S1b", 1, 8, 200, 2)
            w["S2b"] = bieg("S2b", 2, 8, 160, 3, first_stage=ck)
            w["S1c"] = bieg("S1c", 1, 16, 200, 4)
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    raport = [f"=== RAPORT proby {time.strftime('%F %T')}" + (" (MALY=1: tylko mechanika, liczby bez znaczenia)" if MALY else ""),
              f"karta: {gpu}", f"wersje: {wersje}", f"calosc: {(time.time() - T0) / 60:.0f} min"]
    for n, x in w.items():
        raport.append(f"{n}: " + ("pominiety" if x is None else json.dumps({a: b for a, b in x.items() if a != "ogon_bledu"}, ensure_ascii=False)))
    raport += prognoza(w)
    ok2 = bool(w.get("S2a") and w["S2a"]["kod"] == 0)
    raport.append("WERDYKT: " + ("DZIALA" if ok1 and ok2 else "NIE DZIALA, przyczyna w praca/*.out"))
    (BAZA / "raport.txt").write_text("\n".join(raport) + "\n")
    print("\n" + "\n".join(raport), flush=True)
    sys.exit(0 if ok1 and ok2 else 1)
