#!/usr/bin/env python3
"""Sklada zbior Stage 2 Staszczyka 24 h: stare 12 h (po filtrze 12.10) + nowe klipy z DAISY WL (wl_klipy.py).

Fonemy wszystkich klipow liczone od nowa obecnym konfig/pl_g2p.py (z poprawka trz z 26.10).
Walidacja = dokladnie walidacja z 12 h (po filtrze), wiec val loss porownywalny 1:1 z v19 (e12: 0,397).
Wznowienie: e12 z v19 do wznowienie/jan_staszczyk/ (na wyjsciu v19 leza tez gorsze e13, e14).

Uzycie: python zloz_24h.py
"""
import json, os, shutil, sys
from pathlib import Path

T = Path(__file__).resolve().parent
STARE = T / "dane" / "A_jan_staszczyk_12h"
NOWE = T / "dane" / "A_jan_staszczyk_24h"
E12 = T / "dane" / "C_v19_staszczyk_12h" / "logs" / "stage2" / "jan_staszczyk" / "epoch_2nd_00012.pth"
L = "jan_staszczyk"
MIN_FONEMOW = 50

sys.path.insert(0, str(T / "konfig"))
from pl_g2p import PolishG2P
from kokoro_symbols import dicts as VOCAB
g2p = PolishG2P()


def fonemy(tekst):
    ps = g2p(tekst)[0].strip()
    if len(ps) < MIN_FONEMOW or any(c not in VOCAB for c in ps if not c.isspace()):
        return None
    return ps


odrz = json.load(open(STARE / "filtr_odrzucone.json"))
val_stare = {l.split("|")[0] for l in (STARE / f"stage2_{L}" / "val_list.txt").read_text().splitlines() if l}
(NOWE / "audio" / L).mkdir(parents=True, exist_ok=True)
train, val, meta, pominiete = [], [], [], 0
for l in (STARE / "metadata.csv").read_text(encoding="utf-8").splitlines():
    p = l.split("|")
    if not l or odrz.get(p[0]):
        continue
    ps = fonemy(p[1])
    if ps is None:
        pominiete += 1; continue
    cel = NOWE / p[0]
    if not cel.exists():
        os.link(STARE / p[0], cel)
    meta.append("|".join([p[0], p[1], ps, L, "male", p[5]]))
    (val if p[0] in val_stare else train).append(f"{p[0]}|{ps}|0")
sek_stare = sum(float(m.split("|")[-1]) for m in meta)
n_stare = len(train)
for l in (NOWE / "wl_meta.jsonl").read_text(encoding="utf-8").splitlines():
    r = json.loads(l)
    ps = fonemy(r["tekst"])
    if ps is None:
        pominiete += 1; continue
    meta.append("|".join([r["plik"], r["tekst"].replace("|", "/"), ps, L, "male", str(r["sek"])]))
    train.append(f"{r['plik']}|{ps}|0")
sek = sum(float(m.split("|")[-1]) for m in meta)

(NOWE / f"stage2_{L}").mkdir(exist_ok=True)
(NOWE / f"stage2_{L}" / "train_list.txt").write_text("\n".join(train) + "\n", encoding="utf-8")
(NOWE / f"stage2_{L}" / "val_list.txt").write_text("\n".join(val) + "\n", encoding="utf-8")
# polowki: trening.py (POLOWKI=1) bierze A w epokach parzystych, B w nieparzystych -> "epoka" ~90 min zamiast ~3 h,
# czyli 3 epoki w tygodniowej kwocie zamiast 1 (nie zaczynamy epoki, na ktora nie starczy budzetu)
import random
pom = train[:]; random.Random(42).shuffle(pom)
for nazwa, czesc in (("a", pom[0::2]), ("b", pom[1::2])):
    (NOWE / f"stage2_{L}" / f"train_list_{nazwa}.txt").write_text("\n".join(czesc) + "\n", encoding="utf-8")
(NOWE / "metadata.csv").write_text("\n".join(meta) + "\n", encoding="utf-8")
shutil.copy(STARE / "OOD_texts.txt", NOWE / "OOD_texts.txt")     # fonemy OOD jeszcze ze sklejonym trz; to tylko teksty do SLM loss
(NOWE / "wznowienie" / L).mkdir(parents=True, exist_ok=True)
if not (NOWE / "wznowienie" / L / E12.name).exists():
    os.link(E12, NOWE / "wznowienie" / L / E12.name)
stats = {"train": len(train), "val": len(val), "train_ze_starych": n_stare, "train_nowe_wl": len(train) - n_stare,
         "godziny": round(sek / 3600, 2), "godziny_stare": round(sek_stare / 3600, 2), "pominiete_fonemy": pominiete}
(NOWE / "stats.json").write_text(json.dumps(stats, indent=1))
(NOWE / "dataset-metadata.json").write_text(json.dumps({"title": "czytaj-kokoro-pl-dane-jan-staszczyk-24h",
    "id": "andrzejgicala/czytaj-kokoro-pl-dane-jan-staszczyk-24h", "licenses": [{"name": "CC-BY-SA-4.0"}]}))
print(stats)
