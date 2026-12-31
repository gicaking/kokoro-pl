#!/usr/bin/env bash
# Sklada paczke do proby na cudzej karcie: 120+12 nagran jednego lektora z listami, OOD_texts, baza Kokoro, trening.py i test.
# Dane nie leza w repo. DANE = katalog etapu A (audio/, OOD_texts.txt), LISTY = katalog z train_list.txt i val_list.txt,
# BAZA = kokoro_base.pth. Wynik: test_gpu/kokoro_pl_test.tar.gz (okolo 0,4 GB).
set -euo pipefail
cd "$(dirname "$0")"
: "${AUDIO:?katalog z wav}" "${LISTY:?katalog z listami}" "${OOD:?OOD_texts.txt}" "${BAZA:?kokoro_base.pth}"
P=paczka/kokoro_pl_test; rm -rf paczka; mkdir -p $P/dane/lista $P/konfig
head -120 "$LISTY/train_list.txt" > $P/dane/lista/train_list.txt; head -12 "$LISTY/val_list.txt" > $P/dane/lista/val_list.txt
cut -d'|' -f1 $P/dane/lista/*.txt | while read -r w; do mkdir -p "$P/dane/$(dirname "$w")"; cp "$AUDIO/$(basename "$w")" "$P/dane/$w"; done
cp "$OOD" $P/dane/OOD_texts.txt; cp "$BAZA" $P/konfig/kokoro_base.pth; cp ../konfig/kokoro_symbols.py $P/konfig/
cp ../kaggle/C_trening/trening.py test_gpu.sh test_gpu.py $P/
echo "Nagrania: Wolne Lektury (wolnelektury.pl), CC BY-SA. Najpierw: bash test_gpu.sh przygotuj, potem na wolnej karcie: bash test_gpu.sh. Odeslij raport.txt" > $P/CZYTAJ.txt
tar -C paczka -czf kokoro_pl_test.tar.gz kokoro_pl_test; ls -la kokoro_pl_test.tar.gz
