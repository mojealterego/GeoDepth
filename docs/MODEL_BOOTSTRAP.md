# GeoDepth Ω — odtwarzanie pełnych modeli na świeżym checkout

Problem: samo `git clone` na gałęzi `main` nie dostarcza jeszcze pięciu dużych checkpointów DA3. Nie należy mylić obecności `omega_da3_manifest.json` z obecnością `model.safetensors`. Do poprawnego uruchomienia pełnej inferencji potrzebne są rzeczywiste bajty oficjalnego modelu.

## Jedna komenda dla agenta z dostępem do Internetu

```bash
python -m pip install 'huggingface_hub>=0.30,<2'
python scripts/bootstrap_models.py --only all --allow-network --accept-license
```

Skrypt:

1. Odtwarza cztery modele OMEGA v0.1/v0.2 (Safetensors i TorchScript) z **44 części obecnych w Git**, bez sieci. Każda część przechodzi weryfikację Git blob SHA-1, a wynik końcowy SHA-256.
2. Pobiera **oficjalne DA3 Small FP32** z rewizji `e08cab65ca0ec38e7826075418411ab90cab4da3` do `models/da3/model.safetensors` i **DA3 Base FP32** z rewizji `6544606276a24280a81c2e8d6af456870ff34f4e` do `models/da3_base/model.safetensors`.
3. Weryfikuje rozmiar, SHA-256, przypięty manifest i lokalne pliki konfiguracji **przed dopuszczeniem modelu**. Zapis jest atomowy, bez nadpisywania uszkodzonych danych.
4. Nie zastępuje modeli atrapami i nie oznacza nieukończonej instalacji jako pomyślnej. Przerwanie lub błędny digest skutkuje błędem i kodem wyjścia 1.

Wymagane sumy SHA-256:

| Model | Bajty | SHA-256 |
|---|---:|---|
| DA3 Small FP32 | 137248940 | `364492e38a3a06d221ac75da7f6621ada3f2361cd24fde11ba79091e9f40efcf` |
| DA3 Base FP32 | 541518028 | `e01067dc1659613083d9145a9a2547ccdbe6ccbbf83c4fe7b3e8a4e2bdae78b5` |

## Tryb bez sieci — wagi otrzymane od użytkownika

```bash
python scripts/bootstrap_models.py --only synthetic
python scripts/bootstrap_models.py --only small --small-file /ścieżka/do/DA3-SMALL/model.safetensors
python scripts/bootstrap_models.py --only base  --base-file  /ścieżka/do/DA3-BASE/model.safetensors
```

Wszystkie komendy działają bez sieci, o ile odpowiednie pliki są dostępne. **Nie** wykonuj dowolnego importu pickle/torch.load na niezaufanych plikach. System inferencji nadal waliduje `safetensors`, architekturę oraz przypięte pliki źródłowe.

## Rozdzielone checkpointy i profile

Historyczne modele OMEGA są odtwarzane do `models/`, czyli tam, gdzie oczekuje ich oryginalny runtime. DA3 Small i Base pozostają oryginalnymi modelami z Hugging Face, na licencji Apache-2.0. Pochodne profili FP16/AQ4/AQ6 **nie są częścią powyższej komendy**; do ich odtworzenia wymagane są dostarczone wcześniej archiwa lub ponowne, jawne wygenerowanie z oryginalnego Small i osobna kontrola SHA-256.

Obecny GitHub nie przechowuje jeszcze tych pięciu dużych checkpointów. To jest obejście blokady wykonawczej, **nie wykonanie wymagania publikacji wszystkich wag w repozytorium**. Do trwałej publikacji potrzebny jest sprawdzony kanał Git LFS albo Release assets. Nie należy deklarować opublikowania samych bajtów wyłącznie na podstawie manifestu.

## Weryfikacja repozytorium

```bash
python -m unittest discover -s tests -p 'test_bootstrap_models.py' -v
```

Testy weryfikują m.in. uszkodzone części, fałszywy SHA, dowiązania symboliczne, kolizje ścieżek, ponowne uruchomienie, pobieranie z pamięci HF oraz brak niejawnego dostępu do Internetu. Testy są izolowane; pełna inferencja DA3 wymaga osobnego testu z rzeczywistymi wagami w środowisku docelowym.
