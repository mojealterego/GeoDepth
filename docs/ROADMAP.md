# GeoDepth Ω — status v0.16.0

## Potwierdzone lokalnie
- Oryginalne DA3 Small i Base FP32, kontrola SHA-256 i strict-load; Small FP16/AQ4/AQ6, eksperymentalny dynamiczny INT8 CPU.
- TSDF, eksperymentalne Gaussy 4D/5D, Representations5D, KPlanes5D: nie wykazano przewagi pola RGB nad NN.
- ENGINE v1, secure NPZ, konsensus, odtwarzanie Base z sześciu wolumenów, fallback rozdzielczości.
- v0.14: benchmark referencyjny Sim(3), F1/Chamfer/AUC, rzeczywiste pose conditioning, 223 testy.
- v0.15: natywny ray decoder, audyt p90 kierunku/początku i osi Z, kontrola rotacji i centrów na rozłącznych kotwicach; 230 testów. 8 przebiegów 140 px, dodatkowy 280 px nieukończony (3/4).
- v0.16: fast_ray, graf Sim(3), weryfikacja nakładających się widoków, statyczna rekonstrukcja okienkowa i odmowa eksportu niespójnej sceny. 242 testy, 12 nowych. WHL z niezależną inferencją Small.
- Benchmark 140 px: Small 7,462→1,013 s, Small+kamery 7,743→0,960 s, Base 9,925→2,995 s, Base+kamery 9,877→3,114 s. Pojedyncze pomiary na jednej scenie. Domyślny token decoder bez zmian; F1 nie poprawiło się konsekwentnie.
- Graf: koszt Small 323,775→9,272, Base 81,158→3,438; oba zestawy realnych predykcji odrzucono. Dokładne transformacje syntetyczne odzyskane w testach.
- Raport: reports/v16/benchmark_140.json. Instrukcja: docs/ZMIANY_v0.16_PL.md. Zdalnego CI nie uruchamiano.

## Publikacja
Każda kolejna iteracja ma być zapisana na main wraz z testami i raportami. Weryfikować Git blob SHA i stan gałęzi po zapisie. Wagi i pliki binarne niewprowadzone do repozytorium są nadal otwartą bramką dystrybucji; docelowo użyć Git LFS lub Releases bez naruszania licencji.

## Otwarte bramki
- v0.17: trenowana głowica GS-DPT / osobny eksperymentalny moduł, walidacja NVS z rozłącznymi widokami.
- v0.18: pełniejsza dynamiczna rekonstrukcja 4D/5D.
- v0.19: niezależne realne RGB-D z fizyczną referencją, wieloscenowa dokładność, kalibracja niepewności.
- v0.20: natywne AQ4/AQ6, optymalizacja pamięci, GPU/Vulkan/Android i 400 MP.
- DA3 Giant/Large: brak checkpointów; ograniczenia licencyjne przed integracją.
- Dystrybucja binarna, niezależny audyt końcowy, CI, brak certyfikacji produkcyjnej.

### Aktualizacja dystrybucji
- OMEGA v0.1/v0.2 Safetensors i TorchScript: 44 części, wszystkie zapisane w GitHub; instrukcje odtworzenia i sumy SHA-256.
- DA3 FP32/FP16/AQ4/AQ6: pełne checkpointy oczekują na transfer. Rejestr: models/repository_inventory.json.

### 2026-11-24 — bezpieczna ścieżka publikacji dużych checkpointów
- IMPLEMENTED: `omega_geodepth/model_release.py` — sprawdza 5 plików DA3 względem `repository_inventory.json`, ogranicza ścieżki, rozmiary i wykrywa symlinki, oblicza strumieniowo SHA-256.
- IMPLEMENTED: publikacja oryginalnych plików jako GitHub Release assets bez Base64 i dzielenia na tysiące blobów; preflight bez sieci, jawne `--publish`, GitHub `main` HEAD lease, tryb draft i weryfikacja zdalnego `sha256:` przed upublicznieniem.
- TESTED LOCALLY: 16 testów jednostkowych offline (`pytest -q tests/test_model_release_v17.py`); 0 błędów; sprawdzono składnię `py_compile`.
- BLOCKED: 5 checkpointów DA3 o łącznej wielkości 810442158 bajtów nie zostało opublikowanych: ich oryginalne bajty nie są dostępne w obecnej sesji; nie przeprowadzono zewnętrznego E2E wysyłki.
- v0.17 GS-DPT pozostaje OPEN; poniższy moduł dystrybucji nie stanowi implementacji ani treningu GS-DPT.

### v0.17 — eksperymentalna głowica Gaussian
- IMPLEMENTED / TESTED LOCALLY: `omega_geodepth/gsdpt.py`, 6 testów CPU, kontrolowany trening na syntetycznej scenie z rozłączną kamerą walidacyjną. Raport `reports/v17/gsdpt_synthetic.json`.
- Nie jest to pełny GS-DPT: integracja z cechami DA3, rzeczywiste dane NVS, zapis wytrenowanej głowicy, pełna regresja i ocena jakości pozostają OPEN. Checkpointy DA3 pozostają BLOCKED.

### OMEGA GeoDepth v4 — Activation-Aware Quantization
- IMPLEMENTED / TESTED LOCALLY: referencyjna kwantyzacja grupowa 4/6/8 bitów z wagą błędu opartą o diagonalny drugi moment aktywacji; `omega_geodepth/da3_quant/activation_v4.py`, 6 testów CPU, w tym limit pamięci po paddingu. Raport `reports/v17/activation_v4.json`.
- OPEN: kalibracja na prawdziwych aktywacjach DA3, pakowanie bitowe, zachowanie warstw geometrycznych, pełne checkpointy oraz porównawcza walidacja jakości głębi. Nie opublikowano nowego modelu.

### v0.17 — zapis i odczyt głowicy
- IMPLEMENTED / TESTED LOCALLY: `omega_geodepth/gsdpt_checkpoint.py`, zapis bez nadpisywania, ścisły kontrakt tensorów, limit 1 MiB, SHA-256 przed deserializacją, odrzucenie symlinków. 8 testów CPU na izolowanym podzbiorze, raport `reports/v17/gsdpt_checkpoint.json`. Wymagany zaufany katalog i POSIX. Pełna regresja, rzeczywista inferencja DA3 oraz wytrenowany checkpoint na realnych danych pozostają OPEN/BLOCKED.

### v0.17 — adapter DA3Output → GaussianHead
- IMPLEMENTED / TESTED LOCALLY: `omega_geodepth/gsdpt_bridge.py`, deterministyczne próbkowanie maksymalnie 512 obserwacji, promienie z uwzględnieniem skew, transformacja c2w, zachowanie jednostek względnych, pomijanie nieprawidłowej głębi. 11 nowych testów, 19 łącznie z checkpointem; raport `reports/v17/gsdpt_bridge.json`.
- Testy na syntetycznym kontrakcie DA3Output; to adapter RGB/ray po inferencji, nie ekstraktor cech backbone. Rzeczywista integracja i trening DA3 nadal BLOCKED; pełna regresja NOT RUN.

### v0.17 — reprodukowalny checkpoint syntetyczny
- IMPLEMENTED / TESTED LOCALLY: `scripts/reproduce_gsdpt.py`, 40 iteracji, osobna kamera holdout, rzeczywisty plik `artifacts/v0.17-experimental/gsdpt_synthetic.safetensors`, identyczny render po ponownym odczycie. Raport `reports/v17/gsdpt_reproduce.json`.
- 20/20 testów izolowanego podzbioru (8 checkpoint, 11 bridge, 1 reprodukcja). Nie jest to checkpoint DA3 ani głowica wytrenowana na realnych obrazach. Pełna regresja i walidacja NVS na rzeczywistych danych pozostają otwarte.

### v0.17 — natywny eksport cech backbone
- IMPLEMENTED: opcjonalny eksport warstwy 11 w DA3RealCPU FP32; mapowanie patch 14×14 do próbkowanych obserwacji głębi. Small 389 / Base 773 kanały wejściowe głowicy, limit 504 px i 8 widoków.
- TESTED LOCALLY: 10 testów helpera i mostu na kontrolowanym module PyTorch; 30/30 testów izolowanego podzbioru. Zmiany w runtime nie zostały uruchomione lokalnie. Raport `reports/v17/da3_features.json`.
- BLOCKED: rzeczywisty E2E DA3, trening głowicy na natywnych cechach, pełna regresja. Instrukcja `docs/DA3_BACKBONE_PL.md`.

### OMEGA v4 — pakowanie aktywacyjnie kwantyzowanych wag liniowych
- IMPLEMENTED / TESTED LOCALLY: `da3_quant/packed_v4.py`, format SafeTensors, SHA-256, walidacja układu i zakresu kodów, limit elementów, kanoniczne pakowanie 4/6/8-bitowe bez paddingu wierszy w strumieniu. 12 nowych testów, 18/18 z poprzednią kwantyzacją. Raport `reports/v17/packed_v4.json`.
- Kodek AQ v2 wydzielony bez zmiany funkcji do `bitpacking.py`; 99 porównań ze wzorcem całkowitoliczbowym. Import całego legacy AQ v2 po refaktoryzacji i pełna regresja nieuruchomione (brak klonu DNS).
- Benchmark syntetycznej warstwy 256×256: FP32 262144 B, archiwa AQ4 37112 B, AQ6 53496 B, AQ8 69880 B. Dokładny roundtrip już skwantyzowanych wag, nie FP32. Pełny model DA3, kalibracja rzeczywistych aktywacji i natywne kernele nadal OPEN/BLOCKED.

### v0.17 — fuzja wielopoziomowa DINOv2
- IMPLEMENTED / TESTED LOCALLY: `omega_geodepth/layer_fusion.py`, eksport kontraktowy warstw 5/8/11, próbkowanie patchy, uczone bramki softmax i zachowanie kanałów RGB/ray. Small 389 / Base 773 kanały wyjściowe. 12 nowych testów, 30/30 izolowanego podzbioru. Raport `reports/v17/layer_fusion.json`.
- To fuzja wielopoziomowa na tej samej siatce przestrzennej, nie pełna piramida wielorozdzielcza. Integracja z DA3RealCPU i trening wspólnie z GaussianHead, zapis bramek oraz rzeczywisty E2E pozostają OPEN/BLOCKED.

### v0.17 — wspólna głowica fusion/Gaussian
- IMPLEMENTED / TESTED LOCALLY: `joint_gsdpt.py`, wspólna optymalizacja LayerFusion i GaussianHead (384/768), zgodność z `fit`, checkpoint SafeTensors z pinem rodzica SHA-256 i ścisłym schematem. 8 nowych testów, 38/38 w izolowanym podzbiorze. Raport `reports/v17/joint_gsdpt.json`.
- Kontrolowane losowe deskryptory i syntetyczne cele z tego samego renderera, osobna kamera holdout; nie wykazano jakości na realnym DA3. Brak pełnej regresji, integracji eksportu wielu warstw w runtime i rzeczywistej kalibracji.

### OMEGA v4 — automatyczny kolektor aktywacji
- IMPLEMENTED / TESTED LOCALLY: `da3_quant/calibration_v4.py`, hooki wejść warstw liniowych backbone, deterministyczne próbkowanie, limit pamięci próbek i liczby batchy, ochrona modułów geometrycznych i aliasów parametrów/buforów. 10 testów CPU, raport `reports/v17/calibration_v4.json`.
- Rzeczywiste aktywacje oryginalnych DA3 Small/Base nadal BLOCKED. Wymagany wyłączny dostęp do sieci CPU FP32 eval i zaufane dane wejściowe.

### OMEGA v4 — zintegrowany pipeline kalibracji i pakowania delta
- IMPLEMENTED / TESTED LOCALLY: `da3_quant/pipeline_v4.py`, automatyczna eskalacja 4/6/8 bitów lub zachowanie FP32, rozłączne próbki kalibracyjne/walidacyjne, lokalny błąd L2, integralność SafeTensors i fingerprint całego stanu rodzica, ochrona głowic. 7 nowych testów; 17/17 izolowanego podzbioru. Raport `reports/v17/pipeline_v4.json`, instrukcja `docs/AQ_V4_PL.md`.
- Testy na kontrolowanej sieci PyTorch. Format delta wymaga rodzica, odtwarza FP32, nie stanowi samodzielnego skompresowanego modelu ani natywnego kernela. Realny DA3, metryki głębi, pełny checkpoint i pełna regresja pozostają OPEN/BLOCKED.

### 2026-11-29 — recovery i bramka modeli
- `scripts/bootstrap_models.py`: przywraca cztery modelowe pliki OMEGA z 44 części i jawnie pobiera oficjalne Small/Base z przypiętych HF revisions (po akceptacji licencji). Integralność: wielopoziomowa Git SHA-1 i SHA-256, atomowe zapisanie, idempotencja, brak domyślnego network fetch.
- `tests/test_bootstrap_models.py`: **12/12** testów deterministycznych (lokalnie, bez realnego downloadu). Dodatkowy lokalny test przywrócił oryginalne 5 187 384 B OMEGA v0.2 z 15 części i potwierdził SHA-256.
- Otwarte `BLOCKED`: rzeczywiste bajty 5 checkpointów DA3 na GitHub, zależność od zewnętrznego HF na świeżym klonie; zdalny E2E z modelami i CI jeszcze niezweryfikowane.

### OMEGA v4 — samodzielny format transportowy wag
- [x] Implementacja i testy podetapu formatu: `da3_quant/standalone_v4.py`, konwersja zweryfikowanej delty do pełnego stanu, odtworzenie bez oryginalnych wartości wag, ścisła walidacja kluczy/dtype/shape oraz ochrony i aliasów. 13/13 testów CPU; naprawiono odrzucanie nieobsługiwanych współdzielonych widoków już przy budowie. Raport `reports/v17/standalone_v4.json`, instrukcja `docs/AQ_V4_STANDALONE_PL.md`.
- Benchmark kontrolowanej sieci: 34264 B FP32 SafeTensors, 6768 B pełne AQ v4, odtworzenie bitowo zgodne z deltą. Nie jest to pełny checkpoint DA3 ani natywny runtime. Rzeczywista walidacja Small/Base, E2E NVS oraz pełna regresja nadal otwarte; v0.17 niezamknięty.
