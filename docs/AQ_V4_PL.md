# OMEGA AQ v4 — eksperymentalny pipeline delta

`calibrate_and_pack(model, calibration, validation, forward=...)` wymaga sieci CPU FP32 eval, wyłącznego dostępu oraz zaufanych danych. Zbiory kalibracji i walidacji muszą pochodzić z rozłącznych scen. Dla DA3 callback forward powinien wywoływać przypiętą sieć na przygotowanych tensorach zgodnych z jej kontraktem. Nie uruchomiono jeszcze tego połączenia na oryginalnym modelu.

Pipeline próbuje AQ4 → AQ6 → AQ8, wybiera najmniejszą precyzję spełniającą lokalny względny błąd L2 wyjścia warstwy (domyślnie 0,05), pozostawia FP32 gdy próg lub rozmiar nie jest spełniony. Ochrona głowic i aliasów w kolektorze. Weryfikacja SHA-256 całego archiwum i rzeczywisty fingerprint stanu rodzica.

`restore_state(model, data, digest)` odtwarza słownik stanu zgodny ze strict-load; nie mutuje rodzica. Niezmienione tensory są referencjami do jego stanu. Nie modyfikować ich in-place. Archiwum jest deltą i wymaga oryginalnego modelu. Nie jest pełnym skompresowanym checkpointem ani natywnym kernelem INT4/6/8. Próby na rzeczywistym DA3, walidacja głębi i całego modelu oraz format samodzielnej dystrybucji pozostają otwarte.

Limit próbek dotyczy pojedynczego wywołania collect; nie jest limitem całej pamięci procesu. Limity rozmiarów nie gwarantują zgodności z pamięcią telefonu.
