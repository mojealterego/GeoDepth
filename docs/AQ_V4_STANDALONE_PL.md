# AQ v4 — samodzielny format wag (schema 4.1)

`build_archive(model, delta, digest)` sprawdza deltę względem dokładnego modelu bazowego, zachowuje skompresowane tensory i dodaje wszystkie pozostałe elementy state_dict. Wymaga zaufanego CPU modelu oraz wyłącznego dostępu podczas konwersji.

`restore_archive(architecture, data, digest)` wymaga świeżo utworzonej, zaufanej architektury CPU o zgodnym state_dict, ale nie wymaga oryginalnych wartości wag. Otrzymany słownik należy wczytać przez load_state_dict(strict=True). Oczekiwany SHA-256 archiwum musi pochodzić z zaufanego źródła.

Format: SafeTensors, schema [4,1], parent fingerprint i klucze raw:/packed:. Parametry chronione są zachowywane bez kwantyzacji. Zgodne aliasy są dozwolone, współdzielone widoki o różnych układach odrzucane. Limit 1 GiB nie jest gwarancją pamięci procesu; format wczytuje dane do RAM i odtwarza FP32. Nie zawiera kodu architektury, nie jest natywnym kernelem i nie został sprawdzony na oryginalnych DA3 Small/Base.
