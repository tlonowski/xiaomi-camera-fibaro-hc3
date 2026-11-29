# Kamera Xiaomi (C200 / Chuangmi) jako inteligentna czujka ruchu dla Fibaro HC3

[English version (README.en.md)](./README.en.md)

Projekt zamienia kamerę **Xiaomi Smart Camera C200** (`chuangmi.camera.046c04` i pokrewne modele `chuangmi.camera.*` bez natywnego RTSP) w szybką, lokalną czujkę ruchu dla **Fibaro Home Center 3 (HC3)** z rozpoznawaniem obiektów **YOLOv8n (ONNX)**:

- **Osobna czujka człowieka (`person`) i psa (`dog`)** — psy mogą nie zapalać światła albo wyzwalać własne urządzenie w HC3.
- **Zliczanie osób (NMS)** — wykrywanie wielu osób w strefie naraz i np. dołączanie drugiego światła przy `> 1` osobie.
- **Filtrowanie odległości i strefy (ROI)** — ignorowanie ruchu w sąsiednich pokojach widocznych przez otwarte drzwi.
- **Bramka ruchu (motion gate)** — nieruchome obiekty (np. płaszcz na wieszaku lub osoba siedząca nieruchomo w głębi) nie wyzwalają fałszywych alarmów.
- **Szybkie gaszenie po wyjściu** — po wykryciu opuszczenia strefy przez osobę światło gaśnie po `10s` zamiast czekać pełny cykl `60s`.
- **Tryb nocny w HC3** — w godzinach `23:00–05:59` ściemniacz włącza się na `25%`, a w dzień na `99%`.
- **Opcjonalny serwer NAS (Samba)** — lokalne archiwum nagrań z kamery z automatycznym limitem miejsca (`50 GiB`).

---

## Architektura

```text
[Kamera Xiaomi C200]
   │  (lokalny P2P CS2/miss — wymaga tej samej podsieci L2/L3)
   ▼
[go2rtc (RTSP relay)] ──► rtsp://<RELAY_IP>:8554/corridor
   │
   ▼  (TCP, 3 kl/s, low-delay)
[detector.py (ffmpeg + YOLOv8n ONNX)]
   ├── klasa 0 (person) w strefie + ruch ──► POST /api/devices/<PERSON_ID>/action/triggerMotion
   ├── wyjście ze strefy                  ──► POST /api/devices/<PERSON_ID>/action/clearMotion
   └── klasa 16 (dog) w strefie + ruch    ──► POST /api/devices/<DOG_ID>/action/triggerMotion
```

> **Ważne ograniczenie sieciowe Xiaomi (`CS2/miss`):**
> Kamery `chuangmi.camera.046c04` nie nawiązują lokalnego połączenia P2P spoza własnej podsieci (nawet z NAT-em). Dlatego **`go2rtc` musi działać na hoście w tej samej podsieci (VLAN) co kamera**, natomiast cięższa analiza wideo (`detector.py`) może działać na dowolnym mocniejszym serwerze w sieci po zwykłym TCP/RTSP (`:8554`).

---

## Wymagania

1. **Fibaro Home Center 3** (HC3) z dostępem do lokalnego REST API.
2. **Host z `go2rtc`** w tej samej podsieci co kamera (np. Raspberry Pi / Debian — zużycie ok. 1% CPU, brak dekodowania wideo).
3. **Host do analizy wideo (`detector.py`)** z Pythonem 3.10+ (może być ten sam host lub osobny mocniejszy serwer Linux/macOS — np. ok. 3–4% CPU na Core i7 przy 3 kl/s).

---

## Krok 1: Przekaźnik RTSP (`go2rtc`)

1. Pobierz `go2rtc` z oficjalnego repozytorium [AlexxIT/go2rtc](https://github.com/AlexxIT/go2rtc/releases).
2. Skopiuj `relay/go2rtc.example.yaml` jako `go2rtc.yaml` i uruchom tymczasowo:
   ```bash
   ./go2rtc -config go2rtc.yaml
   ```
3. Otwórz w przeglądarce `http://<RELAY_IP>:1984/add.html`, wybierz **Xiaomi** i zaloguj się **kodem QR** w aplikacji Mi Home (działa również dla kont logowanych przez Google — bez wpisywania hasła).
4. Zapisz wygenerowany adres `xiaomi://...` z `/api/xiaomi?id=<TWOJE_ID>&region=de` w sekcji `streams:` w `go2rtc.yaml` (dodaj `&subtype=1`).
5. Na Linuksie zainstaluj jako usługę systemd używając `relay/go2rtc.service`.

---

## Krok 2: QuickAppy i scena w Fibaro HC3

1. W panelu HC3 utwórz dwa QuickAppy typu **`com.fibaro.motionSensor`**:
   - **Człowiek:** wklej kod z `fibaro/quickapp_person.lua` i dodaj zmienną QuickApp `autoResetSec = 50`.
   - **Pies (opcjonalnie):** wklej kod z `fibaro/quickapp_dog.lua` i dodaj zmienną QuickApp `autoResetSec = 15`.
2. Utwórz scenę Lua na podstawie `fibaro/scene_corridor_light.lua`:
   - Wyzwalacz: urządzenie czujki człowieka, właściwość `value`, operator `anyValue`.
   - Podmień `lightId` oraz `sensorId` na swoje ID z HC3.

---

## Krok 3: Detektor obiektów (`detector.py`)

1. Utwórz środowisko wirtualne i zainstaluj pakiety (wersje binarne):
   ```bash
   python3 -m venv venv
   ./venv/bin/pip install --only-binary=:all: -r detector/requirements.txt
   ```
2. Pobierz lekki model `yolov8n.onnx` (COCO 80 klas, ok. 12 MB) do katalogu roboczego.
3. Skopiuj `.env.example` do `.env` i uzupełnij dane HC3 oraz adres `RTSP_URL`:
   ```bash
   cp .env.example .env
   ```
4. Dostosuj współrzędne strefy (`check_person_zone` i `is_exit_position` w `detector/detector.py`) do kadru Twojej kamery (`640x640`).
5. Uruchom testowo:
   ```bash
   ./venv/bin/python detector/detector.py
   ```
6. Na macOS możesz uruchomić skrypt w tle jako `LaunchAgent` (szablon: `detector/com.example.xiaomi-person-detector.plist`).

---

## Krok 4 (opcjonalnie): Lokalny NAS (Samba) dla nagrań z kamery

Jeśli chcesz jednocześnie zapisywać klipy z kamery na lokalnym dysku:

1. Zainstaluj Sambę i dodaj udział z `nas/smb.conf.snippet` (włącz `server min protocol = NT1` oraz `ntlm auth = ntlmv1-permitted` dla zgodności ze starszymi kamerami Xiaomi).
2. W aplikacji Mi Home włącz *Przechowywanie w sieci NAS* wskazując serwer i udział `xiaomi_nas`.
3. Skopiuj `nas/xiaomi-nas-cleanup.py` do `/etc/cron.hourly/xiaomi-nas-cleanup` (`chmod +x`), aby automatycznie pilnował limitu miejsca (domyślnie `50 GiB`, usuwając najstarsze katalogi `YYYYMMDDHH`).
