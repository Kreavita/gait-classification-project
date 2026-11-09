# E17: klassische Bewegungsmessung und Re-ID-Vergleich

Die Messung verwendet die Originalsequenzen. Die synthetischen Tests prüfen die Bewegungsberechnung.

Zusätzlich kann `scripts/classify_speed.py` die Messwerte als skalaren
Klassifikator für normal/bag/fast oder normal/bag verwenden. Dabei werden
Normalisierung und Klassenmittel ausschließlich auf Training geschätzt.
Anleitung und Grenzen: [classification.md](classification.md#classical-motion-diagnostic).
Die folgenden Re-ID-Vergleiche bleiben ein separates Nebenexperiment.

## Start auf dem Trainingsrechner

Mit dem aktualisierten Projektstand und der bestehenden Umgebung:

```bash
source .venv/bin/activate
python scripts/measure_speed.py \
  --data-root "$HOME/gait-zips" \
  --inventory "$HOME/gait-work/manifests/inventory.json" \
  --cache-root "$HOME/gait-work/cache_v1" \
  --reference-runs "$HOME/gait-work/runs_ce_v2" \
  --out "$HOME/gait-work/classical_speed_v1"
```

`--reference-runs` ist optional und ergänzt passende bestehende Modellresultate
in der Vergleichstabelle. Ohne explizite Pfade gelten die exportierten Variablen
`DATA_ROOT`, `WORK_ROOT`, `CACHE_ROOT` und `MANIFEST_ROOT`, sofern vorhanden.
Die `.env` wird nicht selbst geladen. Ein vorhandener Ausgabeordner wird
abgelehnt; für einen weiteren Lauf einen neuen Pfad verwenden.

Das Verfahren läuft auf der CPU mit den vorhandenen Projektpaketen und trainiert
keine Modelle. Die separate Ausführung erfordert keinen Neustart oder Resume
der Deep-Learning-Läufe. Caches und Runs bleiben unverändert. Originalbilder
sind erforderlich: Zentrierte Personencrops enthalten die Ortsbewegung im
ursprünglichen Bild nicht mehr.

Für v3-Caches wird die neue Maskenerkennung reproduziert. Fehlende Masken
ergeben fehlende Geschwindigkeitswerte, nicht null; der Thermal-Datensatz bleibt
vollständig. Die folgende bisherige Messdefinition gilt für v2. Details:
[Vorverarbeitung v3](preprocessing_v3.md).

## Messdefinition

1. Identitäts-, Aufnahme- und Inhalts-Leakage ausschließen. Inventar, Manifest,
   Preprocessing-Version, Cache-Prüfsummen und Frame-Fingerprints abgleichen.
2. Dieselben vier gültigen 16-Frame-Fenster wie im bisherigen Test auswählen.
   Im Pilot sind das je Testaufnahme 64 unterschiedliche Frames; andere
   Aufnahmen können überlappende oder weniger Fenster liefern.
3. Die Vordergrundsegmentierung auf Original-JPEGs bei Bildbreite 360
   wiederholen. Die resultierende Silhouette muss für jeden ausgewählten Frame
   pixelgenau zum Cache passen. Schwerpunkt und Maskenhöhe **vor dem Cropping**
   bestimmen und auf ursprüngliche JPEG-Koordinaten zurückskalieren.
4. Für x und y eine robuste Theil–Sen-Steigung gegen den Frameindex bestimmen.
   Die Länge des zweidimensionalen Steigungsvektors ist die geschätzte
   Translation in ursprünglichen **JPEG-Pixeln pro Frame**.
5. Durch die mediane projizierte Maskenhöhe teilen: **Körperhöhen pro Frame**.
   Die vier Clipwerte werden arithmetisch gemittelt.

Die Ortsbahn wird pro Clip angenähert. Es wird keine Gerade durch die zeitlichen
Lücken zwischen Clips gelegt, und fehlende Frames werden nicht übersprungen.
Die Kamerakorrektur verfolgt Hintergrund-Eckpunkte mit pyramidalem
Lucas–Kanade-Optical-Flow außerhalb von Person und Overlays. Vorwärts-/Rückwärts-
konsistenz und Übereinstimmung der Verschiebungen prüfen die Tracks. Die
kumulierte mediane Hintergrundtranslation wird von der Personenbahn abgezogen.
Weniger als sechs konsistente Tracks oder inkonsistente Bewegung ergeben eine
fehlende Korrektur, **keine Kamerabewegung von null**. Eine korrigierte Aufnahme
benötigt gültige Korrekturen in sämtlichen gewählten Clips.

Parameter: [classical_speed.yaml](../configs/classical_speed.yaml). Identitäts-
und Bedingungslabels gehen nicht in die Extraktion ein. Es gibt keine auf
Testpersonen angepassten Parameter oder Geschwindigkeitsgrenzen.

## Verwendung als nicht-neuronale Vergleichsmethode

| Variante | Skalar für die Re-ID-Entscheidung |
|---|---|
| `E17_relative_speed` (primär) | Kamerarelative Translation in projizierten Körperhöhen/Frame |
| `E17_pixel_speed` (Diagnostik) | Kamerarelative Translation in JPEG-Pixeln/Frame |
| `E17_relative_speed_camera` (Diagnostik) | Körperhöhen/Frame nach Hintergrund-Translationskorrektur |

Die Referenz mit der kleinsten **absoluten Differenz** zum Query-Messwert gewinnt.
Kosinusähnlichkeit wäre bei positiven Skalaren immer eins und würde die Größe
der Geschwindigkeit verwerfen. Exakte Distanzgleichstände erhalten erwartete
Ranking-Metriken bei gleichverteilter Reihenfolge innerhalb des Gleichstands.
Alle Varianten werden ausgewiesen, ohne Auswahl anhand des Testsets.

Validation und Test verwenden die bestehenden Bedingungen und Ausschlüsse,
insbesondere `normal_to_bag` und `normal_to_fast`. Fehlt ein benötigter Messwert,
ist der betreffende Vergleich `unavailable`; die Testgruppe wird nicht
verkleinert. Der optionale Modellvergleich akzeptiert nur identische
Testpersonen/-aufnahmen, Frame-Fingerprints, Frameindices und Protokolle.
Nicht passende Runs werden mit Grund in der Provenienz aufgelistet.

## Ausgaben

Unter `~/gait-work/classical_speed_v1/` entstehen:

- `recording_speeds.csv`: Zahlen pro Aufnahme und verfügbare Kamerakorrekturen;
  `fps` und `physical_speed_m_s` bleiben leer.
- `measurements.json`: Schwerpunktbahnen, Frameindices, Steigungen, Maskenhöhen,
  Anpassungsresiduen und Kamera-Trackdiagnostik pro Clip.
- `metrics.json`: Re-ID-Metriken pro Variante, Bedingung und Validation/Test.
- `comparison.csv`, `report.md`: E17 und optional vorhandene Modellresultate;
  eine deterministische Messung wird nicht als drei Seeds ausgegeben.
- `speed_by_condition.svg`, `speed_vs_models.svg`: Bedingungen und Modellvergleich
  (Matplotlib ist über das bisher installierte `opengait`-Extra vorhanden).
- `provenance.json`, `status.json`: Eingabe-/Quellcode-Prüfsummen, Parameter,
  Versionen und Status. Die Gesamtlaufzeit enthält auch Lesen und Berichterstellung;
  sie ist kein isolierter Inferenzbenchmark.

## Aussagegrenzen

**Gemessen wird Bildbewegung, keine physikalisch kalibrierte Gehgeschwindigkeit.**
Bildrate und räumliche Kalibrierung sind nicht verifiziert. Deshalb gibt es keine
m/s oder km/h. JPEG-Pixel sind keine nativen Sensorpixel.

Körperhöhen-Normierung reduziert reine Größenunterschiede im Bild, korrigiert
aber keine vollständige Perspektive. Die Maskenhöhe ist keine anatomische
Körpergröße. Schwerpunktbewegungen können durch Pose, Kleidung, Tasche oder
Segmentierungsfehler entstehen. Die Kamerakorrektur modelliert Translation,
keine allgemeine Rotation, Skalierung, Parallaxe oder bewegte Hintergründe.

Geschwindigkeit ist nicht identitätsinvariant: Dieselbe Person kann normal und
schnell gehen. E17 ist eine einfache Vergleichsmethode, deren Nutzen anhand der
ausstehenden Messwerte geprüft werden muss. Sie wird nicht als zusätzliches
Merkmal in die bereits trainierten neuronalen Modelle eingespeist.

Methodenquellen: [SciPy Theil–Sen](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.theilslopes.html),
[OpenCV Lucas–Kanade](https://docs.opencv.org/4.x/dc/d6b/group__video__track.html).
