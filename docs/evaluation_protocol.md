# Evaluationsprotokoll v1

Arbeitshypothese: Unseen-Identity-Re-Identification/Verification. Es werden keine
medizinischen Gangdiagnosen und keine Gender- oder Closed-Set-Klassifikationswerte
als primäres Resultat ausgegeben.

## Einheit und Splits

Eine Zeile entspricht einer Aufnahme/Repräsentation. `person_id` entsteht aus
Unicode-normalisiertem, kleingeschriebenem Ordnernamen mit vereinheitlichten
Leerzeichen; `source_recording_id` aus Person, Umgebung und Bedingung.
Dies sind konservativ aus Dateinamen abgeleitete Labels, keine unabhängig
verifizierten Probanden-IDs. Schreibvarianten und Zusammenfassung mehrerer
Durchgänge in einem Ordner müssen anhand der Originalannotation geprüft werden.
Der Importer führt ähnlich klingende Namen ausdrücklich nicht automatisch zusammen.

Gray und RGB teilen die Quell-ID. Standardmäßig wird nur Gray verwendet.
Identitäten werden mit `split_seed=42` auf etwa 70/15/15 % verteilt, mindestens
je zwei Identitäten pro Split. Zunächst werden feste, ergebnisunabhängige
Qualitätskriterien angewendet. Die Pilot-Kohorte verlangt verwertbare normal-,
bag- und fast-Aufnahmen pro Person. Erst diese festgelegte Kohorte wird nach
Identität gesplittet; Hash, Auswahlregeln und Ausschlüsse werden gespeichert.
Dadurch entstehen bei Qualitätsausfällen keine leeren Validierungssplits.
Die Auswahlverzerrung zugunsten gut sichtbarer Personen ist eine Grenze des
Pilotversuchs. Personen dürfen nicht anhand von Modellresultaten umverteilt werden.

Alle Fenster einer Aufnahme bleiben in einem Split. Ein Trainingsbatch enthält
P verschiedene Personen und K Aufnahmen pro Person. Falls K unabhängige Aufnahmen
fehlen, wird mit Wiederholung und neuem zeitlichem Fenster gesampelt; das wird
nicht als zusätzliche unabhängige Aufnahme interpretiert.

## Sampling und Repräsentationen

Vorverarbeitung entfernt festgelegte Kameraeinblendungen, segmentiert mit Otsu,
Mindestkontrast, Morphologie und Komponentenfilter. Angeschnittene Personen werden
standardmäßig ausgeschlossen. Maskenlöcher werden gefüllt. Alle Originalindizes
bleiben erhalten. Es gibt kein Padding, keine erfundenen Zwischenframes und kein
Überbrücken fehlender/verworfener Frames.

Training verwendet zufällige zusammenhängende Fenster; Evaluation bis zu vier
deterministisch über gültige Fensterstarts verteilte Clips. Diese Clips dürfen
innerhalb einer Aufnahme überlappen; ihre normierten Embeddings werden zu genau
einem Aufnahme-Embedding gemittelt und erneut normiert. Sie zählen nicht als
unabhängige Retrieval-Proben. Clipdauer in Sekunden ist mangels belegter FPS unbekannt.

E15 verwendet mit `eval_clips: 1` genau den ersten Frame des ersten gültigen
Evaluationsclips je Aufnahme. E16 verwendet das zeitliche Mittel des mit der gleichen
Heuristik von Vordergrund befreiten Bilds. E16 kann Segmentierungsreste enthalten
und ist deshalb nur ein Confounder-Indikator.

## Gallery und Probe

Standard: normal→normal, normal→bag, normal→fast. Zusätzlich normal
indoor→outdoor und outdoor→indoor, wenn die Daten vorliegen.

Gallery und Probe gehören zum gleichen gehaltenen Split. Self-Matches,
gleiche `source_recording_id` und identische vollständige Content-Fingerprints
werden ausgeschlossen. Die gemeinsame Testidentität zwischen unabhängiger Gallery
und Probe ist beabsichtigt. Mehrere Ausschnitte derselben Aufnahme ersetzen keine
zweite Erhebung.

Ohne passendes echtes Positiv wird eine Probe aus Retrieval ausgeschlossen, aber
die Zahl wird explizit als `skipped_queries` berichtet. Ohne ein einziges gültiges
Positiv wird der Vergleich `unavailable`. Fehlende Bedingungen/Umgebungen werden
ebenfalls so markiert. Andere gültige Vergleiche bleiben auswertbar.

## Metriken

Cosine Similarity auf L2-normalisierten Aufnahme-Embeddings ist vorab festgelegt.
Bei OpenGait werden die Körperteile einzeln normalisiert und gleich gewichtet
konkateniert. Retrieval verwendet absteigende Ähnlichkeit und eine stabile
Sortierung bei Gleichständen (keine zufällige Tie-Optimierung).

- Rank-1/Rank-5: mindestens ein echtes Positiv unter den ersten k verfügbaren
  Gallery-Aufnahmen. Bei kleinen Galerien ist Rank-5 trivial.
- AP: Mittel der Precision an den Rangpositionen aller echten Positiven.
- mAP/Rank-k: zuerst Mittel pro Probe-Identität, danach Mittel über Identitäten.
- Verification: alle zulässigen Gallery/Probe-Paare, ohne künstliches
  Oversampling von Negativen. Diese Paarmetrik ist nicht identitätsbalanciert.
- ROC-AUC: trapezoidale Integration mit gruppierten gleichen Scores.
- EER: linear interpolierter Schnitt von FAR und FRR auf der empirischen ROC.
- TAR@FAR 0.001/0.01: bester empirisch erreichbarer TAR bei FAR ≤ Ziel,
  ohne Interpolation auf künstlich kleine Fehlerraten. `far_resolution=1/N_neg`
  zeigt die begrenzte Aussagekraft kleiner Stichproben.

Die auf Test berichteten ROC-Punkte sind **beschreibende Testmetriken**. Sie
kalibrieren keinen einsatzfähigen Verifikationsschwellwert. Ein solcher müsste
separat auf Validation festgelegt und dann unverändert auf Test angewendet werden.

95-%-Intervalle für Retrieval resampeln **Probe-Identitäten**, nicht Frames.
Die Gallery bleibt dabei fest: Diese Intervalle messen nicht die Unsicherheit
einer neu gezogenen Gallery und sind keine vollständigen Populationsintervalle.
Verification-Intervalle sind noch nicht implementiert.

Der Auswahlscore ist das ungewichtete Mittel der gültigen Vergleichs-mAPs auf
Validation. Bei Gleichstand bleibt der frühere Checkpoint. Ein einziger abschließender
Testlauf je Training verhindert Checkpoint-Auswahl auf Test. Re-Evaluation mit
neuem Protokoll schreibt eine separate Datei und ersetzt keine Originalmetriken.

## Vergleichbarkeit

Mindestens drei Trainings-Seeds für endgültige Vergleiche, gleicher Identitätssplit.
Der Bericht aggregiert Seeds nur bei identischem Manifest, Hyperparametern und
Protokoll. Ein Seed erhält keine Standardabweichung. 16/32/48-Frame-Vergleiche
müssen dieselbe vorab gewählte Aufnahmekohorte verwenden; die Pipeline verweigert
zu kurze Sequenzen, statt stillschweigend pro Modell andere Personen auszuwählen.

Trainingsverlust ist Cross-Entropy auf Trainingsidentitäten plus Batch-hard Triplet
auf normierten Embeddings; GaitPart hat wie seine Quellkonfiguration nur Triplet.
OpenGait-Triplet wird pro Körperteil berechnet. Der eigene Batch-hard-Trainer
weicht von der offiziellen OpenGait-Lossaggregation ab; Aussagen über reine
Architekturunterschiede sind entsprechend zu begrenzen.
