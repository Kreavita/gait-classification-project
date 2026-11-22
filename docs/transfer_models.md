# FoundationGait und BiggerGait auf Thermalbildern

Beide Experimente verwenden offizielle Netzwerkdefinitionen aus dem gepinnten
OpenGait-Checkout, mit dem gemeinsamen Trainer dieses Projekts. Sie sind
deklarierte Thermal-Transferexperimente, keine Reproduktion der Originalbenchmarks.
E08a bleibt der separate DINOv2-Mittelwertvergleich.

## E09: FoundationGait

Ausgangspunkt ist `FoundationGait_Scaling_Finetune` mit der offiziellen
0.03B-Konfiguration: P3D, Layerzahlen 1/4/8/4, Kanäle 64/128/256/512,
31 horizontale Poolingteile und der vortrainierte Projektor.
Das Label „0.03B“ ist der Upstream-Modellname; es ist nicht die Anzahl aller
Parameter einschließlich SSL-Projektor, Predictor und neuer Köpfe.

Aus dem [veröffentlichten SSL-Checkpoint](https://huggingface.co/opengait/OpenGait/commit/3c7e58acd560f4ebdc7e647f7eb39949ec1dd2d5)
wird der vollständige `teacher_backbone` strikt geladen. Student, SSL-Loss und
Optimizer gehören nicht zum Transfer. Die Re-ID-Projektion und die
Identitätsklassifikatoren werden neu initialisiert.

Standardmäßig bleibt der Teacher eingefroren, einschließlich BatchNorm.
Der im Finetune-Forward unbenutzte Predictor ist immer eingefroren.
`configs/ablations/E09_foundationgait_finetune.yaml` aktiviert zusätzlich
`layer4` und den Projektor. Der gemeinsame Optimizer ersetzt die ursprünglichen
separaten Lernraten pro Schicht.

Die ursprünglichen acht Crop-Gruppen setzen deutlich größere Batches voraus.
Hier wird `crop_list: [1]` verwendet: ein Ganzkörper-Crop mit 64×44 Silhouetten.
P×K liefert gerade Batchgrößen, wie es die offizielle Crop-Funktion verlangt.

## E08: BiggerGait Group 2B/6G

For condition classification, the adapter also exposes the official BN-neck
classifiers during evaluation. Upstream computes those logits but returns an
empty `training_feat` dictionary in eval mode, because its interface targets
Re-ID. Scoped forward hooks capture each head's existing logits and concatenate
them in the upstream head order. BatchNorm and dropout stay in eval mode; no
additional classifier or second forward pass is introduced. The hooks are
removed even if inference fails. Classification smoke checks now require finite
eval logits for a single clip as well as finite embeddings. This fixes the
`Unexpected classification logits` failure at the first C08/B08 validation.
Retry affected experiments in a fresh run directory after updating the code;
existing source-fingerprint checks still apply to resume.

Verwendet wird die offizielle Group-Konfiguration mit zwei geteilten Gait-Heads,
sechs Layergruppen und DINOv2-S. Der
[CCPG-Checkpoint](https://huggingface.co/opengait/OpenGait/commit/77eaf857afc55a17ad560a6401709b57e6789c82)
enthält den gesamten DINO-Encoder, den Maskenzweig, die HumanSpace-Convs und
die Gait-Netze. Ein separater Google-Drive-Maskendownload ist damit unnötig.

Die veröffentlichten Parameter tragen teilweise ältere Namen:

- `Gait_Net_1/2` wird auf `real_gait.0/1` abgebildet; doppelte Namen geteilter
  Heads müssen identische Tensorwerte enthalten.
- DINOv2-Embedding-, Block-, Norm- und LayerScale-Namen werden auf Hugging Face
  abgebildet. Kombinierte QKV-Tensoren werden entlang der Ausgangsdimension
  in Query, Key und Value geteilt.
- Nur die Identitätsklassifikatoren werden ersetzt. Alle übrigen benötigten
  Parameter müssen vorhanden sein und exakt passende Formen besitzen.

Die offizielle aktuelle BiggerGait-Datei verwendet Hugging Face DINOv2.
Damit gilt dessen Positionsinterpolation; die ältere im Checkout vorhandene
DINO-Variante verwendet einen kleinen Offset bei der Interpolation. Ein exakt
bitidentisches Reproduzieren des älteren Checkpoint-Erzeugers wird nicht behauptet.

Als Eingabe dienen die maskierten Thermal-Anzeigeintensitäten. Außenliegendes
Nullpadding wird entfernt, der Vordergrund mit erhaltenem Seitenverhältnis
auf 448×224 zentriert, dreifach repliziert und wie im offiziellen
`BaseRgbTransform` normalisiert. DINO und Maskenzweig bleiben eingefroren;
Gait-Netze und HumanSpace-Convs werden angepasst.

Der auf RGB gelernte Maskenzweig kann bei Thermalbildern unbrauchbare oder
leere Masken liefern. Ein nichtendliches oder verschwindendes Embedding wird
als Fehler gemeldet. Dieses Domain-Shift-Risiko ist Teil des Experiments.
E08 verwendet P=2, K=2 und zwei Akkumulationsschritte, damit der hochauflösende
Transformer weniger Speicher benötigt. Der Triplet-Loss sieht dabei weniger
Identitäten pro Schritt als die übrigen Standardexperimente.
Wegen des bilinearen Upsampling-Backwards der offiziellen HumanSpace-Convs
ist `training.deterministic: false` gesetzt; der Seed allein garantiert hier
keine bitidentischen CUDA-Ergebnisse.

## Prüfumfang und Gewichte

CPU-Tests verwenden zufällige synthetische Tensoren für Forward, Backward,
Freeze-Verhalten, deterministische Inferenz und unvollständige Checkpoints.
Zusätzlich wurden die Metadaten der beiden echten veröffentlichten Checkpoints
gelesen: sämtliche erforderlichen Namen und Tensorformen passen nach der
dokumentierten Konversion. Dazu wurden rund 1,76 MB bzw. 1,28 MB an Dateibereichen
gelesen, keine Modell-Tensorwerte.

Das vollständige Herunterladen, SHA256-Prüfen und Laden erfolgt beim ersten
Trainingslauf. Die Loader verwenden `weights_only=True`; es gibt keinen unsicheren
Fallback und keinen zufällig initialisierten Ersatz bei fehlenden Gewichten.

| Modell | Originaldatei | SHA256 |
|---|---:|---|
| FoundationGait SSL 0.03B | 790.286.603 Bytes | `8a6c19d34eedb22918a522387b193017c1e6173864efc4bdd0970f65b1f59fe9` |
| BiggerGait CCPG Group | 255.037.838 Bytes | `727fdd0e0326c213ede6eef6cd7d8150d2ca25e01be7b7edac842627a8603768` |

Die Modellkonfigurationen enthalten vollständige Commit-IDs und Dateipfade.
Für einen bereits vorhandenen Download kann in `transfer_checkpoint` ein
lokaler `path` gesetzt werden; der SHA256 bleibt verpflichtend.
