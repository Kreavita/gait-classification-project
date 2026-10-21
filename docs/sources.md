# Quellen und Abhängigkeiten

| Quelle | Verwendeter Stand | Zweck / Befund |
|---|---|---|
| [EJUST Dataport](https://ieee-dataport.org/documents/ejust-gait-thermal-1) | EJUST-GAIT-Thermal-1 | Quelle der Thermalsequenzen |
| [Originalpaper, IJCNN 2023](https://doi.org/10.1109/IJCNN54540.2023.10191513) | IJCNN 2023 | Tabellen/Protokoll hier nicht unabhängig reproduziert; keine übernommenen Paper-Scores |
| [NX-AI/xlstm](https://github.com/NX-AI/xlstm) | PyPI `xlstm==1.0.8` | Offizieller xLSTMBlockStack, mLSTM und sLSTM; Apache-2.0 laut Repository |
| [OpenGait](https://github.com/ShiqiYu/OpenGait/tree/4d228e154ae6f7473db49e0ef33493be0c137601) | `4d228e154ae6f7473db49e0ef33493be0c137601` | Unveränderte Netzwerkdateien für GaitBase, GaitPart, DeepGaitV2-P3D, GaitGL |
| [ResNet18](https://docs.pytorch.org/vision/0.21/models/generated/torchvision.models.resnet18.html) | torchvision 0.21.0, `IMAGENET1K_V1` | ImageNet-RGB-Pretraining; bewusst dokumentierter Transfer auf replizierte Graukanäle |
| [VideoMAE-Base](https://huggingface.co/MCG-NJU/videomae-base-finetuned-kinetics/tree/488eb9a0565f257b32866000305c8178965eb9f6) | `488eb9a0565f257b32866000305c8178965eb9f6` | Kinetics-400, 16 Frames; Modellkarte: CC-BY-NC-4.0 |
| [DINOv2-Small](https://huggingface.co/facebook/dinov2-small/tree/ed25f3a31f01632728cabb09d1542f84ab7b0056) | `ed25f3a31f01632728cabb09d1542f84ab7b0056` | Modellkarte: Apache-2.0; E08a ist eigene Transfer-Baseline |
| [ViViT](https://huggingface.co/google/vivit-b-16x2-kinetics400/tree/8a7171a57f79b9aaa58bc8d977c002a0ea0f0d42) | `8a7171a57f79b9aaa58bc8d977c002a0ea0f0d42` | Kinetics-400, 32 Frames; Modellkarte: MIT |
| [FoundationGait-Gewichte](https://huggingface.co/opengait/OpenGait/tree/main/FoundationGait) | Öffentliches Verzeichnis am Prüftag vorhanden | Pretraining/CCPG/Gait3D/CCGR-MINI/Scoliosis1K gelistet; widerspricht veralteter README-Ankündigung |
| [BiggerGait-Code](https://github.com/ShiqiYu/OpenGait/blob/4d228e154ae6f7473db49e0ef33493be0c137601/opengait/modeling/models/BiggerGait_DINOv2.py) | Gleicher OpenGait-Commit | Erwartet u. a. pretrained_lvm und pretrained_mask_branch; nicht durch DINOv2-Mean-Pooling ersetzt |
| [FoundationGait-Checkpoint-Commit](https://huggingface.co/opengait/OpenGait/commit/3c7e58acd560f4ebdc7e647f7eb39949ec1dd2d5) | `3c7e58acd560f4ebdc7e647f7eb39949ec1dd2d5` | E09: Pretraining 0.03B; SHA256 aus LFS-Pointer geprüft |
| [BiggerGait-Checkpoint-Commit](https://huggingface.co/opengait/OpenGait/commit/77eaf857afc55a17ad560a6401709b57e6789c82) | `77eaf857afc55a17ad560a6401709b57e6789c82` | E08: CCPG Group 2B/6G; SHA256 aus LFS-Pointer geprüft |
| [PyTorch-Versionen](https://pytorch.org/get-started/previous-versions/) | torch 2.6.0 / torchvision 0.21.0 | Festgelegtes Projektprofil |

## Rechte und noch offene Voraussetzungen

Die JPEG-Archive enthalten keinen separaten Lizenztext. Die tatsächlichen
Dataset-Downloadbedingungen und institutionellen Regeln müssen aus dem
ursprünglichen Download/Forschungsprojekt dokumentiert werden. Die Originaldaten
werden nicht neu verteilt.

Im untersuchten OpenGait-Checkout wurde keine allgemeine LICENSE-Datei gefunden;
einzelne Dateien tragen eigene Copyright-/Lizenzhinweise. Daraus wird keine
allgemeine Lizenzfreigabe abgeleitet. Code wird als externer Checkout eingebunden,
nicht in diesem Repository kopiert. Nutzungs-/Weitergaberechte und konkrete
Checkpoint-Lizenzen bleiben zu klären.

Die VideoMAE-Modellkarte nennt eine nicht-kommerzielle Lizenz. Die übrigen
Modellkarten sind verlinkt; diese Bestandsaufnahme ist keine zusätzliche
Lizenzvergabe des Projekts.

## Architekturadaptionen

Der xLSTM-Import verwendet einen zeitlich auf den Import begrenzten Adapter für
die Änderung von `include_paths(cuda=True)` zu `include_paths(device_type="cuda")`
in Torch 2.6. Geprüft gegen die installierte Version 1.0.8, die
[PyTorch-Dokumentation](https://docs.pytorch.org/docs/2.6/cpp_extension.html)
und den [offiziellen CUDA-Loader](https://github.com/NX-AI/xlstm/blob/main/xlstm/blocks/slstm/src/cuda_init.py).
Die veröffentlichte Version 2.0.3 enthält die API-Korrektur, zieht aber zusätzliche
Abhängigkeiten wie `mlstm_kernels` ein. Das Projekt behält daher Version 1.0.8
mit dokumentierter Importanpassung bei; die Netzoperationen werden nicht verändert.

Die offiziellen OpenGait-`build_network`-/`forward`-Methoden werden unter einem
privaten Python-Namensraum geladen. Der Framework-BaseModel-Teil mit DDP,
eigenem Dataset und eigenem Runner wird durch einen kleinen Netzwerkadapter
ersetzt. Backbone-Implementierungen und Parameterformen bleiben erhalten.
Der Checkout wird auf Commit und Änderungen an versionierten Dateien geprüft.
Unversionierte OS-Dateien wie `.DS_Store` beeinflussen die Prüfung nicht.

Der Trainer verwendet seine eigenen Splits, Metriken, Lossaggregation und
Schedules. GaitGL-Inferenz wird wegen einer Upstream-Vorgabe einzeln pro Clip
ausgeführt. OpenGait-Fine-Tuning kann einen expliziten lokalen `checkpoint`
mit `checkpoint_sha256` laden; nur Identitätsklassifikatorköpfe werden ersetzt,
sonstige fehlende oder unpassende Parameter werden abgelehnt.

FoundationGait und BiggerGait laden die benötigten unveränderten
Klassendefinitionen aus denselben gepinnten Dateien über Python-AST. Dadurch
werden sachfremde DDP-, SSL-Trainings- und Visualisierungsimporte nicht ausgeführt.
Die offiziellen Vorwärtsoperationen bleiben erhalten. Der veröffentlichte
BiggerGait-Checkpoint benötigt eine explizite Tensorumbenennung und Aufteilung
der kombinierten QKV-Gewichte. Die Download-Metadaten beider E08/E09-Checkpoints
wurden per HTTP-Range ohne Laden ihrer Tensorwerte geprüft: keine fehlenden,
zusätzlichen oder forminkompatiblen benötigten Tensoren. Einzelheiten und
Abweichungen: [transfer_models.md](transfer_models.md).

HF-Konfigurationen pinnen die Revision. Der tatsächlich aufgelöste Commit und
die Normalisierung werden je Lauf gespeichert. Bei E08a wird DINOv2 bewusst
auf 224×224 statt der in der Modellkonfiguration gespeicherten Referenzauflösung
angewendet; die offizielle Positionsinterpolation übernimmt die Anpassung.
