from thermal_gait.utils import BlockedExperiment


def build_model(cfg, classes, clip_length, load_pretrained=True):
    name = cfg["name"]
    if name in {"mean_image", "static_frame"}:
        from .temporal import ImageBaseline
        return ImageBaseline(static=name == "static_frame")
    if name in {"resnet_gru", "resnet_lstm", "resnet_transformer", "resnet_xlstm"}:
        from .temporal import TemporalModel
        return TemporalModel(cfg, classes, clip_length, load_pretrained)
    if name in {"videomae", "dinov2", "vivit"}:
        from .pretrained import PretrainedModel
        return PretrainedModel(cfg, classes, clip_length, load_pretrained)
    if name in {"gaitbase", "deepgaitv2", "gaitpart", "gaitgl"}:
        from .opengait import OpenGaitModel
        return OpenGaitModel(cfg, classes, load_pretrained)
    if name in {"foundationgait", "biggergait"}:
        from .transfer import GaitTransferModel
        return GaitTransferModel(cfg, classes, load_pretrained)
    if name in {"stgcn", "skeletongaitpp"}:
        raise BlockedExperiment(cfg.get("blocker", f"{name}: required inputs/checkpoints are not yet verified"))
    raise ValueError(f"Unknown model {name}")
