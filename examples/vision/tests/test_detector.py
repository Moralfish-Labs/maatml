"""CenterNet training targets and spatial head regression checks."""

import pytest


def test_fractional_center_has_positive_gradient_target_and_roundtrips() -> None:
    pytest.importorskip("numpy")
    from vision_plugin.dataset import encode_targets
    from vision_plugin.decode import decode_detections
    from vision_plugin.model import MultitaskConfig

    cfg = MultitaskConfig()
    box = [0.12, 0.11, 0.26, 0.24]
    targets = encode_targets({"detections": [{"box": box, "label": "square"}]}, cfg)
    heatmaps = targets["heatmaps"]
    assert (heatmaps == 1).sum() == 1
    assert heatmaps[1, 3, 3] == targets["center_mask"][0, 3, 3] == 1
    detections = decode_detections(heatmaps, targets["sizes"], targets["offsets"], cfg.shape_labels)
    assert len(detections) == 1
    assert detections[0]["box"] == pytest.approx(box)
    assert detections[0]["label"] == "square"


@pytest.mark.parametrize("backbone", ["mobilenet_v3_large", "mobilenet_v3_small"])
def test_local_detector_matches_training_grid(backbone: str) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from vision_plugin.model import MultitaskConfig, MultitaskNet

    cfg = MultitaskConfig(image_size=96, backbone=backbone, pretrained=False)
    assert MultitaskConfig.from_dict(cfg.to_dict()).local_detector
    assert not MultitaskConfig.from_dict({"backbone": backbone}).local_detector
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(42)
        net = MultitaskNet.build(cfg).eval()
        outputs = net(torch.zeros((1, 3, 96, 96)))
    for key in ("heatmaps", "offsets", "sizes"):
        assert outputs[key].shape[-2:] == (cfg.heatmap_size, cfg.heatmap_size)
