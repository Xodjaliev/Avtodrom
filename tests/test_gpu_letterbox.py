"""The GPU-side letterbox must give YOLO exactly the pixels ultralytics'
own CPU letterbox would (prescaled 2560x1440 -> 960x540 -> 960x544)."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")


@pytest.mark.parametrize("h,w", [(540, 960), (544, 960), (360, 640)])
def test_same_pixels_as_ultralytics_letterbox(h, w):
    from ultralytics.data.augment import LetterBox
    from processor import gpu_letterbox
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    H, W = int(np.ceil(h / 32) * 32), int(np.ceil(w / 32) * 32)
    ref = LetterBox((H, W), auto=False, stride=32)(image=img)          # BGR, padded
    ref = torch.from_numpy(ref[..., ::-1].copy()).permute(2, 0, 1)[None].float() / 255
    got, top, left = gpu_letterbox(img, "cpu", half=False)
    assert got.shape == ref.shape == (1, 3, H, W)
    assert torch.equal(got, ref)
    assert top == round((H - h) / 2 - 0.1) and left == round((W - w) / 2 - 0.1)


def test_only_used_when_ultralytics_would_not_resize():
    from processor import gpu_letterbox_fits
    assert gpu_letterbox_fits((540, 960), [544, 960])
    assert gpu_letterbox_fits((540, 960), 960)
    assert not gpu_letterbox_fits((531, 947), [544, 960])   # would be scaled up
    assert not gpu_letterbox_fits((540, 960), 640)


def test_boxes_are_mapped_back_to_the_full_frame(monkeypatch):
    """A box YOLO returns in padded 960x544 space lands where it is in 2560x1440."""
    import processor

    class _Boxes:
        def __init__(self):
            self.xyxy = torch.tensor([[100.0, 102.0, 200.0, 202.0]])
            self.conf = torch.tensor([0.9]); self.cls = torch.tensor([2.0]); self.id = torch.tensor([7.0])

    class _R:
        boxes = _Boxes()

    class _Model:
        def track(self, src, **kw):
            assert isinstance(src, torch.Tensor) and tuple(src.shape) == (1, 3, 544, 960)
            return [_R()]

    monkeypatch.setattr(processor, "YOLO_GPU_PREPROCESS", True)
    monkeypatch.setattr(processor, "gpu_letterbox",
                        lambda img, device, half: (torch.zeros(1, 3, 544, 960), 2, 0))
    small = np.zeros((540, 960, 3), np.uint8)
    dets = processor.detect_and_track_with_yolo(
        np.zeros((1440, 2560, 3), np.uint8), _Model(), device="cuda:0", imgsz=[544, 960],
        yolo_frame=small, yolo_scale=0.375)
    assert dets[0]["track_id"] == 7
    assert np.allclose(dets[0]["bbox"], [100 / 0.375, 100 / 0.375, 200 / 0.375, 200 / 0.375])
