import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
from onnx import TensorProto, helper

from swa.classifier import EyeStateClassifier


def tiny_model(path):
    """A fake 'network': logit = mean of all pixels. Enough to test the wrapper."""
    node = helper.make_node("ReduceMean", ["input"], ["logit"], axes=[1, 2, 3], keepdims=0)
    graph = helper.make_graph(
        [node], "tiny",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, ["batch", 3, 64, 64])],
        [helper.make_tensor_value_info("logit", TensorProto.FLOAT, ["batch"])])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.save(model, str(path))


def test_classifier_wrapper(tmp_path):
    tiny_model(tmp_path / "m.onnx")
    clf = EyeStateClassifier(tmp_path / "m.onnx")
    crops = [np.full((40, 50), 200, np.uint8), np.full((30, 30), 20, np.uint8)]
    probs = clf.predict_open(crops)
    assert probs.shape == (2,) and ((0 <= probs) & (probs <= 1)).all()
    assert clf.predict_open([]).shape == (0,)


def test_missing_model_gives_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="eye_state.onnx"):
        EyeStateClassifier(tmp_path / "nope.onnx")
