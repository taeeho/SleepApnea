import coremltools as ct
import numpy as np
import pytest
import soundfile as sf
import torch
import torchaudio

SAMPLE_RATE = 16_000


class TinyCNN(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(1, 4, 3, padding=1)
        self.head = torch.nn.Linear(4, 2)

    def forward(self, x):
        return self.head(torch.relu(self.conv(x)).mean(dim=(2, 3)))


@pytest.mark.parametrize("convert_to", ["mlprogram", "neuralnetwork"])
def test_coreml_prediction_matches_pytorch(convert_to):
    torch.manual_seed(0)
    model = TinyCNN().eval()
    x = torch.rand(1, 1, 64, 32)
    expected = model(x).detach().numpy()

    mlmodel = ct.convert(
        torch.jit.trace(model, x),
        inputs=[ct.TensorType(name="x", shape=x.shape)],
        outputs=None,
        convert_to=convert_to,
    )
    actual = next(iter(mlmodel.predict({"x": x.numpy()}).values()))

    np.testing.assert_allclose(actual, expected, atol=1e-2)


def test_torchaudio_reads_wav(tmp_path):
    path = tmp_path / "tone.wav"
    tone = 0.5 * np.sin(2 * np.pi * 440 * np.arange(SAMPLE_RATE) / SAMPLE_RATE)
    sf.write(path, tone, SAMPLE_RATE)

    waveform, rate = torchaudio.load(path)

    assert rate == SAMPLE_RATE
    assert waveform.shape == (1, SAMPLE_RATE)
    np.testing.assert_allclose(waveform[0].numpy(), tone, atol=1e-4)
