"""Model definitions.

Three models, all with a SINGLE head of 6 outputs (one per kept class) from the start:

  quantum   frozen ResNet-18 features -> Linear(512->8) -> variational quantum circuit (8 qubits)
            -> 8 expectation values -> Linear(8->6) -> class scores
  matched   frozen ResNet-18 features -> classical head with about the same number of trainable
            parameters as the quantum head (for a fair comparison)
  resnet    ResNet-18 fine-tuned end to end on the images (the classical deep classifier)
"""
import math

import pennylane as qml
import torch
import torch.nn as nn
from torchvision import models

N_QUBITS = 8
N_CLASSES = 6
FEATURE_DIM = 512


# ---------------------------------------------------------------------------
# Hybrid quantum-classical head
# ---------------------------------------------------------------------------
class QuantumHead(nn.Module):
    """How six classes are read out from eight qubits ("dressed" quantum circuit, Mari et al. 2020).

    1. Compression (classical): Linear(512 -> 8) maps the ResNet-18 feature vector to one number
       per qubit.
    2. Encoding: each number is squashed with angle_scale * tanh(.) (default pi/2, so angles lie in
       (-pi/2, pi/2)) and loaded into its qubit as an RY rotation with qml.AngleEmbedding, so qubit
       k holds feature k. Keeping the angles inside half a period makes the map from input to
       quantum state one-to-one; with a full (-pi, pi) range, very different inputs can land on
       almost the same state, which in our first runs made the head fail to learn.
    3. Ansatz: qml.StronglyEntanglingLayers with `n_layers` layers. Each layer applies a general
       single-qubit rotation Rot(phi, theta, omega) to every qubit (3 trainable angles per qubit)
       followed by a ring of CNOTs, so information from all 8 inputs is mixed across all qubits.
       Trainable quantum parameters: n_layers * 8 * 3.
       With reupload=True the encoding is repeated before every layer (data re-uploading), which
       makes the circuit more expressive without adding any trainable parameters.
    4. Measurement: the expectation value <Z> of the Pauli-Z operator is measured on every qubit,
       giving 8 numbers in [-1, 1].
    5. Readout to six classes:
       readout="linear" (default): a classical Linear(8 -> 6) layer turns the 8 expectation values
         into 6 class scores (54 trainable parameters). Every class can draw on every qubit.
       readout="qubit": only qubits 0 to 5 are measured, one per class, and
         logits_c = scale * <Z_c> with one trainable scale (initialised to 5). This was our first
         design; it trained poorly (balanced accuracy close to chance), so it is kept only for the
         comparison in the report.
       The predicted class is the argmax over the six scores.

    With shots=None the expectation values are exact (statevector simulation, trained by
    backpropagation). With a finite number of shots see `shot_mode` below.
    """

    def __init__(self, n_layers: int = 3, shots: int | None = None, shot_mode: str = "sampled",
                 reupload: bool = False, readout: str = "linear", angle_scale: float = math.pi / 2):
        super().__init__()
        self.n_layers = n_layers
        self.reupload = reupload
        self.readout = readout
        self.angle_scale = angle_scale
        self.shots = shots
        self.shot_mode = shot_mode
        self.compress = nn.Linear(FEATURE_DIM, N_QUBITS)
        n_measured = N_QUBITS if readout == "linear" else N_CLASSES

        # shot_mode "device": a true finite-shot simulator, gradients by the parameter-shift rule.
        #   Faithful to hardware but slow.
        # shot_mode "sampled": exact simulation, then each <Z> is replaced by a finite-shot
        #   estimate drawn from its exact binomial distribution (shots measurements of +1/-1).
        #   Gradients pass straight through the sampling step. Much faster, same forward noise.
        use_device_shots = shots is not None and shot_mode == "device"
        dev = qml.device("default.qubit", wires=N_QUBITS, shots=shots if use_device_shots else None)
        diff = "parameter-shift" if use_device_shots else "backprop"

        @qml.qnode(dev, interface="torch", diff_method=diff)
        def circuit(inputs, weights):
            if reupload:
                for layer in range(n_layers):
                    qml.AngleEmbedding(inputs, wires=range(N_QUBITS), rotation="Y")
                    qml.StronglyEntanglingLayers(weights[layer:layer + 1], wires=range(N_QUBITS))
            else:
                qml.AngleEmbedding(inputs, wires=range(N_QUBITS), rotation="Y")
                qml.StronglyEntanglingLayers(weights, wires=range(N_QUBITS))
            return [qml.expval(qml.PauliZ(w)) for w in range(n_measured)]

        weight_shapes = {"weights": qml.StronglyEntanglingLayers.shape(n_layers=n_layers, n_wires=N_QUBITS)}
        self.vqc = qml.qnn.TorchLayer(circuit, weight_shapes)
        if readout == "linear":
            self.out = nn.Linear(N_QUBITS, N_CLASSES)
        else:
            self.scale = nn.Parameter(torch.tensor(5.0))

    def expvals(self, x: torch.Tensor) -> torch.Tensor:
        angles = self.angle_scale * torch.tanh(self.compress(x))
        if self.shots is not None and self.shot_mode == "device":
            # The parameter-shift rule cannot differentiate batched (broadcast) circuits with
            # respect to their inputs, so samples are run one at a time. This is slow.
            z = torch.stack([self._as_tensor(self.vqc(a)) for a in angles])
        else:
            z = self._as_tensor(self.vqc(angles))
        z = z.float()
        if self.shots is not None and self.shot_mode == "sampled":
            # P(measure +1) = (1 + <Z>) / 2. Draw `shots` measurements and average them.
            p = ((1 + z) / 2).clamp(0, 1).detach()
            k = torch.distributions.Binomial(total_count=self.shots, probs=p).sample()
            z_hat = 2 * k / self.shots - 1
            z = z + (z_hat - z).detach()  # forward: sampled value, backward: exact gradient
        return z

    @staticmethod
    def _as_tensor(z):
        return torch.stack(list(z), dim=-1) if isinstance(z, (list, tuple)) else z

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.expvals(x)
        return self.out(z) if self.readout == "linear" else self.scale * z

    def param_groups(self) -> dict:
        """Named parameter groups used to report drift and gradient norms separately."""
        groups = {"vqc": [self.vqc.weights], "compress": list(self.compress.parameters())}
        if self.readout == "linear":
            groups["readout"] = list(self.out.parameters())
        else:
            groups["scale"] = [self.scale]
        return groups


# ---------------------------------------------------------------------------
# Classical head matched in trainable parameters
# ---------------------------------------------------------------------------
class MatchedClassicalHead(nn.Module):
    """Same compression and squashing as the quantum head, then a small classical layer.

    Linear(512 -> 8) -> (pi/2) * tanh -> Linear(8 -> hidden) -> tanh -> Linear(hidden -> 6)
    `hidden` is chosen so the total trainable parameters match the quantum head as closely as
    possible (see match_hidden).
    """

    def __init__(self, hidden: int, angle_scale: float = math.pi / 2):
        super().__init__()
        self.angle_scale = angle_scale
        self.compress = nn.Linear(FEATURE_DIM, N_QUBITS)
        self.body = nn.Sequential(nn.Linear(N_QUBITS, hidden), nn.Tanh(), nn.Linear(hidden, N_CLASSES))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(self.angle_scale * torch.tanh(self.compress(x)))

    def param_groups(self) -> dict:
        return {"body": list(self.body.parameters()), "compress": list(self.compress.parameters())}


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def match_hidden(target: int) -> int:
    """Hidden width whose MatchedClassicalHead parameter count is closest to `target`."""
    return min(range(1, 64), key=lambda h: abs(count_params(MatchedClassicalHead(h)) - target))


# ---------------------------------------------------------------------------
# Classical deep classifier, fine-tuned end to end
# ---------------------------------------------------------------------------
class ResNetClassifier(nn.Module):
    """ImageNet-pretrained ResNet-18, all layers trainable, with a 6-output linear head."""

    def __init__(self, pretrained: bool = True):
        super().__init__()
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.net = models.resnet18(weights=weights)
        self.net.fc = nn.Linear(self.net.fc.in_features, N_CLASSES)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def param_groups(self) -> dict:
        head = list(self.net.fc.parameters())
        head_ids = {id(p) for p in head}
        return {"head": head, "backbone": [p for p in self.net.parameters() if id(p) not in head_ids]}


def build_model(kind: str, n_layers: int = 3, shots=None, shot_mode="sampled", pretrained=True,
                reupload: bool = False, readout: str = "linear", angle_scale: float = math.pi / 2):
    if kind == "quantum":
        return QuantumHead(n_layers=n_layers, shots=shots, shot_mode=shot_mode, reupload=reupload,
                           readout=readout, angle_scale=angle_scale)
    if kind == "matched":
        target = count_params(QuantumHead(n_layers=n_layers, readout=readout))
        return MatchedClassicalHead(hidden=match_hidden(target), angle_scale=angle_scale)
    if kind == "resnet":
        return ResNetClassifier(pretrained=pretrained)
    raise ValueError(f"Unknown model kind: {kind}")
