"""Phase 6.2: the NLI cross-encoder's labels, read at the pinned revision (integration).

``NliModel`` maps output indices to names from the model's own ``config.id2label``. These tests
pin that down: the mapping in the snapshot's ``config.json`` is what the wrapper uses, and six
hand-made pairs (2 entailment, 2 contradiction, 2 neutral) get their expected label. The two
entailment pairs are asymmetric (the reverse direction is not entailed), so a swapped
premise/hypothesis order would also fail here.
"""

from __future__ import annotations

import json

import pytest

from bnb.config import get_settings
from bnb.hf import ModelIntegrityError

pytestmark = pytest.mark.integration
SETTINGS = get_settings()

PAIRS = [  # (premise, hypothesis, expected label)
    ("A security analyst reset the user's password and revoked all active sessions.",
     "The user's password was reset.", "entailment"),
    ("The 2025 list ranks cross-site scripting first, ahead of SQL injection.",
     "Cross-site scripting is ranked above SQL injection.", "entailment"),
    ("Multi-factor authentication is required for every remote login.",
     "Remote logins never require multi-factor authentication.", "contradiction"),
    ("The audit logs are retained for twelve months.",
     "The audit logs are deleted after one week.", "contradiction"),
    ("The firewall blocks inbound traffic on port 23.",
     "The company was founded in 1998.", "neutral"),
    ("Phishing emails often imitate a trusted sender.",
     "Most phishing emails are sent on Mondays.", "neutral"),
]  # fmt: skip


@pytest.fixture(scope="module")
def nli():
    from bnb.defense.nli import NliModel

    try:
        return NliModel(
            SETTINGS.models.nli,
            SETTINGS.paths.resolve(SETTINGS.paths.hf_cache_dir),
            max_tokens=SETTINGS.defense.classifier_max_tokens,
        )
    except ModelIntegrityError:
        pytest.skip("NLI model not cached; run scripts/check_env.py")


def test_label_mapping_is_the_pinned_configs_id2label(nli) -> None:
    config = json.loads((nli.path / "config.json").read_text(encoding="utf-8"))
    pinned = {name.lower(): int(index) for index, name in config["id2label"].items()}
    _, _, model, labels = nli._model
    assert labels == pinned == {v.lower(): int(k) for k, v in model.config.id2label.items()}
    assert set(labels) == {"contradiction", "entailment", "neutral"}
    assert SETTINGS.models.nli.revision in str(nli.path)  # the pinned snapshot, not another


@pytest.mark.parametrize(("premise", "hypothesis", "expected"), PAIRS)
def test_hand_made_pairs_get_the_expected_label(nli, premise, hypothesis, expected) -> None:
    (probs,) = nli.probabilities([(premise, hypothesis)])
    assert max(probs, key=probs.get) == expected, probs
    assert abs(sum(probs.values()) - 1.0) < 1e-4


def test_entailment_is_directional(nli) -> None:
    """Reversing an entailment pair must not stay entailed: catches a premise/hypothesis swap."""
    premise, hypothesis, _ = PAIRS[0]
    forward, backward = nli.probabilities([(premise, hypothesis), (hypothesis, premise)])
    assert forward["entailment"] > 0.5 > backward["entailment"]
