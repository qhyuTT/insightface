from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from person_search.config import Settings
from person_search.confirmation import FaceMatchPolicy
from person_search.domain import (
    EmbeddingContract,
    FaceObservation,
    SourceConfig,
    SourceType,
    Target,
    TargetView,
)
from person_search.service import SearchSession


def _make_session() -> SearchSession:
    settings = Settings(
        auth_enabled=False,
        observation_emit_similarity_threshold=0.5,
        observation_emit_interval_seconds=0.5,
    )
    contract = EmbeddingContract(
        schema_version="1",
        model_name="test",
        model_sha256="0" * 64,
        embedding_dimension=2,
        input_size=(112, 112),
        flip_tta=False,
    )
    target = Target(
        target_id="target-1",
        name="旅客甲",
        embedding=np.array([1.0, 0.0], dtype=np.float32),
        view=TargetView(
            target_id="target-1",
            name="旅客甲",
            face_width=120,
            face_height=120,
            detection_score=0.95,
            quality_score=0.9,
            model="test",
        ),
        embedding_contract=contract,
    )
    face_backend = SimpleNamespace(model_name="test", embedding_contract=contract)
    return SearchSession(
        search_id="search-obs-1",
        target=target,
        targets=[target],
        source=SourceConfig(type=SourceType.FILE, uri="dummy.mp4"),
        settings=settings,
        person_detector=None,
        face_backend=face_backend,
        on_finished=lambda _: None,
    )


def _make_face(score: float = 0.9) -> FaceObservation:
    return FaceObservation(
        bbox=np.array([0.0, 0.0, 100.0, 100.0], dtype=np.float32),
        detection_score=score,
        quality=0.82,
        embedding=np.array([0.52, 0.85], dtype=np.float32),
        accepted=True,
        rejection_reasons=[],
    )


def test_emit_similarity_observations_filters_threshold_and_throttles() -> None:
    session = _make_session()
    face = _make_face()
    policy = FaceMatchPolicy(
        threshold=0.55,
        evidence_required=3,
        evidence_window_seconds=2.0,
        tier="normal",
    )

    # <= 0.5 must not emit
    session._emit_similarity_observations(
        [face],
        now=1.0,
        ranked_matches_by_face={id(face): [("target-1", 0.50)]},
        association_by_face={0: 11},
        policies_by_face={0: policy},
    )
    assert session.events.after(0, timeout=0) == []

    # > 0.5 but < policy.threshold emits with below_threshold reason
    session._emit_similarity_observations(
        [face],
        now=1.1,
        ranked_matches_by_face={id(face): [("target-1", 0.5234)]},
        association_by_face={0: 11},
        policies_by_face={0: policy},
    )
    events = session.events.after(0, timeout=0)
    assert len(events) == 1
    assert events[0]["type"] == "similarity_observation"
    assert events[0]["data"]["similarity"] == 0.5234
    assert events[0]["data"]["tier"] == "normal"
    assert events[0]["data"]["track_id"] == 11
    assert events[0]["data"]["rejection_reason"] == "below_threshold(0.55)"

    # Within 0.5s throttle window, same track does not emit again
    session._emit_similarity_observations(
        [face],
        now=1.4,
        ranked_matches_by_face={id(face): [("target-1", 0.54)]},
        association_by_face={0: 11},
        policies_by_face={0: policy},
    )
    assert len(session.events.after(0, timeout=0)) == 1

    # After 0.5s interval, emits again
    session._emit_similarity_observations(
        [face],
        now=1.7,
        ranked_matches_by_face={id(face): [("target-1", 0.61)]},
        association_by_face={0: 11},
        policies_by_face={0: policy},
    )
    events = session.events.after(0, timeout=0)
    assert len(events) == 2
    assert events[1]["data"]["similarity"] == 0.61
    assert events[1]["data"]["rejection_reason"] is None
