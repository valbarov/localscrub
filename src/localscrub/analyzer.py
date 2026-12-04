"""Stage-1 orchestration: run recognizers, resolve overlaps, decide escalation.

This module is the seam between the cascade's stages. Everything stage 2
needs — the spans it must adjudicate and why — arrives as ``Escalation``
records on the ``ScrubResult``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

from localscrub.config import ScrubConfig
from localscrub.entities import Entity, Stage
from localscrub.recognizers import Recognizer, default_recognizers
from localscrub.redact import apply_redactions


@dataclass(frozen=True, slots=True)
class Escalation:
    """A span stage 1 could not settle, handed to stage 2 (or a human).

    ``reason`` is ``"low_confidence"`` (single candidate in the escalation
    band) or ``"ambiguous_type"`` (two detections of different types competed
    for the span; ``candidates`` holds them best-first).
    """

    start: int
    end: int
    text: str
    reason: str
    candidates: tuple[Entity, ...]


@dataclass(frozen=True, slots=True)
class ScrubResult:
    """Everything the pipeline produced for one document."""

    text: str
    redacted: str
    entities: tuple[Entity, ...]
    escalations: tuple[Escalation, ...]
    placeholders: dict[int, str] = field(default_factory=dict)

    @property
    def escalated(self) -> bool:
        """Document-level flag: does anything here need stage 2?"""
        return bool(self.escalations)


class Analyzer:
    """Runs recognizers over text and applies thresholding + overlap rules."""

    def __init__(
        self,
        recognizers: Sequence[Recognizer] | None = None,
        config: ScrubConfig | None = None,
    ) -> None:
        self.recognizers = tuple(recognizers) if recognizers is not None else default_recognizers()
        self.config = config or ScrubConfig()

    def analyze(self, text: str) -> ScrubResult:
        """Detect, resolve overlaps, threshold, and redact ``text``.

        Candidates are taken best-first. One that overlaps an accepted span
        loses the label (or is escalated as ``ambiguous_type`` on a close
        call), but if it would be redacted on its own — at or above
        ``accept_threshold``, or in the escalation band with
        ``redact_escalated`` — the characters it covers beyond the accepted
        span(s) are kept: the spans merge into one entity over the union,
        typed by the candidate if it contains them all, else by the winner.
        """
        config = self.config
        candidates = [
            entity
            for recognizer in self.recognizers
            for entity in recognizer.analyze(text)
            if entity.confidence >= config.floor_threshold
        ]
        # Highest confidence first; longer span breaks ties (prefer the more
        # complete match); position for determinism.
        candidates.sort(key=lambda e: (-e.confidence, e.start - e.end, e.start))

        # Each accepted entry is (entity, the candidates merged into it). The
        # list stays in rank order: a merged entry takes its best member's slot.
        accepted: list[tuple[Entity, list[Entity]]] = []
        escalations: list[Escalation] = []
        for candidate in candidates:
            hits = [
                i
                for i, (a, _) in enumerate(accepted)
                if a.start < candidate.end and candidate.start < a.end
            ]
            if not hits:
                accepted.append((candidate, [candidate]))
                continue
            winner = accepted[hits[0]][0]
            if (
                candidate.type != winner.type
                and winner.confidence - candidate.confidence <= config.ambiguity_margin
            ):
                escalations.append(
                    Escalation(
                        start=candidate.start,
                        end=candidate.end,
                        text=candidate.text,
                        reason="ambiguous_type",
                        candidates=(winner, candidate),
                    )
                )
            # The loser loses the label, not its coverage: characters it covers
            # beyond the winner(s) would leak if it were dropped whole. Only a
            # candidate that would be redacted on its own may extend a span.
            if candidate.confidence < config.accept_threshold and not config.redact_escalated:
                continue
            group = [accepted[i][0] for i in hits]
            inside = sum(
                min(candidate.end, a.end) - max(candidate.start, a.start) for a in group
            )
            if inside == candidate.end - candidate.start:
                continue  # nothing the winner(s) do not already cover
            start = min(candidate.start, *(a.start for a in group))
            end = max(candidate.end, *(a.end for a in group))
            # A candidate that contains every winner names the identifier as
            # a whole (the URL around an email, the full name around a
            # surname) and labels the union; on a partial overlap the
            # higher-ranked winner keeps its type.
            contains_all = (start, end) == (candidate.start, candidate.end)
            etype = candidate.type if contains_all else winner.type
            merged = Entity(etype, start, end, text[start:end], winner.confidence, winner.stage)
            parts = [p for i in hits for p in accepted[i][1]] + [candidate]
            accepted[hits[0]] = (merged, parts)
            for i in reversed(hits[1:]):
                del accepted[i]

        final = [e for e, _ in accepted if e.confidence >= config.accept_threshold]
        low_band = [e for e, _ in accepted if e.confidence < config.accept_threshold]
        # A final union may hold escalation-band parts (only with
        # redact_escalated); they stay escalated so the weaker evidence that
        # widened the span is still reviewed, unless already flagged.
        flagged = {(e.start, e.end) for e in escalations}
        band_parts: list[Entity] = []
        for entity, parts in accepted:
            if entity.confidence < config.accept_threshold:
                continue
            for p in parts:
                if p.confidence < config.accept_threshold and (p.start, p.end) not in flagged:
                    flagged.add((p.start, p.end))
                    band_parts.append(p)
        escalations.extend(
            Escalation(
                start=e.start, end=e.end, text=e.text, reason="low_confidence", candidates=(e,)
            )
            for e in [*low_band, *band_parts]
        )

        to_redact = final + low_band if config.redact_escalated else final
        to_redact.sort(key=lambda e: e.start)
        redacted, placeholders = apply_redactions(
            text, to_redact, numbered=config.numbered_placeholders
        )
        escalations.sort(key=lambda e: e.start)
        return ScrubResult(
            text=text,
            redacted=redacted,
            entities=tuple(to_redact),
            escalations=tuple(escalations),
            placeholders=placeholders,
        )


class Stage2(Protocol):
    """Anything that can extract context-dependent PHI from a document."""

    def extract(self, text: str, escalations: Sequence[Escalation]) -> Sequence[Entity]: ...


def apply_stage2(
    result: ScrubResult, stage2: Stage2, config: ScrubConfig | None = None
) -> ScrubResult:
    """Merge a stage-2 pass into a stage-1 result (additive, fail-closed).

    Coverage only grows: every character a stage-2 span covers ends up
    redacted, and nothing already redacted is unredacted (ADR 0002).

    - A span that touches no entity is added as is.
    - A span already covered by the entities it overlaps adds nothing and
      is dropped: on the shared characters stage 1 wins, because rules are
      better calibrated where rules apply.
    - A span that strictly contains every entity it touches supersedes them
      ("retired from the fire department" over a bare "department"): stage 1
      saw only a fragment, and the stage-2 type labels the whole.
    - Any other overlap (partial, or bridging several entities) merges into
      one entity over the union span, keeping the type, confidence and stage
      of the best stage-1 entity it touches ("555-0142 ext 22" over a bare
      "555-0142" stays a PHONE), so the extra characters do not leak.

    Escalations the model confirmed (any extraction overlaps them) are
    resolved; the rest stay escalated: stage-2 silence never unredacts
    anything.
    """
    cfg = config if config is not None else ScrubConfig()
    extracted = tuple(stage2.extract(result.text, result.escalations))
    if not extracted:
        return result

    entities = list(result.entities)
    for e in extracted:
        hits = [a for a in entities if e.start < a.end and a.start < e.end]
        if not hits:
            entities.append(e)
            continue
        inside = sum(min(e.end, a.end) - max(e.start, a.start) for a in hits)
        if inside == e.end - e.start:
            continue
        start = min(e.start, *(a.start for a in hits))
        end = max(e.end, *(a.end for a in hits))
        if (start, end) == (e.start, e.end):
            merged = e
        else:
            best = min(hits, key=lambda a: (a.stage is not Stage.RULES, -a.confidence, a.start))
            merged = Entity(
                best.type, start, end, result.text[start:end], best.confidence, best.stage
            )
        hit_ids = {id(a) for a in hits}
        entities = [a for a in entities if id(a) not in hit_ids] + [merged]
    entities.sort(key=lambda e: e.start)
    remaining = tuple(
        esc
        for esc in result.escalations
        if not any(esc.start < e.end and e.start < esc.end for e in extracted)
    )
    redacted, placeholders = apply_redactions(
        result.text, entities, numbered=cfg.numbered_placeholders
    )
    return ScrubResult(
        text=result.text,
        redacted=redacted,
        entities=tuple(entities),
        escalations=remaining,
        placeholders=placeholders,
    )


def scrub(
    text: str,
    config: ScrubConfig | None = None,
    stage2: Stage2 | None = None,
    recognizers: Sequence[Recognizer] | None = None,
) -> ScrubResult:
    """Scrub ``text`` (default recognizer set unless given), optionally cascading."""
    result = Analyzer(recognizers=recognizers, config=config).analyze(text)
    if stage2 is not None:
        result = apply_stage2(result, stage2, config)
    return result
