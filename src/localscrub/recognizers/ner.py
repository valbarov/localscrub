"""Pretrained clinical NER recognizer — the optional ``[ner]`` extra.

Backed by a token-classification model fine-tuned for de-identification
(default: ``obi/deid_roberta_i2b2``, trained on the i2b2 2014 corpus), so
stage 1 gains the categories rules cannot see. CPU inference, milliseconds
per note. Install with ``pip install localscrub[ner]``.

Only labels the regex layer cannot cover are mapped — person, facility,
and employer names, and sub-state geography. Dates, phones, emails, and
IDs stay with the regex recognizers, whose boundaries and calibration are
already exact; emitting them here would only add boundary noise. Facility
and employer names map to NAME: Safe Harbor category (A) covers names of
relatives and employers, not just the patient's.

Adjacent same-type spans separated by short punctuation are merged
("4050 Mossbank Blvd" + "Cedar Vale" + "OH" + "44120" becomes one span):
a partially redacted address is still a leak, so span *completeness* is
the point of this recognizer. A period joins two NAME spans only when the
left one ends in a single capital letter ("Marcus T." + "Whitfield"):
elsewhere a period is a sentence boundary, and names on either side of it
are different people's.

The tokenizer glues a newline plus the next line's first word onto a
group's last token ("Whitfield\nMRN:"), so a group's spillover onto later
lines is usually boundary bleed, not detection. But it is not *always*
bleed — a real name can start the next line — so spillover segments are
re-checked: the pipeline runs once more on the spillover's own line, and
the segment survives only if the model still labels it without the
cross-line context that produced the bleed.

The same glue costs a line its first word: the pipeline counts a word after
a line break as the tail of the previous line's last word, so "Tamsin
Underhill" at a line start comes back as "Underhill" even when the model
labeled both words. Such a line is run once more on its own; if the model
does not label the first word there (a lone line is little context), the
word is looked up in the model's own per-token labels for the note (one more
model call, only for a window that has such a line).

Two inference backends run the same model. ``torch`` (the default) is the
stock transformers pipeline. ``onnx`` runs an int8-quantized ONNX export
through onnxruntime (the ``[ner-onnx]`` extra): on the MTSamples benchmark
it is ~3x faster and uses half the RAM with identical scores. The export is
built once on first use, locally from the cached weights, and cached under
``~/.cache/localscrub/onnx`` in a folder named after the model and the
commit it was built from (override the root with ``LOCALSCRUB_CACHE``);
pass a directory as ``model`` to use an export you built yourself.

Any Hugging Face token-classification checkpoint with a known label set can
stand in for the default via ``model=``: the i2b2 labels of the default, or
the Nemotron-PII labels of the ``OpenMed/OpenMed-PII-*`` family (Apache-2.0;
the 44M Small model matches the default's recall on the MTSamples benchmark
with better name precision, at a third of the cost).

Where the weights come from, and when the network is used:

- The default model and the OpenMed 44M Small model are pinned to a Hub
  commit (``PINNED_REVISIONS``), so a changed upload cannot change what is
  redacted. Any other Hub id loads ``revision=`` if given; without one it is
  whatever the repo's ``main`` branch holds when it is first downloaded.
- Loading is local first: a model already in the Hugging Face cache loads
  from its snapshot folder with no network access at all (no update checks,
  no metadata calls). Only a model missing from the cache is downloaded,
  once, with a notice on stderr; Hub telemetry is off for that download.
- ``offline=True`` (or ``HF_HUB_OFFLINE=1``) makes a missing model a
  :class:`ModelNotCachedError` instead of a download.
"""

from __future__ import annotations

import importlib.util
import os
import re
import shutil
import sys
import tempfile
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from enum import StrEnum
from pathlib import Path
from typing import Any, ClassVar, Protocol

from localscrub.entities import Entity, EntityType, Stage

DEFAULT_NER_MODEL = "obi/deid_roberta_i2b2"
#: the Hub commit of DEFAULT_NER_MODEL that localscrub loads
DEFAULT_NER_REVISION = "78f2152eb93ddd817290ce8dbe46f1a6685e09fc"
#: the documented alternative (``--ner-model``) and its pinned commit
OPENMED_NER_MODEL = "OpenMed/OpenMed-PII-SuperClinical-Small-44M-v1"
OPENMED_NER_REVISION = "a2360d3f42526fc660ac3b2b2301e1c2d94eba61"

#: Hub id -> the commit loaded when no revision is given. Any other id
#: without a revision follows the repo's ``main`` branch at download time.
PINNED_REVISIONS: dict[str, str] = {
    DEFAULT_NER_MODEL: DEFAULT_NER_REVISION,
    OPENMED_NER_MODEL: OPENMED_NER_REVISION,
}

_COMMIT_HASH = re.compile(r"^[0-9a-f]{40}$")
_TRUE_VALUES = {"1", "ON", "YES", "TRUE"}
_DEFAULT_ENDPOINT = "https://huggingface.co"


class NerBackend(StrEnum):
    """How the token classifier is run."""

    TORCH = "torch"
    ONNX = "onnx"


#: model label -> our taxonomy; unlisted labels are ignored on purpose.
#: i2b2-style labels, as emitted by ``obi/deid_roberta_i2b2``
I2B2_LABEL_MAP: dict[str, EntityType] = {
    "PATIENT": EntityType.NAME,
    "STAFF": EntityType.NAME,
    "HOSP": EntityType.NAME,  # facility names are Safe Harbor (A) names
    "PATORG": EntityType.NAME,  # so are employer names
    "LOC": EntityType.GEO_SUBDIVISION,
}

#: Nemotron-PII labels, as emitted by the ``OpenMed/OpenMed-PII-*`` models. The
#: model also tags dates, phones, IDs, ages, genders and more; all of that is
#: dropped here — regex owns the structured types, and the rest is not Safe
#: Harbor PHI. ``state`` *is* mapped although a bare state is not PHI: the
#: model tags "NM" inside "Quarry Bend, NM 61853" as a separate state span,
#: and without it the merged address would have a hole in the middle.
OPENMED_LABEL_MAP: dict[str, EntityType] = {
    "first_name": EntityType.NAME,
    "last_name": EntityType.NAME,
    "company_name": EntityType.NAME,  # employer
    "street_address": EntityType.GEO_SUBDIVISION,
    "city": EntityType.GEO_SUBDIVISION,
    "county": EntityType.GEO_SUBDIVISION,
    "state": EntityType.GEO_SUBDIVISION,
    "postcode": EntityType.GEO_SUBDIVISION,
}

_LABEL_MAPS = (I2B2_LABEL_MAP, OPENMED_LABEL_MAP)


def label_map_for(labels: Iterable[str]) -> dict[str, EntityType]:
    """The label map matching a model's label set (``B-``/``I-`` prefixes tolerated).

    Raises ``ValueError`` for a label set no map covers: silently mapping
    nothing would make the recognizer a no-op, which is the one failure a
    de-identifier must never have.
    """
    names = {label[2:] if label[:2] in ("B-", "I-") else label for label in labels}
    for candidate in _LABEL_MAPS:
        if names & candidate.keys():
            return candidate
    raise ValueError(
        f"no label map for model labels {sorted(names)[:8]}...; pass label_map= explicitly"
    )


#: what may separate two spans that are really one identifier: spaces, commas,
#: hyphens — never newlines or periods, which end the identifier's context
_JOINABLE = re.compile(r"^[ ,\-–]{1,4}$")

#: the one period that does not end a name's context: a middle initial's
_INITIAL_GAP = re.compile(r"^\.\s{0,2}$")
_ENDS_WITH_INITIAL = re.compile(r"(?:^|\s)[A-Z]$")

#: what may sit between two parts of one street address that starts with a
#: house number: up to three short tokens the model skipped — a direction, a
#: route or unit number ("765 Liberty St" + " W, " + "Gloster, MS 39638";
#: "99 State Rte" + " 103, " + "Westford, VT 05494"). No period, no newline.
_ADDRESS_GAP = re.compile(r"^[ ,\-–]{1,3}(?:[A-Za-z0-9#]{1,4}[ ,\-–]{1,3}){1,3}$")

#: letter-case repair (see _recheck_letter_case): an all-caps word of three or
#: more letters that is a word of its own — "KIJOWSKI", not "MRN:" or "CT"
_ALL_CAPS_WORD = re.compile(r"(?<![\w:/-])[A-Z][A-Z'’-]*[A-Z]{2}(?![\w:/-])")
_LOWER_WORD = re.compile(r"(?<![\w'’-])[a-z][a-z'’-]+")
_LAST_WORD = re.compile(r"(?<![\w'’-])[a-z][a-z'’-]+(?=\s+$)")

#: longest first word of a line worth a line re-check (see _recheck_line_starts)
_LINE_START_WORD_MAX = 25

#: sentence punctuation the model drags into a span is never the identifier's
_TRAILING_JUNK = re.compile(r"[\s.,;:]+$")

#: The pipeline truncates its input at the model's length limit and says
#: nothing, so every text sent to it is first cut into windows measured in
#: *tokens*. Characters are no proxy: dense lab values or hex-like IDs run
#: 0.5-0.7 tokens per character, so 1500 characters can be 1000 tokens.
#: Used when neither the tokenizer nor the model config gives a limit.
_DEFAULT_MAX_TOKENS = 512
#: room kept free in each window for the tokenizer re-cutting a window's
#: first and last word differently than it did inside the full text
_TOKEN_MARGIN = 16
#: overlap between windows, enough for a long name plus its context
_WINDOW_OVERLAP_TOKENS = 64
#: a model limit above this is a "no limit set" placeholder, not a limit
_SANE_MAX_TOKENS = 100_000

#: char (start, end) of each token of a text, in order
TokenSpans = Callable[[str], Sequence[tuple[int, int]]]

#: the model's label for each token of a text, before the pipeline groups
#: tokens into words: dicts with ``entity`` ("B-PATIENT"), ``start``, ``end``
#: and ``score``. Tokens labeled as nothing ("O") may be left out.
TokenLabels = Callable[[str], Sequence[dict[str, Any]]]

#: position prefix of a per-token label: BIO and BILOU schemes
_TAG_PREFIX = re.compile(r"^[BILU]-")

_Record = tuple[EntityType, int, int]


def _byte_spans(text: str) -> list[tuple[int, int]]:
    """One "token" per UTF-8 byte: an upper bound for any subword tokenizer.

    The fallback when the classifier exposes no fast tokenizer (an injected
    pipeline, a test fake): windows come out smaller than needed, never larger.
    """
    return [(i, i + 1) for i, char in enumerate(text) for _ in range(len(char.encode()))]


def _tokenizer_spans(tokenizer: Any) -> TokenSpans:
    def spans(text: str) -> Sequence[tuple[int, int]]:
        encoded = tokenizer(
            text,
            add_special_tokens=False,
            return_offsets_mapping=True,
            truncation=False,
            verbose=False,
        )
        return encoded["offset_mapping"]

    return spans


def _pipeline_token_labels(pipeline: Any) -> TokenLabels:
    """Per-token labels from a transformers token-classification pipeline.

    The same model and input as the grouped call, without the word grouping:
    ``aggregation_strategy`` is a per-call option there.
    """

    def labels(text: str) -> Sequence[dict[str, Any]]:
        return list(pipeline(text, aggregation_strategy="none"))

    return labels


def _window_budget(pipeline: Any) -> int:
    """Content tokens one window may hold for ``pipeline``'s model.

    The limit is the smallest of the tokenizer's ``model_max_length`` and
    the model's ``max_position_embeddings`` (less two: RoBERTa-style models
    reserve two positions), minus the special tokens the pipeline adds and a
    safety margin.
    """
    tokenizer = getattr(pipeline, "tokenizer", None)
    config = getattr(getattr(pipeline, "model", None), "config", None)
    limits = []
    model_max = getattr(tokenizer, "model_max_length", None)
    if isinstance(model_max, int) and 0 < model_max < _SANE_MAX_TOKENS:
        limits.append(model_max)
    positions = getattr(config, "max_position_embeddings", None)
    if isinstance(positions, int) and 2 < positions < _SANE_MAX_TOKENS:
        limits.append(positions - 2)
    limit = min(limits, default=_DEFAULT_MAX_TOKENS)
    specials = 2
    if hasattr(tokenizer, "num_special_tokens_to_add"):
        specials = int(tokenizer.num_special_tokens_to_add())
    return max(limit - specials - _TOKEN_MARGIN, 8)


def _windows(text: str, spans: Sequence[tuple[int, int]], budget: int) -> list[tuple[int, str]]:
    """(offset, window) pairs covering ``text``, each at most ``budget`` tokens.

    Windows overlap by ``_WINDOW_OVERLAP_TOKENS`` (at most a quarter of the
    budget) and are cut before a word when a word starts in the back half of
    the window; a single "word" longer than that (a base64 blob) is cut
    inside. Every character of ``text`` is in some window.
    """
    count = len(spans)
    if count <= budget:
        return [(0, text)]
    overlap = min(_WINDOW_OVERLAP_TOKENS, budget // 4)

    def starts_word(index: int) -> bool:
        start = spans[index][0]
        return start > 0 and text[start - 1].isspace()

    windows: list[tuple[int, str]] = []
    first, char_start = 0, 0
    while first + budget < count:
        cut = first + budget  # the first token left out of this window
        for index in range(cut, first + budget // 2, -1):
            if starts_word(index):
                cut = index
                break
        char_end = spans[cut][0]
        windows.append((char_start, text[char_start:char_end]))
        # the next window starts `overlap` tokens back, at a word start if one is near
        nxt = cut - overlap
        for index in range(nxt, max(nxt - overlap, first + 1) - 1, -1):
            if starts_word(index):
                nxt = index
                break
        first, char_start = nxt, spans[nxt][0]
    windows.append((char_start, text[char_start:]))
    return windows


class TokenClassifier(Protocol):
    """The slice of a transformers token-classification pipeline we use."""

    def __call__(self, text: str) -> list[dict[str, Any]]: ...


#: one line for the user (download and export notices); never note text
Notify = Callable[[str], None]


def _stderr_notice(message: str) -> None:
    print(message, file=sys.stderr)


class ModelNotCachedError(RuntimeError):
    """The model is not in the local cache and downloads are off.

    The message names the model and revision only: no file system paths.
    """


def resolve_revision(model: str, revision: str | None = None) -> str | None:
    """The Hub revision to load: ``revision``, else the pin for ``model``, else None (main)."""
    if revision:
        return revision
    if Path(model).is_dir():
        return None
    return PINNED_REVISIONS.get(model)


def _describe(revision: str | None) -> str:
    if revision is None:
        return "unpinned: the repo's main branch"
    shown = revision[:12] if _COMMIT_HASH.match(revision) else revision
    return f"revision {shown}"


def _offline_env() -> bool:
    """``HF_HUB_OFFLINE`` (or the older ``TRANSFORMERS_OFFLINE``) is set to a true value."""
    return any(
        os.environ.get(name, "").strip().upper() in _TRUE_VALUES
        for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")
    )


def _require(extra: str, *modules: str) -> None:
    """Raise a one-line ImportError naming the extra when one of ``modules`` is missing."""
    if any(importlib.util.find_spec(name) is None for name in modules):
        raise ImportError(
            f"the [{extra}] extra is not installed; run: pip install 'localscrub[{extra}]'"
        )


def _is_complete(folder: Path) -> bool:
    """A snapshot folder holds a config, weights, and a tokenizer, so it can load."""
    weights = any(folder.glob("*.safetensors")) or any(folder.glob("pytorch_model*.bin"))
    tokenizer = (folder / "tokenizer.json").is_file() or (
        folder / "tokenizer_config.json"
    ).is_file()
    return (folder / "config.json").is_file() and weights and tokenizer


def _cached_snapshot(model: str, revision: str | None) -> Path | None:
    """The local snapshot folder of ``model`` at ``revision``, or None; never uses the network.

    A branch name (or None, meaning ``main``) resolves through the cache's
    own ``refs/`` file, so an unpinned model keeps loading the copy it
    downloaded first.
    """
    from huggingface_hub import snapshot_download

    try:
        folder = Path(snapshot_download(model, revision=revision, local_files_only=True))
    except (OSError, ValueError):  # LocalEntryNotFoundError; an id the Hub would reject
        return None
    return folder if _is_complete(folder) else None


#: top-level files fetched besides the weights: configs, vocabularies, merges,
#: sentencepiece models. Subfolders (other formats, checkpoints) are skipped.
_FETCH_SUFFIXES = (".json", ".txt", ".model")


def _download_snapshot(model: str, revision: str | None) -> Path:
    """Download what loading ``model`` needs into the Hugging Face cache; return the folder.

    Safetensors weights when the repo has them, else ``pytorch_model*.bin``.
    Fetching only these files (not ``from_pretrained``) also keeps
    transformers from starting its safetensors auto-conversion request for
    .bin-only repos.
    """
    from huggingface_hub import HfApi, snapshot_download

    names = [s.rfilename for s in HfApi().model_info(model, revision=revision).siblings or ()]
    top = [name for name in names if "/" not in name]
    weights = [name for name in top if name.endswith(".safetensors")] or [
        name for name in top if name.startswith("pytorch_model") and name.endswith(".bin")
    ]
    wanted = [name for name in top if name.endswith(_FETCH_SUFFIXES)] + weights
    return Path(snapshot_download(model, revision=revision, allow_patterns=wanted))


@contextmanager
def _hub_telemetry_off() -> Iterator[None]:
    """``HF_HUB_DISABLE_TELEMETRY`` for the duration: the user agent drops its extras.

    huggingface_hub reads the flag on every request, so setting the module
    constant works even when the library was imported before us.
    """
    from huggingface_hub import constants

    before = constants.HF_HUB_DISABLE_TELEMETRY
    constants.HF_HUB_DISABLE_TELEMETRY = True
    try:
        yield
    finally:
        constants.HF_HUB_DISABLE_TELEMETRY = before


def _model_source(model: str, revision: str | None, *, offline: bool, notify: Notify) -> Path:
    """A local folder holding ``model`` at ``revision``: the cache first, a download last.

    ``model`` may be a local folder (returned as is). A Hub id found complete
    in the cache costs no network access. A missing one raises
    :class:`ModelNotCachedError` when ``offline`` or ``HF_HUB_OFFLINE`` is
    set; otherwise it is downloaded after one notice.
    """
    path = Path(model)
    if path.is_dir():
        if revision is not None:
            raise ValueError("a revision applies to a Hugging Face Hub id, not to a local folder")
        return path
    cached = _cached_snapshot(model, revision)
    if cached is not None:
        return cached
    if offline or _offline_env():
        raise ModelNotCachedError(
            f"{model} ({_describe(revision)}) is not in the local Hugging Face cache and "
            "downloads are off (--offline or HF_HUB_OFFLINE); run once with downloads on "
            "to fetch it"
        )
    endpoint = (os.environ.get("HF_ENDPOINT") or _DEFAULT_ENDPOINT).rstrip("/")
    notify(
        f"downloading NER model {model} ({_describe(revision)}) from {endpoint}; "
        "one time, later runs load it from the local cache"
    )
    with _hub_telemetry_off():
        return _download_snapshot(model, revision)


def _torch_pipeline(folder: Path) -> TokenClassifier:
    """The token-classification pipeline over a local model folder (no network)."""
    from transformers import AutoModelForTokenClassification, AutoTokenizer, pipeline

    # A folder path, not a Hub id: transformers then skips its Hub calls (update
    # checks, chat-template and file listings), which ``local_files_only`` alone
    # does not all cover.
    return pipeline(
        "token-classification",
        model=AutoModelForTokenClassification.from_pretrained(folder, local_files_only=True),
        tokenizer=AutoTokenizer.from_pretrained(folder, local_files_only=True),
        aggregation_strategy="first",
    )


def _load_pipeline(
    model: str,
    revision: str | None = None,
    *,
    offline: bool = False,
    notify: Notify = _stderr_notice,
) -> TokenClassifier:
    _require("ner", "transformers", "huggingface_hub")
    revision = resolve_revision(model, revision)
    return _torch_pipeline(_model_source(model, revision, offline=offline, notify=notify))


def onnx_cache_dir(model: str = DEFAULT_NER_MODEL, revision: str | None = None) -> Path:
    """Where the int8 ONNX export of ``model`` at ``revision`` lives (or will).

    The folder name carries the revision (the pin when none is given, else
    ``main``), so changing the pin never reuses an export of other weights.
    """
    revision = revision or PINNED_REVISIONS.get(model) or "main"
    root = Path(os.environ.get("LOCALSCRUB_CACHE") or Path.home() / ".cache" / "localscrub")
    name = f"{model}--{revision}".replace("/", "--")
    return root / "onnx" / f"{name}-int8"


def _export_onnx_int8(source: Path, out: Path) -> None:
    """Export the model in local folder ``source`` to ONNX, quantized to int8, into ``out``.

    Dynamic (weight-only) quantization needs no calibration data, which is
    what makes a one-shot export on the user's machine safe. The VNNI config
    keeps full int8 range; CPUs without AVX-512 VNNI still run it, just
    with less of the speed-up. ``source`` is a local folder, so the export
    makes no network access.
    """
    from optimum.onnxruntime import ORTModelForTokenClassification, ORTQuantizer
    from optimum.onnxruntime.configuration import AutoQuantizationConfig
    from transformers import AutoTokenizer

    # build next to the target and rename last, so an interrupted export never
    # leaves a half-written directory that later runs would trust
    out.parent.mkdir(parents=True, exist_ok=True)
    staging = out.with_name(out.name + ".partial")
    shutil.rmtree(staging, ignore_errors=True)
    with tempfile.TemporaryDirectory() as fp32:
        ORTModelForTokenClassification.from_pretrained(
            source, export=True, local_files_only=True
        ).save_pretrained(fp32)
        quantizer = ORTQuantizer.from_pretrained(fp32)
        quantizer.quantize(
            save_dir=staging,
            quantization_config=AutoQuantizationConfig.avx512_vnni(
                is_static=False, per_channel=False
            ),
        )
    AutoTokenizer.from_pretrained(source, local_files_only=True).save_pretrained(staging)
    staging.replace(out)


def _onnx_pipeline(folder: Path) -> TokenClassifier:
    """The token-classification pipeline over a local ONNX export (no network)."""
    from optimum.onnxruntime import ORTModelForTokenClassification
    from transformers import AutoTokenizer, pipeline

    onnx_files = sorted(folder.glob("*.onnx"))
    if not onnx_files:
        raise FileNotFoundError(f"no .onnx model in {folder}")
    # prefer the quantized file when an export dir holds both
    quantized = [f for f in onnx_files if "quantized" in f.name]
    onnx_file = (quantized or onnx_files)[0].name
    ort_model = ORTModelForTokenClassification.from_pretrained(
        folder, file_name=onnx_file, local_files_only=True
    )
    return pipeline(
        "token-classification",
        model=ort_model,
        tokenizer=AutoTokenizer.from_pretrained(folder, local_files_only=True),
        aggregation_strategy="first",
    )


def _load_onnx_pipeline(
    model: str,
    revision: str | None = None,
    *,
    offline: bool = False,
    notify: Notify = _stderr_notice,
) -> TokenClassifier:
    _require("ner-onnx", "optimum", "onnxruntime", "transformers", "huggingface_hub")
    path = Path(model)
    if path.is_dir():  # an export the user built
        if revision is not None:
            raise ValueError("a revision applies to a Hugging Face Hub id, not to a local folder")
        return _onnx_pipeline(path)
    revision = resolve_revision(model, revision)
    source = _model_source(model, revision, offline=offline, notify=notify)
    # the snapshot folder is named after the commit it holds: exact even unpinned
    commit = source.name if _COMMIT_HASH.match(source.name) else revision
    export = onnx_cache_dir(model, commit)
    if not export.is_dir():
        notify(
            f"exporting {model} ({_describe(commit)}) to int8 ONNX in {export}; "
            "one time, a few minutes, no network"
        )
        _export_onnx_int8(source, export)
    return _onnx_pipeline(export)


class NerRecognizer:
    """NAME/GEO detection with a pretrained de-identification model.

    ``confidence_cap`` bounds the model score before it enters the
    calibration bands: scores below the accept threshold escalate
    fail-closed like any other recognizer's.

    ``backend`` picks the inference engine (see module docstring); an
    explicit ``pipeline`` bypasses loading altogether.

    ``revision`` is the Hub commit (or branch/tag) of ``model``; left unset,
    a model in ``PINNED_REVISIONS`` loads its pin and any other Hub id its
    ``main`` branch as first downloaded. A model in the local cache loads
    with no network access; a missing one is downloaded once (``notify``
    gets one line; stderr by default) unless ``offline`` is set, which
    raises :class:`ModelNotCachedError` instead.

    ``label_map`` translates the model's labels into our taxonomy. Left
    unset, it is detected from the loaded model's label set (i2b2-style or
    Nemotron-PII-style); an injected ``pipeline`` with no model config
    defaults to the i2b2 map.

    ``case_recheck`` re-runs lines holding all-caps words or lowercase names
    with the letter case repaired (see ``_recheck_letter_case``); it costs
    one short extra model call per such line.

    Every text sent to the model — the note, and each re-checked line — is
    first cut into overlapping windows that fit the model's token limit (see
    ``_windows``), because the pipeline silently drops whatever lies past
    it. ``token_spans`` (char spans of a text's tokens) and ``max_tokens``
    (content tokens per window) default to the pipeline's own fast tokenizer
    and model limits; a pipeline without a fast tokenizer gets a one token
    per UTF-8 byte count, which never under-counts.

    ``token_labels`` gives the model's per-token labels for a text (see
    ``_recheck_line_starts``). A pipeline loaded here supplies them itself;
    an injected ``pipeline`` has none unless they are passed, and then a
    line's first word is re-checked on the line alone only.
    """

    name: ClassVar[str] = "ner"

    def __init__(
        self,
        model: str = DEFAULT_NER_MODEL,
        *,
        pipeline: TokenClassifier | None = None,
        backend: NerBackend | str = NerBackend.TORCH,
        revision: str | None = None,
        offline: bool = False,
        notify: Notify | None = None,
        label_map: dict[str, EntityType] | None = None,
        confidence_cap: float = 0.95,
        case_recheck: bool = True,
        token_spans: TokenSpans | None = None,
        max_tokens: int | None = None,
        token_labels: TokenLabels | None = None,
    ) -> None:
        self.backend = NerBackend(backend)
        if pipeline is None:
            load = _load_onnx_pipeline if self.backend is NerBackend.ONNX else _load_pipeline
            pipeline = load(model, revision, offline=offline, notify=notify or _stderr_notice)
            if token_labels is None:
                token_labels = _pipeline_token_labels(pipeline)
        self._pipeline = pipeline
        self._token_labels = token_labels
        if label_map is None:
            config = getattr(getattr(self._pipeline, "model", None), "config", None)
            id2label = getattr(config, "id2label", None)
            label_map = label_map_for(id2label.values()) if id2label else I2B2_LABEL_MAP
        self.label_map = label_map
        self.confidence_cap = confidence_cap
        self.case_recheck = case_recheck
        if token_spans is None:
            tokenizer = getattr(self._pipeline, "tokenizer", None)
            fast = getattr(tokenizer, "is_fast", False) is True
            token_spans = _tokenizer_spans(tokenizer) if fast else _byte_spans
        self._token_spans = token_spans
        self.max_tokens = max_tokens if max_tokens is not None else _window_budget(self._pipeline)
        if self.max_tokens < 1:
            raise ValueError(f"max_tokens must be positive, got {self.max_tokens}")

    def _window_list(self, text: str) -> list[tuple[int, str]]:
        """(offset, window) pairs covering ``text``; one pair for text within the budget."""
        # no tokenizer counts more tokens than UTF-8 bytes, so short text is
        # one window without being tokenized here
        if len(text.encode()) <= self.max_tokens:
            return [(0, text)]
        return _windows(text, self._token_spans(text), self.max_tokens)

    def _classify(self, text: str) -> list[dict[str, Any]]:
        """The pipeline's groups for all of ``text``, offsets relative to ``text``.

        Text that may exceed the window budget is cut into token windows; the
        same group found twice in an overlap is returned once. Partial finds
        of one identifier at a window edge are joined later, with the
        overlapping-span union in ``analyze``.
        """
        windows = self._window_list(text)
        if len(windows) == 1:
            return list(self._pipeline(text))
        items: list[dict[str, Any]] = []
        found: set[tuple[Any, int, int]] = set()
        for offset, window in windows:
            for item in self._pipeline(window):
                start, end = offset + int(item["start"]), offset + int(item["end"])
                key = (item.get("entity_group"), start, end)
                if key not in found:
                    found.add(key)
                    items.append({**item, "start": start, "end": end})
        return items

    def analyze(self, text: str) -> list[Entity]:
        raw: list[tuple[EntityType, int, int, float]] = []
        seen: set[tuple[EntityType, int, int]] = set()
        line_cache: dict[tuple[int, int], list[tuple[EntityType, int, int, float]]] = {}
        self._first_pass(text, raw, seen, line_cache)
        # what the line-start re-check added: it only extends first-pass spans
        extensions = self._recheck_line_starts(text, raw, seen, line_cache)
        if self.case_recheck:
            self._recheck_letter_case(text, raw, seen)

        raw.sort(key=lambda r: (r[1], -r[2]))
        merged: list[tuple[EntityType, int, int, float]] = []
        # per merged span: is it so far made of line-start extensions only?
        extension_only: list[bool] = []
        for etype, start, end, score in raw:
            extension = (etype, start, end) in extensions
            if merged:
                prev_type, prev_start, prev_end, prev_score = merged[-1]
                if etype is prev_type and start < prev_end:
                    # overlapping finds of one identifier (window overlap, or a
                    # line re-check that saw more of it): keep the union
                    merged[-1] = (prev_type, prev_start, max(prev_end, end), max(prev_score, score))
                    extension_only[-1] = extension_only[-1] and extension
                    continue
                gap = text[prev_end:start]
                joinable = (
                    _JOINABLE.match(gap)
                    or (
                        etype is EntityType.NAME
                        and _INITIAL_GAP.match(gap)
                        and _ENDS_WITH_INITIAL.search(text[prev_start:prev_end])
                    )
                    or (
                        etype is EntityType.GEO_SUBDIVISION
                        and text[prev_start].isdigit()
                        and _ADDRESS_GAP.match(gap)
                    )
                )
                if etype is prev_type and prev_end <= start and joinable:
                    joined = min(prev_score, score)
                    # A line-start extension adds coverage to a span the first
                    # pass found; it never lowers that span's confidence (a
                    # first word the lone line scored 0.39 would otherwise drag
                    # a 0.99 surname under the floor, and both would leak).
                    if extension_only[-1] != extension:
                        joined = score if extension_only[-1] else prev_score
                    merged[-1] = (prev_type, prev_start, end, joined)
                    extension_only[-1] = extension_only[-1] and extension
                    continue
            merged.append((etype, start, end, score))
            extension_only.append(extension)

        # "Spencer G." — the period after a closing initial is part of the
        # abbreviation, and was only trimmed as sentence punctuation
        merged = [
            (etype, start, end + 1, score)
            if etype is EntityType.NAME
            and text[end : end + 1] == "."
            and _ENDS_WITH_INITIAL.search(text[start:end])
            else (etype, start, end, score)
            for etype, start, end, score in merged
        ]

        return [
            Entity(
                type=etype,
                start=start,
                end=end,
                text=text[start:end],
                confidence=min(score, self.confidence_cap),
                stage=Stage.RULES,
            )
            for etype, start, end, score in merged
        ]

    def _first_pass(
        self,
        text: str,
        raw: list[tuple[EntityType, int, int, float]],
        seen: set[_Record],
        line_cache: dict[tuple[int, int], list[tuple[EntityType, int, int, float]]],
    ) -> None:
        for item in self._classify(text):
            entity_type = self.label_map.get(item.get("entity_group", ""))
            if entity_type is None:
                continue
            start, end = int(item["start"]), int(item["end"])
            score = float(item["score"])
            # The pipeline can aggregate one label run across a paragraph
            # break ("name@example.org.\n\nNext Name"); no identifier spans a
            # line break, so split model groups at newlines first. The first
            # segment is where the model anchored the group; later segments
            # are usually tokenizer boundary bleed and must be re-earned.
            for index, line in enumerate(re.finditer(r"[^\n]+", text[start:end])):
                segment = _TRAILING_JUNK.sub("", line.group())
                trimmed = segment.lstrip()
                # A person or place never contains "@": that's the model
                # labeling the human name inside an email address.
                if not trimmed or "@" in trimmed:
                    continue
                line_start = start + line.start() + (len(segment) - len(trimmed))
                if index > 0:
                    self._recheck_spillover(
                        text, line_start, line_start + len(trimmed), raw, seen, line_cache
                    )
                    continue
                record = (entity_type, line_start, line_start + len(trimmed))
                if record not in seen:  # overlapping windows re-find spans
                    seen.add(record)
                    raw.append((*record, score))

    def _recheck_line_starts(
        self,
        text: str,
        raw: list[tuple[EntityType, int, int, float]],
        seen: set[_Record],
        line_cache: dict[tuple[int, int], list[tuple[EntityType, int, int, float]]],
    ) -> set[_Record]:
        """Recover a line's first word when the model's span starts at its second.

        The same tokenizer glue that causes spillover hides the first word of
        a line: the pipeline groups "stable.\nTamsin" into one word carrying
        the previous line's label, so "Tamsin Underhill" comes back as
        "Underhill" and "8024 Kestrel Ln" as "Kestrel Ln". When exactly one
        word sits between the line start and a span, the line is run again on
        its own — there the first word is a word in its own right — and
        whatever the model labels on that word is added. A lone line gives
        the model little context, though ("Alma Yarrow tolerated the
        procedure well." alone often loses "Alma"). So when the lone line
        does not label the word, it is looked up in the model's per-token
        labels for the note itself (``token_labels``, when available): if
        the model labeled its first token with the span's own type there,
        only the grouping dropped it, and it is added. Nothing is assumed:
        the model has to label the word itself, in one of the two views.

        Returns the records added here, so the merge can tell an extension
        from a first-pass span.
        """
        added: set[_Record] = set()
        token_cache: dict[int, Sequence[dict[str, Any]]] = {}
        windows: list[tuple[int, str]] | None = None
        for etype, start, _end, _score in list(raw):
            line_start = text.rfind("\n", 0, start) + 1
            prefix = text[line_start:start]
            word = prefix.strip()
            if not word or len(word) > _LINE_START_WORD_MAX or any(c.isspace() for c in word):
                continue
            if word.endswith(":"):  # a field label ("Patient:") is never the identifier
                continue
            word_start = line_start + prefix.index(word)
            word_end = word_start + len(word)
            before = len(raw)
            self._recheck_spillover(text, word_start, word_end, raw, seen, line_cache)
            covered = any(
                r_type is etype and r_start <= word_start and word_end <= r_end
                for r_type, r_start, r_end, _ in raw
            )
            if not covered and self._token_labels is not None:
                if windows is None:
                    windows = self._window_list(text)
                score = self._first_token_score(
                    etype, word_start, word_end, windows, token_cache, self._token_labels
                )
                record = (etype, word_start, word_end)
                if score is not None and record not in seen:
                    seen.add(record)
                    raw.append((*record, score))
            added.update((r[0], r[1], r[2]) for r in raw[before:])
        return added

    def _first_token_score(
        self,
        etype: EntityType,
        word_start: int,
        word_end: int,
        windows: Sequence[tuple[int, str]],
        token_cache: dict[int, Sequence[dict[str, Any]]],
        token_labels: TokenLabels,
    ) -> float | None:
        """The model's score for the word at ``[word_start, word_end)`` as an ``etype``.

        A word takes its first token's label (the pipeline's own "first"
        rule), read from the per-token labels of a window that holds the
        whole word; ``None`` when no such window labels that token ``etype``.
        """
        for offset, window in windows:
            if not (offset <= word_start and word_end <= offset + len(window)):
                continue
            if offset not in token_cache:
                token_cache[offset] = token_labels(window)
            for token in token_cache[offset]:
                if offset + int(token["start"]) != word_start:
                    continue
                label = _TAG_PREFIX.sub("", str(token.get("entity", "")))
                if self.label_map.get(label) is etype:
                    return float(token["score"])
        return None

    def _recheck_letter_case(
        self,
        text: str,
        raw: list[tuple[EntityType, int, int, float]],
        seen: set[_Record],
    ) -> None:
        """Find names the model missed only because of how they were typed.

        The model learned names from mixed-case text, so "TIMMY KIJOWSKI"
        comes back as "KIJOWSKI" and "mio olison" as "olison", or not at all.
        Each affected line is run once more with the letter case repaired —
        same characters, same offsets:

        - every all-caps word becomes Title Case;
        - where the first pass found a name typed in lowercase, that name and
          the word before it become Title Case (the usual loss is the first
          name of a lowercase full name).

        Only spans that cover a repaired word are taken from the second pass,
        and only when the model labels them there: repairing case never
        asserts a name by itself. A span resting on a single repaired word
        must also touch something the first pass found — on its own, a lone
        capitalized abbreviation ("Icu", "Dob") looks like a name too.
        """
        first_pass = [(etype, start, end) for etype, start, end, _score in raw]
        lower_name_starts: dict[int, list[tuple[int, int]]] = {}
        for etype, start, end, _score in raw:
            if etype is EntityType.NAME and text[start:end].islower():
                line_start = text.rfind("\n", 0, start) + 1
                before = _LAST_WORD.search(text[line_start:start])
                fix_from = line_start + before.start() if before else start
                lower_name_starts.setdefault(line_start, []).append((fix_from, end))

        for line in re.finditer(r"[^\n]+", text):
            line_start = line.start()
            chars = list(line.group())
            changed: list[tuple[int, int]] = []
            for word in _ALL_CAPS_WORD.finditer(line.group()):
                chars[word.start() : word.end()] = word.group().capitalize()
                changed.append((line_start + word.start(), line_start + word.end()))
            for fix_from, fix_end in lower_name_starts.get(line_start, ()):
                for word in _LOWER_WORD.finditer(text[fix_from:fix_end]):
                    lo = fix_from - line_start + word.start()
                    chars[lo] = chars[lo].upper()
                    changed.append((fix_from + word.start(), fix_from + word.end()))
            if not changed:
                continue
            for item in self._classify("".join(chars)):
                entity_type = self.label_map.get(item.get("entity_group", ""))
                if entity_type is None:
                    continue
                start, end = line_start + int(item["start"]), line_start + int(item["end"])
                if not line_start <= start < end <= line.end():
                    continue
                segment = _TRAILING_JUNK.sub("", text[start:end])
                trimmed = segment.lstrip()
                if not trimmed or "@" in trimmed:
                    continue
                span_start = start + (len(segment) - len(trimmed))
                span_end = span_start + len(trimmed)
                repaired = sum(c[0] < span_end and span_start < c[1] for c in changed)
                anchored = any(
                    f_type is entity_type and span_start <= f_end + 1 and f_start - 1 <= span_end
                    for f_type, f_start, f_end in first_pass
                )
                if repaired == 0 or (repaired == 1 and not anchored):
                    continue
                record = (entity_type, span_start, span_end)
                if record not in seen:
                    seen.add(record)
                    raw.append((*record, float(item["score"])))

    def _recheck_spillover(
        self,
        text: str,
        frag_start: int,
        frag_end: int,
        raw: list[tuple[EntityType, int, int, float]],
        seen: set[_Record],
        line_cache: dict[tuple[int, int], list[tuple[EntityType, int, int, float]]],
    ) -> None:
        """Keep a group's spillover segment only if its own line re-earns it.

        The pipeline runs on the spillover's full line in isolation; whatever
        it labels *there* — with its own spans, types, and scores — replaces
        the bled fragment, but only where it overlaps the fragment (the rest
        of the line was already analyzed in its window).
        """
        line_start = text.rfind("\n", 0, frag_start) + 1
        newline = text.find("\n", frag_start)
        line_end = len(text) if newline == -1 else newline
        key = (line_start, line_end)
        if key not in line_cache:
            found: list[tuple[EntityType, int, int, float]] = []
            for item in self._classify(text[line_start:line_end]):
                entity_type = self.label_map.get(item.get("entity_group", ""))
                if entity_type is None:
                    continue
                start, end = int(item["start"]), int(item["end"])
                if not 0 <= start < end <= line_end - line_start:
                    continue
                found.append(
                    (entity_type, line_start + start, line_start + end, float(item["score"]))
                )
            line_cache[key] = found
        for entity_type, start, end, score in line_cache[key]:
            if not (start < frag_end and frag_start < end):
                continue
            segment = _TRAILING_JUNK.sub("", text[start:end])
            trimmed = segment.lstrip()
            if not trimmed or "@" in trimmed:
                continue
            span_start = start + (len(segment) - len(trimmed))
            record = (entity_type, span_start, span_start + len(trimmed))
            if record not in seen:
                seen.add(record)
                raw.append((*record, score))
