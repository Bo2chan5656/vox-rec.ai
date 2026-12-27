"""Domain types shared by all modules (design §5).

Enums are ``StrEnum`` (subclasses of ``str``) so they compare equal to their DB values. Note that the
``import`` input type is spelled ``InputType.import_`` in Python (``import`` is a keyword);
its value is still ``"import"``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum


class InputType(StrEnum):
    import_ = "import"
    live_manual = "live_manual"
    live_auto = "live_auto"
    upload = "upload"
    cut = "cut"


class SessionStatus(StrEnum):
    imported = "imported"
    preprocessing = "preprocessing"
    transcribing = "transcribing"
    diarizing = "diarizing"
    summarizing = "summarizing"
    done = "done"
    failed = "failed"
    colab_waiting = "colab_waiting"
    stopped = "stopped"  # the user stopped processing (a cancelled job, nothing runnable left); design §14


class JobState(StrEnum):
    pending = "pending"
    running = "running"
    done = "done"
    failed = "failed"
    skipped = "skipped"
    waiting_colab = "waiting_colab"
    cancelled = "cancelled"  # stopped by the user; never picked by the runner until re-queued (design §14)


class QaState(StrEnum):
    """State of a question about a recording (design §17)."""

    pending = "pending"
    running = "running"
    done = "done"
    failed = "failed"
    cancelled = "cancelled"


class Step(StrEnum):
    preprocess = "preprocess"
    transcribe = "transcribe"
    diarize = "diarize"
    assign = "assign"
    summarize = "summarize"
    export = "export"


SESSION_STATUS_LABELS: dict[SessionStatus, str] = {
    SessionStatus.imported: "取り込み済",
    SessionStatus.preprocessing: "前処理中",
    SessionStatus.transcribing: "文字起こし中",
    SessionStatus.diarizing: "話者分離中",
    SessionStatus.summarizing: "要約中",
    SessionStatus.done: "完了",
    SessionStatus.failed: "失敗",
    SessionStatus.colab_waiting: "Colab待ち",
    SessionStatus.stopped: "停止",
}
"""Japanese labels for UI/CLI display (JOB-01)."""

QA_STATE_LABELS: dict[QaState, str] = {
    QaState.pending: "順番待ち",
    QaState.running: "回答中",
    QaState.done: "完了",
    QaState.failed: "失敗",
    QaState.cancelled: "中止",
}
"""Japanese labels of the question states (design §17)."""

CATEGORY_COLORS = 8
"""Number of category colors: ``Category.color`` is 0..CATEGORY_COLORS-1 (CSS ``.cat-0`` ...; design §19)."""

MAX_CATEGORY_NAME = 40
"""Longest category name in characters (after whitespace normalisation)."""


@dataclass
class Session:
    id: str
    title: str | None
    started_at: str
    ended_at: str | None
    duration_ms: int | None
    input_type: InputType
    input_device: str | None
    template: str
    status: SessionStatus
    diarization_enabled: bool
    num_speakers: int | None  # None = auto
    min_speakers: int | None
    max_speakers: int | None
    locations: dict = field(default_factory=dict)  # {step: "local"|"colab"}
    allow_external: bool = False
    parent_session_id: str | None = None
    cut_from_ms: int | None = None
    cut_to_ms: int | None = None
    gaps: list[dict] = field(default_factory=list)  # [{start_ms, end_ms}] on the session time axis
    meta: dict = field(default_factory=dict)
    created_at: str = ""
    updated_at: str = ""
    category_id: int | None = None  # None = 未分類 (design §19)
    memo: str | None = None  # the user's own text, given to the LLM as context; None = no memo (design §22)


@dataclass
class Category:
    """A user-defined category; a session belongs to at most one (table ``categories``, design §19)."""

    id: int
    name: str
    color: int  # 0..CATEGORY_COLORS-1
    position: int  # display order, from 0 without gaps
    created_at: str


@dataclass
class SourceFile:
    id: int
    session_id: str
    seq: int
    path: str  # relative to data_dir
    original_path: str | None
    sha256: str
    device_id: str | None
    recorded_at: str | None
    offset_ms: int  # start position on the session time axis
    duration_ms: int | None
    sample_rate: int | None
    channels: int | None
    sample_format: str | None
    imported_at: str


@dataclass
class Word:
    start_ms: int
    end_ms: int
    text: str
    p: float | None = None


@dataclass
class Segment:
    start_ms: int
    end_ms: int
    text: str
    confidence: float | None = None
    speaker: str | None = None  # label such as SPEAKER_00, or None
    words: list[Word] = field(default_factory=list)
    id: int | None = None  # set when read from the DB
    seq: int | None = None  # set when read from the DB (replace_segments renumbers)
    session_id: str | None = None
    merged_from: str | None = None  # the segment's own label while its speaker is merged into another (design §21)


@dataclass
class Speaker:
    label: str
    display_name: str | None = None
    total_ms: int = 0
    session_id: str | None = None


@dataclass
class SpeakerMerge:
    """A speaker the user merged into another one (table ``speaker_merges``, design §21)."""

    session_id: str
    label: str  # the speaker that is gone
    into_label: str  # the speaker it belongs to now (never itself merged)
    display_name: str | None  # its own name, given back by an unmerge
    name_moved: bool  # into_label took this name
    total_ms: int  # its own speaking time, without speakers merged into it earlier
    created_at: str


@dataclass
class Summary:
    id: int
    session_id: str
    version: int
    template: str
    model: str
    location: str
    markdown: str
    created_at: str
    speaker_names: dict[str, str] | None = None
    """label -> name used in the transcript sent to the LLM; None for summaries made before §18."""
    memo_hash: str | None = None
    """Hash of the memo it was made with; None = without a memo (also summaries made before §22)."""


@dataclass
class Job:
    id: int
    session_id: str
    step: Step
    seq: int
    state: JobState
    location: str
    progress: float
    error: str | None
    attempts: int
    started_at: str | None
    finished_at: str | None
    updated_at: str
    queued_at: str | None = None  # when enqueue_session created/reset the row; None = before v5 (design §20)
    rerun: bool = False  # queued again after the session's processing had already started (design §20)


@dataclass
class QaMessage:
    """A question about one recording and its answer (table ``qa_messages``, design §17)."""

    id: int
    session_id: str
    question: str
    answer: str | None
    state: QaState
    location: str  # local | colab
    model: str | None
    error: str | None
    context_mode: str | None  # full | excerpt | summary_only
    created_at: str
    answered_at: str | None


def speaker_display(label: str | None, display_name: str | None, index: int) -> str:
    """Name to show for a speaker: its display name, else 「話者{index+1}」.

    ``index`` is the 0-based position of the label among the session's speakers
    (e.g. sorted labels). ``label`` is accepted for symmetry/debugging and is not shown.
    """
    if display_name and display_name.strip():
        return display_name.strip()
    return f"話者{index + 1}"
