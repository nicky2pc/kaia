from typing import Any
from dataclasses import dataclass, field
from ..common import IMessage
from ..stt_service import IRecognitionRequest


@dataclass
class HeardOption:
    """An option or a phrase of the commands that may have been said, see `found` in IGigaAM.transcribe"""
    word: str|None
    phrase: str|None
    confidence: float
    before: str
    heard: str
    after: str


@dataclass
class HeardText:
    """One of the texts that may have been heard"""
    text: str
    probability: float = 1
    languages: list[str] = field(default_factory=list)  # in which it was heard so
    found: list[HeardOption]|None = None  # the surest first. None if the recognizer has not looked for the options


@dataclass
class NLUTextEvent(IMessage):
    file_id: str
    text: str|None
    request: IRecognitionRequest
    error: Any = None
    # Everything that may have been heard, the most probable first: `text` is the text of the first one.
    # None if there is only the text, e.g. a typed one
    hearings: list[HeardText]|None = None
