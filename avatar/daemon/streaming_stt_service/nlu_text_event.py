from typing import Any
from dataclasses import dataclass
from ..common import IMessage
from ..stt_service import IRecognitionRequest


@dataclass
class NLUTextEvent(IMessage):
    file_id: str
    text: str|None
    request: IRecognitionRequest
    error: Any = None
    # The options of the commands that Nemotron has found in the sound, see INemotron.transcribe.
    # None if they were not looked for, e.g. in a typed text
    found: list[dict]|None = None
