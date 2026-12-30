from typing import Iterable
from foundation_kaia.marshalling import FileLike, service, JSON
from foundation_kaia.brainbox_utils import brainbox_endpoint, brainbox_websocket


@service
class IGigaAM:
    @brainbox_endpoint
    def transcribe(
            self,
            file: FileLike,
            languages: list[str] | None = None,
            expected_words: list[str] | None = None,
            expected_phrases: dict[str, list[str]] | None = None,
            model: str | None = None,
    ) -> JSON:
        """
        Transcribes an audio file. `languages` are the languages it may be in, e.g. `['en', 'de']`, not `en-US`; without them, the
        model detects the language itself. The answer is the list of the different texts heard in these languages, the most probable
        first. Each has:
        - `text`, and `languages`: those in which it was heard so;
        - `probability`: the share of this text, compared with the others. Nothing else tells the language;
        - `found`: what may have been said instead of what was heard, the surest first. None if the audio is longer than 12.8 seconds:
          the search would take too long.

        The model misspells the names that it does not know: `Lyudmila` may come as `Lumila`. So it compares by the sound:
        - `expected_words`: any words or phrases, e.g. all the options of the commands;
        - `expected_phrases`: whole phrases, `*` stands for any of the words given for it:
          `{'Call *': ['Lyudmila', 'Anna'], 'Good night': []}`.

        Each found one has:
        - `word`: one of the expected words, `phrase`: the expected phrase that is the whole text, or None. A phrase is found if
          its other words also differ from the text: `Cool Lumila` for `Call *`. If it has no `*`, `word` is None;
        - `heard`: the part of the text where the word is, or the whole text, `before` and `after`: the rest of the text;
        - `confidence`: the probability that this was said, if anything of the lists was said here.
        """
        ...

    @brainbox_websocket
    def transcribe_stream(
            self,
            audio: Iterable[bytes] | FileLike,
            languages: list[str] | None = None,
            expected_words: list[str] | None = None,
            expected_phrases: dict[str, list[str]] | None = None,
            model: str | None = None,
    ) -> JSON:
        """
        `transcribe` for a WAV that is still being recorded. Everything said so far is recognized in each pause of the speech, so
        the answer is often ready when the recording ends.
        """
        ...
