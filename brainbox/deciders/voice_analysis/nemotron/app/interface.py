from typing import Iterable
from foundation_kaia.marshalling import FileLike, service, JSON
from foundation_kaia.brainbox_utils import brainbox_endpoint, brainbox_websocket


@service
class INemotron:
    @brainbox_endpoint
    def transcribe(
            self, file: FileLike, language: str = 'auto', model: str | None = None, expected_words: list[str] | None = None,
    ) -> JSON:
        """Transcribes a WAV file and returns `text`, detected `language` and word-level `words`.

        The model misspells the names it does not know. If `expected_words` are given, the words of this list that look like a part
        of the text are checked by the sound, and the result also has `found`: those that may have been said, the surest first.
        Each one has `word`, as in the list; `confidence`, from 0.01 to 1, the probability that it was said if all the words of the list
        are equally expected; `heard`, the part of the text in its place; `before` and `after`, the text around it. Every word is judged
        alone, so the words that sound alike may all have a high confidence for the same place: take the surest of them.
        List the words in the dictionary form: the other grammatical forms are found too (in Russian, German and English).
        Nothing is found in a recording longer than 12.8 seconds. The LM of a model does not take part in the search."""
        ...

    @brainbox_websocket
    def transcribe_stream(
            self,
            audio: Iterable[bytes] | FileLike,
            language: str = 'auto',
            sample_rate: int = 16000,
            model: str | None = None,
            expected_words: list[str] | None = None,
    ) -> Iterable[dict[str, JSON]]:
        """Transcribes an audio stream (WAV stream, or raw mono PCM16 at `sample_rate`), yielding partial and final results as the audio arrives.
        With `expected_words` the last result also has `found`, see `transcribe`."""
        ...

    @brainbox_websocket
    def transcribe_stream_languages(
            self,
            audio: Iterable[bytes] | FileLike,
            languages: list[str],
            sample_rate: int = 16000,
            model: str | None = None,
            expected_words: list[str] | None = None,
    ) -> Iterable[dict[str, JSON]]:
        """Transcribes an audio stream in several languages at once (`auto` and the forced locales),
        yielding the results of `transcribe_stream`, each with `stream`, the language of its stream."""
        ...

    @brainbox_endpoint(content_type='text/plain')
    def build_lm(self, texts: list[str], locales: list[str], model: str | None = None) -> FileLike:
        """Builds a 3-gram ARPA over the token ids of the model from `texts`, each closed with the tag of its locale
        (`en-US` gives `<en-US>`). Write the texts as the decoder does, with capitals and punctuation: the tokens are
        case-sensitive. The ARPA is returned, not saved: upload it into the models folder and name it in
        `lm_filename` of a model spec."""
        ...
