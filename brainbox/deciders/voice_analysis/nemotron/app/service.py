import subprocess
from typing import Iterable
from interface import INemotron, FileLike
from audio import PcmStreamDecoder, decode_all
from gguf_model import read_tokenizer
from foundation_kaia.brainbox_utils import MultiModelStorage
from foundation_kaia.marshalling import FileLikeHandler, JSON


DEFAULT_MODEL = 'multilingual'


class NemotronService(INemotron):
    def __init__(self, storage: MultiModelStorage):
        self.storage = storage

    def build_lm(self, texts: list[str], locales: list[str], model: str | None = None) -> FileLike:
        if len(texts) != len(locales):
            raise ValueError(f'{len(texts)} texts, but {len(locales)} locales')
        installer = self.storage.installer
        tokenizer = read_tokenizer(installer._model_path(installer.get_model_spec(model or DEFAULT_MODEL)))
        for locale in set(locales):
            if tokenizer.piece_to_id(f'<{locale}>') == tokenizer.unk_id():
                raise ValueError(f'The model has no language {locale}')
        corpus = ''.join(' '.join(map(str, tokenizer.encode(f'{text} <{locale}>'))) + '\n' for text, locale in zip(texts, locales))
        return subprocess.run(['lmplz', '-o', '3', '--discount_fallback'], input=corpus.encode(), stdout=subprocess.PIPE, check=True).stdout

    def transcribe(
            self, file: FileLike, language: str = 'auto', model: str | None = None, expected_words: list[str] | None = None,
    ) -> JSON:
        recognizer = self.storage.get_model(model or DEFAULT_MODEL)
        samples, sample_rate = decode_all(FileLikeHandler.to_bytes(file))
        return recognizer.recognize(samples, sample_rate, language, expected_words)

    def transcribe_stream(
            self,
            audio: Iterable[bytes] | FileLike,
            language: str = 'auto',
            sample_rate: int = 16000,
            model: str | None = None,
            expected_words: list[str] | None = None,
    ) -> Iterable[dict[str, JSON]]:
        for _, result in self._transcribe_streams(audio, [language], sample_rate, model, expected_words):
            yield result

    def transcribe_stream_languages(
            self,
            audio: Iterable[bytes] | FileLike,
            languages: list[str],
            sample_rate: int = 16000,
            model: str | None = None,
            expected_words: list[str] | None = None,
    ) -> Iterable[dict[str, JSON]]:
        for language, result in self._transcribe_streams(audio, languages, sample_rate, model, expected_words):
            yield dict(result, stream=language)

    def _transcribe_streams(self, audio, languages: list[str], sample_rate: int, model: str | None, expected_words: list[str] | None):
        # The audio is decoded once and pushed to a stream per language
        recognizer = self.storage.get_model(model or DEFAULT_MODEL)
        decoder = PcmStreamDecoder(sample_rate)
        streams = {}
        try:
            for language in languages:
                streams[language] = recognizer.open_stream(language, expected_words)
            for chunk in FileLikeHandler.to_bytes_iterable(audio):
                samples = decoder.feed(chunk)
                if samples is None:
                    continue
                for language, stream in streams.items():
                    stream.push(samples, decoder.sample_rate)
                    for result in stream.poll():
                        yield language, result
            for language, stream in streams.items():
                stream.finish()
                for result in stream.poll():
                    yield language, result
        finally:
            for stream in streams.values():
                stream.close()
