import json
import random
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable
from avatar.daemon.streaming_stt_service.nlu_hypotheses import Command, command_probabilities
from avatar.daemon.streaming_stt_service.nlu_service import OPTION_COLLECTION
from avatar.daemon.streaming_stt_service.nlu_slots import NO_INTENT
from brainbox.deciders import Chroma, Collector, WhisperKenLM
from chara.common import Chara
from ..kenlm_training import KenLMTrainingPipeline


@dataclass
class NluLanguageStats:
    texts: int = 0
    text_intent: float = 0
    text_intent_at_threshold: float = 0
    voices: int = 0
    wer: float | None = None
    voice_intent: float | None = None
    voice_intent_at_threshold: float | None = None


@dataclass
class NluOptionStats:
    """The held-out phrases with the names of the variables instead of the options, by the scores of their own collection alone"""
    commands: int  # the phrases of the commands
    recognized: float  # the share of them that are taken for their command
    negatives: int  # the phrases that are not commands
    mistaken: float  # the share of them that are taken for a command: it is high if there are commands among `option_negatives`


@dataclass
class NluTrainingReport:
    least_probability: float
    languages: dict[str, NluLanguageStats] = field(default_factory=dict)
    negatives: int = 0  # the held-out phrases that are not commands
    mistaken: float = 0  # the share of them that are taken for a command
    options: NluOptionStats | None = None
    transcriptions: list[dict] = field(default_factory=list)
    # The deployed artifacts: corpus.txt and lm.binary of KenLM, utterances.json of Chroma and its collections with the embeddings:
    # chroma_collection.json and chroma_options.json
    deployment_folder: Path | None = None

    def __str__(self):
        def pct(value):
            return '-' if value is None else f'{value:.1%}'
        lines = [f'{"":4} {"texts":>6} {"intent":>7} {"@thr":>7} {"voices":>7} {"WER":>7} {"intent":>7} {"@thr":>7}']
        for language, s in self.languages.items():
            lines.append(
                f'{language:4} {s.texts:>6} {pct(s.text_intent):>7} {pct(s.text_intent_at_threshold):>7} '
                f'{s.voices:>7} {pct(s.wer):>7} {pct(s.voice_intent):>7} {pct(s.voice_intent_at_threshold):>7}'
            )
        lines.append(f'@thr: the right command is also more probable than {self.least_probability}')
        lines.append(f'{pct(self.mistaken)} of {self.negatives} phrases that are not commands are taken for a command')
        if self.options is not None:
            lines.append(
                f'With the names of the variables instead of the options: {pct(self.options.recognized)} of {self.options.commands} commands '
                f'are recognized, {pct(self.options.mistaken)} of {self.options.negatives} other phrases are taken for a command'
            )
        return '\n'.join(lines)


class NluTrainingPipeline:
    """
    Trains the models of NLUService on the BrainBox it is connected to:
    KenLM for WhisperKenLM and the intent index for Chroma.

    First the models are trained without a held-out part of the dataset and evaluated on it,
    then they are retrained on the whole dataset into the places NLUService reads from.
    The evaluation index is a separate Chroma collection, so the deployed index is never touched by it.

    The intent index also has the phrases that are not commands, otherwise many of them would be taken for commands.
    The commands with options also have a collection of their own, by which NLUService names the command of an option
    found in the sound: their phrases and `option_negatives`, with the names of the variables instead of the options.
    """
    EVALUATION_COLLECTION = 'nlu-evaluation'
    OPTION_EVALUATION_COLLECTION = 'nlu-options-evaluation'

    def __init__(self,
                 kenlm_weight: float = 0.5,
                 beams: int = 5,
                 languages: tuple[str, ...] | None = ('en', 'de', 'ru'),
                 least_probability: float = 0.5,
                 test_share: float = 0.1,
                 voices_per_language: int | None = 100,
                 seed: int = 0,
                 ):
        self.kenlm_weight = kenlm_weight
        self.beams = beams
        self.languages = languages
        self.least_probability = least_probability
        self.test_share = test_share
        self.voices_per_language = voices_per_language
        self.seed = seed

    def __call__(self, text_dataset: list[dict], negatives: list[str], option_negatives: list[dict],
                 voice_samples: list[dict] | None = None) -> NluTrainingReport:
        """
        text_dataset: records with `text`, `intent` and `language`, and `pattern` if there are options, as produced by TextDatasetPipeline.
        negatives: phrases that are not commands, as produced by create_negatives.
        option_negatives: records with `language` and `text`, where the names of the variables are instead of the options,
        "where can I buy {dish}", as produced by create_option_negatives. Empty if no command has options.
        voice_samples: records with `file` (path to the audio) and `text`, the text being one of text_dataset.
        """
        if any('pattern' not in record for record in text_dataset):
            raise ValueError('The dataset is without the patterns, run create_dataset to rebuild it')
        option_utterances = _option_utterances(text_dataset, option_negatives)
        negative_utterances = _negative_utterances(text_dataset, negatives, option_negatives, self.seed)
        if len(negative_utterances) == 0:
            raise ValueError('There are no phrases that are not commands, run create_negatives')
        negatives_count = int(len(negative_utterances) * self.test_share)
        text_to_record = {}
        for record in text_dataset:
            text_to_record.setdefault(record['text'], record)

        @Chara.phase
        def split():
            return self._split(text_dataset, text_to_record, voice_samples or [])

        train, test, voices = split

        @Chara.phase
        def evaluation_lm():
            Chara.call(KenLMTrainingPipeline())([r['text'] for r in train])

        @Chara.phase
        def evaluation_index():
            Chara.Apis.brainbox_api.execute(Chroma.new_task().train(
                _utterances(train) + negative_utterances[negatives_count:], collection_name=self.EVALUATION_COLLECTION
            ))

        @Chara.phase
        def transcriptions():
            return self._run_all([
                WhisperKenLM.new_task().transcribe(
                    file=v['file'], weight=self.kenlm_weight, beams=self.beams,
                    languages=list(self.languages) if self.languages else None,
                )
                for v in voices
            ])

        @Chara.phase
        def text_commands():
            return self._commands([r['text'] for r in test])

        @Chara.phase
        def voice_commands():
            return self._commands([str(t) for t in transcriptions])

        @Chara.phase
        def negative_commands():
            return self._commands([u['text'] for u in negative_utterances[:negatives_count]])

        report = self._report(test, text_commands, voices, transcriptions, voice_commands, text_to_record)
        report.negatives = negatives_count
        report.mistaken = _share(self._is_command(command) for command in negative_commands)

        if len(option_utterances) > 0:
            @Chara.phase
            def option_stats():
                return self._option_stats(option_utterances)

            report.options = option_stats

        @Chara.phase
        def deployment():
            api = Chara.Apis.brainbox_api
            folder = Chara.current.folder
            corpus = KenLMTrainingPipeline.corpus([r['text'] for r in text_dataset])
            (folder / 'corpus.txt').write_text(corpus)
            api.execute(WhisperKenLM.new_task().train_lm(corpus))
            (folder / 'lm.binary').write_bytes(api.resources(WhisperKenLM).read('lm/lm.binary'))
            utterances = _utterances(text_dataset) + negative_utterances
            (folder / 'utterances.json').write_text(json.dumps(utterances, indent=2, ensure_ascii=False))
            for file, records, name in (('chroma_collection', utterances, None), ('chroma_options', option_utterances, OPTION_COLLECTION)):
                api.execute(Chroma.new_task().train(records, collection_name=name))
                collection = api.execute(Chroma.new_task().export_collection(collection_name=name))
                (folder / f'{file}.json').write_text(json.dumps(collection, ensure_ascii=False))
            return folder

        report.deployment_folder = deployment
        return report

    def _split(self, text_dataset: list[dict], text_to_record: dict[str, dict], voice_samples: list[dict]):
        rnd = random.Random(self.seed)
        by_language = defaultdict(list)
        for sample in voice_samples:
            record = text_to_record.get(sample['text'])
            if record is not None:
                by_language[record['language']].append(sample)
        voices = []
        for language in sorted(by_language):
            samples = by_language[language]
            if self.voices_per_language is not None and len(samples) > self.voices_per_language:
                samples = rnd.sample(samples, self.voices_per_language)
            voices.extend(samples)

        # The split is by phrase: neither a voiced text nor the same phrase with another option must get into the index
        # or the language model, otherwise the evaluation measures memorization.
        test_phrases = {text_to_record[v['text']]['pattern'] for v in voices}
        rest = sorted({r['pattern'] for r in text_dataset} - test_phrases)
        test_phrases.update(rnd.sample(rest, int(len(rest) * self.test_share)))
        # Repeated texts stay in train as they are: they weight the n-grams of the language model.
        train = [r for r in text_dataset if r['pattern'] not in test_phrases]
        test = [r for r in text_to_record.values() if r['pattern'] in test_phrases]
        return train, test, voices

    def _run_all(self, tasks: list) -> list:
        if len(tasks) == 0:
            return []
        builder = Collector.TaskBuilder()
        for index, task in enumerate(tasks):
            builder.append(task, dict(index=index))
        results = Chara.Apis.brainbox_api.execute(builder.to_collector_pack('to_array'))
        return [item['result'] for item in sorted(results, key=lambda item: item['tags']['index'])]

    def _commands(self, texts: list[str], with_options: bool = False) -> list[tuple[str, float]]:
        """The most probable command for each text, or `none`, with its probability"""
        collection = self.OPTION_EVALUATION_COLLECTION if with_options else self.EVALUATION_COLLECTION
        commands = []
        # As NLUService asks Chroma
        for scores in Chara.Apis.brainbox_api.execute(Chroma.new_task().classify(texts, collection_name=collection, by_nearest=with_options)):
            probabilities = command_probabilities({Command(intent): score for intent, score in scores.items()})
            command = max(probabilities, key=probabilities.get)
            commands.append((command.intent, probabilities[command]))
        return commands

    def _is_command(self, command: tuple[str, float]) -> bool:
        name, probability = command
        return name != NO_INTENT and probability > self.least_probability

    def _report(self, test, text_commands, voices, transcriptions, voice_commands, text_to_record) -> NluTrainingReport:
        report = NluTrainingReport(self.least_probability)
        languages = sorted({r['language'] for r in test})
        for language in languages + ['all']:
            report.languages[language] = NluLanguageStats()

        text_counts = defaultdict(lambda: [0, 0, 0])
        for record, command in zip(test, text_commands):
            hit, hit_at_threshold = self._hit(record['intent'], command)
            for key in (record['language'], 'all'):
                c = text_counts[key]
                c[0] += 1; c[1] += hit; c[2] += hit_at_threshold

        voice_counts = defaultdict(lambda: [0, 0, 0, 0, 0])
        for voice, transcription, command in zip(voices, transcriptions, voice_commands):
            record = text_to_record[voice['text']]
            hit, hit_at_threshold = self._hit(record['intent'], command)
            errors, words = _word_errors(voice['text'], str(transcription))
            report.transcriptions.append(dict(
                file=voice['file'], language=record['language'], reference=voice['text'],
                transcription=transcription, intent=record['intent'], command=command,
            ))
            for key in (record['language'], 'all'):
                c = voice_counts[key]
                c[0] += 1; c[1] += hit; c[2] += hit_at_threshold; c[3] += errors; c[4] += words

        for key, stats in report.languages.items():
            n, hit, hit_at_threshold = text_counts[key]
            stats.texts = n
            stats.text_intent = hit / n if n else 0
            stats.text_intent_at_threshold = hit_at_threshold / n if n else 0
            n, hit, hit_at_threshold, errors, words = voice_counts[key]
            stats.voices = n
            if n:
                stats.wer = errors / words if words else 0
                stats.voice_intent = hit / n
                stats.voice_intent_at_threshold = hit_at_threshold / n
        return report

    def _hit(self, intent: str, command: tuple[str, float]) -> tuple[bool, bool]:
        name, probability = command
        return name == intent, name == intent and probability > self.least_probability

    def _option_stats(self, utterances: list[dict]) -> NluOptionStats:
        count = int(len(utterances) * self.test_share)
        shuffled = random.Random(self.seed).sample(utterances, len(utterances))
        held_out = shuffled[:count]
        Chara.Apis.brainbox_api.execute(Chroma.new_task().train(shuffled[count:], collection_name=self.OPTION_EVALUATION_COLLECTION))
        commands = self._commands([u['text'] for u in held_out], with_options=True)
        recognized = [self._hit(u['intent'], command)[1] for u, command in zip(held_out, commands) if u['intent'] != NO_INTENT]
        mistaken = [self._is_command(command) for u, command in zip(held_out, commands) if u['intent'] == NO_INTENT]
        return NluOptionStats(len(recognized), _share(recognized), len(mistaken), _share(mistaken))


def _share(values: Iterable[bool]) -> float:
    values = list(values)
    return sum(values) / max(len(values), 1)


def _utterances(records: list[dict]) -> list[dict]:
    return [dict(text=r['text'], intent=r['intent'], language=r['language']) for r in records]


def _negative_utterances(records: list[dict], negatives: list[str], option_negatives: list[dict], seed: int) -> list[dict]:
    """
    The phrases that are not commands, shuffled. The variables get random options as the commands have them in the same language:
    if "Küche" was only in the commands, it would be a sign of a command.
    """
    options, rnd, texts = _said_options(records), random.Random(seed), list(negatives)
    for phrase in option_negatives:
        of_language = options.get(phrase['language'], {})
        if set(_VARIABLE.findall(phrase['text'])) <= of_language.keys():
            texts.append(_VARIABLE.sub(lambda match: rnd.choice(of_language[match[1]]), phrase['text']))
    texts = list(dict.fromkeys(texts))
    return [dict(text=text, intent=NO_INTENT, language='') for text in rnd.sample(texts, len(texts))]


def _said_options(records: list[dict]) -> dict[str, dict[str, list[str]]]:
    """How the texts write the options, by language and variable: what they have in the places of the variables of their patterns"""
    options = defaultdict(lambda: defaultdict(set))
    for record in records:
        around_and_names = _VARIABLE.split(record['pattern'])
        around, names = around_and_names[::2], around_and_names[1::2]
        said = re.fullmatch('(.+)'.join(map(re.escape, around)), record['text'], re.DOTALL)
        for name, option in zip(names, said.groups() if said is not None else ()):
            options[record['language']][name].add(option)
    return {language: {name: sorted(said) for name, said in by_name.items()} for language, by_name in options.items()}


def _option_utterances(records: list[dict], negatives: list[dict]) -> list[dict]:
    """The commands with options and the other phrases with them, with the names of the variables instead of the options"""
    # An option inside an agreement, "two apples", stays in the pattern
    utterances = [dict(text=r['pattern'], intent=r['intent'], language=r['language']) for r in records if r['pattern'] != r['text']]
    if len(utterances) == 0:
        return []
    if len(negatives) == 0:
        raise ValueError('There are no phrases with the options that are not commands, run create_option_negatives')
    utterances += [dict(text=phrase['text'], intent=NO_INTENT, language=phrase['language']) for phrase in negatives]
    for utterance in utterances:  # NLUService asks without the braces, see `Commands.patterns`
        utterance['text'] = utterance['text'].replace('{', '').replace('}', '')
    return list({(u['text'], u['intent']): u for u in utterances}.values())


_VARIABLE = re.compile(r'\{([^{}]*)\}')
_PUNCTUATION = re.compile(r"[^\w\s]", re.UNICODE)


def _words(text: str) -> list[str]:
    return _PUNCTUATION.sub(' ', text.lower().replace('ё', 'е')).split()


def _word_errors(reference: str, hypothesis: str) -> tuple[int, int]:
    r, h = _words(reference), _words(hypothesis)
    previous = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        current = [i] + [0] * len(h)
        for j in range(1, len(h) + 1):
            current[j] = min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (r[i - 1] != h[j - 1]))
        previous = current
    return previous[-1], len(r)
