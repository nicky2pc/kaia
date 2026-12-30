from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
import onnx
from onnx import numpy_helper
from onnxruntime import InferenceSession, RunOptions, SessionOptions
from sentencepiece import SentencePieceProcessor
from audio import log_mel, split
from spelling import has_foreign_letters
from transducer import Heard, TextScorer, Transducer
from word_search import WordSearch

# The numbers of the languages in the input of the encoder
LANGUAGES = (
    'auto', 'ru', 'en', 'kk', 'ky', 'uz', 'be', 'fr', 'es', 'ba', 'ka', 'hy', 'ro', 'tk', 'az', 'tg', 'de', 'it', 'nl', 'pl', 'pt', 'tt',
)
LANGUAGE_SLOTS = 32  # the rest of them are not used


@dataclass
class _Version:
    """One of the texts of the same audio"""
    languages: list[str] = field(default_factory=list)  # it is heard so in all of them
    log_probability: float = -np.inf  # the highest one
    parts: list[Heard] = field(default_factory=list)


class GigaAMRecognizer:
    def __init__(self, folder: Path):
        options = SessionOptions()
        # The threads that have nothing to do would not let other programs use the processor
        options.add_session_config_entry('session.intra_op.allow_spinning', '0')
        self.encoder = InferenceSession(folder/'encoder', options, providers=['CPUExecutionProvider'])
        self.tokenizer = SentencePieceProcessor(model_file=str(folder/'tokenizer'))
        self.transducer = read_transducer(folder/'decoder', folder/'joint')
        self.tokens = [self.tokenizer.id_to_piece(i) for i in range(self.tokenizer.get_piece_size())]
        self.word_search = WordSearch(self.tokenizer, self.transducer)

    def recognize(
            self, samples: np.ndarray, languages: list[str], words: list[str], phrases: dict[str, list[str]],
            options: RunOptions | None = None,
    ) -> list[dict]:
        """See IGigaAM.transcribe"""
        unknown = [language for language in languages if language not in LANGUAGES]
        if len(unknown) > 0:
            raise ValueError(f'Unknown languages {unknown}, expected some of {LANGUAGES}')
        # An unclear short phrase would be written in the Georgian or Armenian letters
        forbidden = [i for i, token in enumerate(self.tokens) if has_foreign_letters(token, languages)]
        versions: dict[str, _Version] = {}
        for language, *encoded in zip(languages, *(self._encode(part, languages, options) for part in split(samples))):
            parts = [self.transducer.recognize(frames, forbidden) for frames in encoded]
            text = ' '.join(' '.join(self.tokenizer.decode(part.text) for part in parts).split())
            version = versions.setdefault(text, _Version())
            version.languages.append(language)
            # The only text has nothing to be compared with
            log_probability = sum(TextScorer(self.transducer, part, []).log_probability for part in parts) if len(languages) > 1 else 0
            if log_probability > version.log_probability:
                version.log_probability, version.parts = log_probability, parts
        versions.pop('', None)  # nothing is often heard in the languages that are not spoken
        ordered = sorted(versions.items(), key=lambda item: -item[1].log_probability)
        shares = np.exp([version.log_probability - ordered[0][1].log_probability for _, version in ordered])
        return [
            dict(
                text=text, languages=version.languages, probability=float(share / shares.sum()),
                # A recording of several parts is too long for the search
                found=self.word_search.find(version.parts[0], words, phrases) if len(version.parts) == 1 else None,
            ) for (text, version), share in zip(ordered, shares)
        ]

    def _encode(self, samples: np.ndarray, languages: list[str], options: RunOptions | None) -> list[np.ndarray]:
        """The frames of the encoder for each of the languages"""
        features = np.repeat(log_mel(samples)[None], len(languages), axis=0)
        encoded, lengths = self.encoder.run(['encoded', 'encoded_len'], dict(
            audio_signal=features, length=np.full(len(languages), features.shape[2]),
            language_vector=np.eye(LANGUAGE_SLOTS, dtype=np.float32)[[LANGUAGES.index(language) for language in languages]],
        ), options)
        return [frames[:, :length].T for frames, length in zip(encoded, lengths)]


def read_transducer(decoder: Path, joint: Path) -> Transducer:
    weights, nodes = _read_graph(decoder)
    (lstm,) = [node for node in nodes if node.op_type == 'LSTM']
    # ONNX has two biases in one, and its own order of the gates
    input_gate, output_gate, forget_gate, cell = np.split(weights[lstm.input[3]].reshape(2, -1).sum(axis=0), 4)
    of_lstm = weights['lstm.weight_ih_l0'].T, weights['lstm.weight_hh_l0'].T, np.concatenate([input_gate, forget_gate, cell, output_gate])
    embedding = weights['embed.weight']
    weights, nodes = _read_graph(joint)
    encoder, predictor, head = (weights[node.input[1]] for node in nodes if node.op_type == 'MatMul')
    return Transducer(
        (encoder, weights['enc.bias']), embedding, of_lstm, (predictor, weights['pred.bias']), (head, weights['joint_net.1.bias']),
    )


def _read_graph(path: Path) -> tuple[dict[str, np.ndarray], list]:
    """The weights by their names, and the nodes"""
    graph = onnx.load(path).graph
    return {weight.name: numpy_helper.to_array(weight) for weight in graph.initializer}, graph.node
