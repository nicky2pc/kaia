"""
The predictor and the joint of the RNNT model in numpy: the most probable text by the frames of the encoder, and how probable
the same audio is with other words in the place of a part of this text.
"""
from dataclasses import dataclass
import numpy as np


class Transducer:
    """The predictor (LSTM) and the joint of the RNNT model"""
    def __init__(self, weights: dict[str, np.ndarray]):
        lstm = 'decoder.prediction.dec_rnn.lstm'
        self.embedding = weights['decoder.prediction.embed.weight']
        self.blank = len(self.embedding) - 1
        self.layers = []
        while f'{lstm}.ih_l{len(self.layers)}.weight' in weights:
            i = len(self.layers)
            self.layers.append((
                weights[f'{lstm}.ih_l{i}.weight'].T,
                weights[f'{lstm}.hh_l{i}.weight'].T,
                weights[f'{lstm}.ih_l{i}.bias'] + weights[f'{lstm}.hh_l{i}.bias'],
            ))
        self.projection = weights['joint.pred.weight'].T, weights['joint.pred.bias']
        self.head = weights['joint.joint_net.2.weight'].T, weights['joint.joint_net.2.bias']

    def start(self):
        zero = np.zeros((len(self.layers), 1, len(self.layers[0][1])), np.float32)
        return self.predict([self.blank], (zero, zero))

    def predict(self, tokens: list[int], state):
        """One step of the LSTM for a batch: its output for the joint and the new state"""
        x, (h, c) = self.embedding[tokens], state
        new_h, new_c = np.empty_like(h), np.empty_like(c)
        for i, (from_input, from_state, bias) in enumerate(self.layers):
            gates = x @ from_input + h[i] @ from_state + bias
            input_gate, forget_gate, cell, output_gate = np.split(gates, 4, axis=1)
            new_c[i] = _sigmoid(forget_gate) * c[i] + _sigmoid(input_gate) * np.tanh(cell)
            x = new_h[i] = _sigmoid(output_gate) * np.tanh(new_c[i])
        return x @ self.projection[0] + self.projection[1], (new_h, new_c)

    def recognize(self, frames: np.ndarray) -> 'Heard':
        """The greedy decoding, as in the recognizer"""
        text, steps, likely = [], [self.start()], np.full(len(self.embedding), -np.inf, np.float32)
        for frame in frames:
            for _ in range(10):  # tokens in one frame until the blank, which goes to the next one; the recognizer allows no more of them
                p = _log_softmax(np.maximum(frame + steps[-1][0][0], 0) @ self.head[0] + self.head[1])
                likely = np.maximum(likely, p)
                token = int(p.argmax())
                if token == self.blank:
                    break
                text.append(token)
                steps.append(self.predict([token], steps[-1][1]))
        return Heard(frames, text, steps, likely)


@dataclass
class Heard:
    """The frames of the encoder and what is recognized in them"""
    frames: np.ndarray
    text: list[int]  # the tokens
    steps: list[tuple]  # the outputs and the states of the predictor before each token of the text and after the last one
    likely: np.ndarray  # for each token of the model, its highest log-probability on the way


class TextScorer:
    """
    How much less probable the text becomes for the same audio, if a word stands in the place of some of its tokens: the full
    probabilities of RNNT, over all the alignments. The beginning and the ending of the text are computed once, so a word costs only
    its own tokens and the next one; for that, the predictor goes on after this next token as after the same token of the text.
    """
    LIKELY_TOKENS = 300  # the probabilities are normalized over so many tokens and the tokens of the words

    def __init__(self, transducer: Transducer, heard: Heard, words: list[list[int]]):
        """`words` are the tokens of all the words that will be scored"""
        self.transducer, self.heard = transducer, heard
        text, n = heard.text, len(heard.text)
        columns = np.unique([*np.argsort(-heard.likely)[:self.LIKELY_TOKENS], transducer.blank, *text, *(token for word in words for token in word)])
        self.place = {int(token): i for i, token in enumerate(columns)}
        self.blank = self.place[transducer.blank]
        self.head = transducer.head[0][:, columns], transducer.head[1][columns]
        self.following = [self.place[token] for token in (*text, transducer.blank)]  # the audio ends with a blank in its last frame

        # `begun[u, t]`: the first u tokens of the text are said by the frame t; `ended[u, t]`: the rest is said from it on
        self.p = self._joint(np.concatenate([out for out, _ in heard.steps]))
        blank = self.p[:, :, self.blank]
        self.begun, self.ended = np.empty((n + 1, len(heard.frames))), np.full((n + 2, len(heard.frames)), -np.inf)
        self.begun[0] = _blanks_before(blank[:1])[0]
        for u in range(n):
            self.begun[u + 1] = _stay((self.begun[u] + self.p[u, :, self.following[u]])[None], blank[u + 1:u + 2])[0]
        self.ended[n + 1, -1] = 0
        for u in range(n, -1, -1):
            before = _blanks_before(blank[u:u + 1])[0]
            self.ended[u] = np.logaddexp.accumulate((before + self.p[u, :, self.following[u]] + self.ended[u + 1])[::-1])[::-1] - before
        self.probability = float(self.ended[0, 0])  # the logarithm of the probability of the text

    def losses(self, words: list[tuple[list[int], int, int, float]]) -> list[float]:
        """
        For the tokens of a word and the tokens [start, stop) of the text that it replaces: the difference of the log-probabilities
        of the text without the word and with it. The last number is the greatest loss of interest: a greater one may be infinite.
        There must be a word, and it must have a token.
        """
        # The words go token by token, all of them at once. The rows are their different beginnings (the start and the tokens),
        # so the grammatical forms of a word share most of the work
        stops, greatest, result = {}, {}, {}
        for word, start, stop, loss in words:
            stops.setdefault((start, *word), set()).add(stop)
            for length in range(1, len(word) + 1):
                beginning = (start, *word[:length])
                greatest[beginning] = max(loss, greatest.get(beginning, loss))
        rows = [key for key in greatest if len(key) == 2]
        starts, tokens = np.array([(start, self.place[token]) for start, token in rows]).T
        said = self.begun[starts] + self.p[starts, :, tokens]
        state = tuple(np.concatenate([self.heard.steps[start][1][k] for start in starts], 1) for k in range(2))
        while True:
            # A word is not more probable than its beginning
            possible = np.logaddexp.reduce(said, axis=1) >= self.probability - np.array([greatest[key] for key in rows])
            rows, said, state = [key for key, keep in zip(rows, possible) if keep], said[possible], tuple(s[:, possible] for s in state)
            if len(rows) == 0:
                return [result.get((start, stop, *word), np.inf) for word, start, stop, _ in words]
            out, state = self.transducer.predict([key[-1] for key in rows], state)
            p = self._joint(out)
            said = _stay(said, p[:, :, self.blank])
            for i, key in enumerate(rows):
                for stop in stops.get(key, ()):
                    with_word = np.logaddexp.reduce(said[i] + p[i, :, self.following[stop]] + self.ended[stop + 1])
                    result[key[0], stop, *key[1:]] = self.probability - float(with_word)
            index = {key: i for i, key in enumerate(rows)}
            rows = [key for key in greatest if key[:-1] in index]
            before, tokens = np.array([(index[key[:-1]], self.place[key[-1]]) for key in rows], int).reshape(-1, 2).T
            said, state = said[before] + p[before, :, tokens], tuple(s[:, before] for s in state)

    def _joint(self, outs: np.ndarray) -> np.ndarray:
        """The log-probabilities of the tokens in each frame for each output of the predictor"""
        return _log_softmax(np.maximum(self.heard.frames + outs[:, None], 0) @ self.head[0] + self.head[1])


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


def _log_softmax(x):
    x = x - x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def _blanks_before(blank: np.ndarray) -> np.ndarray:
    """The log-probability of the blanks in all the frames before this one"""
    return np.concatenate([np.zeros((len(blank), 1)), blank.cumsum(1)[:, :-1]], 1)


def _stay(entered: np.ndarray, blank: np.ndarray) -> np.ndarray:
    """The log-probability of the state at the frame t: it was entered at some frame up to t, then only blanks"""
    blanks = _blanks_before(blank)
    return np.logaddexp.accumulate(entered - blanks, axis=1) + blanks
