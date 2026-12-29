import json
from functools import lru_cache
from pathlib import Path
import numpy as np
from onnxruntime import InferenceSession, SessionOptions
from tokenizers import Tokenizer


class DecimaDecider:
    """
    The encoder reads the question with the text, and with each of the answers. Then the scorer compares the text with the answers.
    So the answers can be kept for the next text with the same question.
    """
    def __init__(self, folder: Path):
        options = SessionOptions()
        # The threads that have nothing to do would not let other programs use the processor
        options.add_session_config_entry('session.intra_op.allow_spinning', '0')
        self.encoder, self.scorer = (
            InferenceSession(folder/name, options, providers=['CPUExecutionProvider']) for name in ('encoder', 'scorer')
        )
        self.config = json.loads((folder/'config').read_text())
        self.tokenizer = Tokenizer.from_file(str(folder/'tokenizer'))
        self.tokenizer.no_padding()
        self.tokenizer.enable_truncation(self.config['max_state_tokens'])
        self.read_answers = lru_cache(maxsize=1000)(self._read_answers)

    def decide(self, text: str, question: str, answers: list[str]) -> dict[str, float]:
        """See IDecima.decide"""
        states, mask = self._encode([f'{question}\n{text}'])
        answer_states, answer_mask = self.read_answers(question, tuple(answers))
        scores = self.scorer.run(['scores'], dict(state_h=states, state_mask=mask, choice_h=answer_states, choice_mask=answer_mask))[0]
        scores = scores / self.config['temperature']
        weights = np.exp(scores - scores.max())
        return {answer: float(weight / weights.sum()) for answer, weight in zip(answers, weights)}

    def _read_answers(self, question: str, answers: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
        return self._encode([self._join(question, answer) for answer in answers])

    def _join(self, question: str, answer: str) -> str:
        """The end of a long question is cut off, but not the answer"""
        words, text = question.split(), f'{question} {answer}'
        while len(words) > 0 and len(self.tokenizer.encode(text).ids) > self.config['max_choice_tokens']:
            words.pop()
            text = f"{' '.join(words)} … {answer}"
        return text

    def _encode(self, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        rows = [self.tokenizer.encode(text).ids for text in texts]
        ids, mask = np.zeros((2, len(rows), max(map(len, rows))), np.int64)
        for i, row in enumerate(rows):
            ids[i, :len(row)], mask[i, :len(row)] = row, 1
        return self.encoder.run(None, dict(input_ids=ids, attention_mask=mask))[0], mask
