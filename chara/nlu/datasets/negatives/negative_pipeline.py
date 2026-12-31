import re
from chara.common import Chara, CaseCollection
from chara.common.llm import BulletPointDivider, LLMRequest
from .negative_case import NegativeCase, OptionNegativeCase


# Small models number the phrases and add the translations: `15. Ich habe Hunger." (I'm hungry.)`
_NUMBERING = re.compile(r'^\d+[.)]\s*')
_TRANSLATION = re.compile(r'\s*\([^()]*\)\s*$')


class NegativePipeline:
    """Phrases that are not commands to the assistant: each case asks the LLM for a list of them."""
    def __init__(self, request: LLMRequest[NegativeCase, str]):
        self.request = request

    def _strip(self, case: NegativeCase, text: str) -> str:
        text = _NUMBERING.sub('', text.strip())
        text = _TRANSLATION.sub('', text)
        return text.strip().strip('"').strip()

    def _generate(self, cases: list) -> CaseCollection:
        """A case for each phrase"""
        request = (self.request
                   .edit()
                   .parse(self._strip, BulletPointDivider())
                   .assign('phrase')
                   .to_request())
        pipe = request.create_brainbox_pipeline()
        return Chara.call(pipe)(CaseCollection(cases))

    def __call__(self, cases: list[NegativeCase]) -> list[str]:
        seen = set()
        phrases = []
        for case in self._generate(cases).raise_if_all_errors().successes:
            text = case.phrase
            if text and text not in seen:
                seen.add(text)
                phrases.append(text)
        return phrases


class OptionNegativePipeline(NegativePipeline):
    """
    Phrases with an option of the commands, or about the same thing as a command, that are none of these commands.
    The variable stands in the place of the option.
    """
    def _strip(self, case: OptionNegativeCase, text: str) -> str:
        text = super()._strip(case, text).replace('`', '').strip(' "“”„«»')
        # LLMs translate the name of the variable
        return re.sub(r'\{+[^{}]*\}+', case.variable, text) if case.variable else text

    def __call__(self, cases: list[OptionNegativeCase]) -> list[OptionNegativeCase]:
        cases = self._generate(cases).raise_if_any_error().cases
        # Small models forget the variable, or write it twice, or write one where they were asked for a real name
        return [case for case in cases if (case.phrase.count(case.variable) == 1 if case.variable else '{' not in case.phrase)]
