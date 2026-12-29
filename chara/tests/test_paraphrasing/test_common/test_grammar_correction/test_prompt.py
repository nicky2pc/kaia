from chara.paraphrasing.common import GrammarCorrection
from chara.common.llm import BrainBoxLLMEngine, LLMSetup
from grammatron import Template, CardinalDub, OptionsDub, PluralAgreement
from unittest import TestCase


class GrammarCorrectionPromptTestCase(TestCase):
    def _make_case(self, template):
        return GrammarCorrection([template]).prepare().cases[0]

    def _get_prompt(self, case):
        pipeline = GrammarCorrection.Pipeline(LLMSetup(BrainBoxLLMEngine(), 'test'))
        return pipeline.request.build_prompt(case)

    def test_russian_template_uses_russian_prompt(self):
        options = OptionsDub(['банан', 'яблоко']).as_variable('fruit')
        template = Template(ru=f"Я съел {PluralAgreement(CardinalDub().as_variable('amount'), options)}")
        prompt = self._get_prompt(self._make_case(template))
        self.assertIn('учитель русского языка', prompt)

    def test_german_template_uses_german_prompt(self):
        template = Template(de=f"Ich gehe in {OptionsDub(['bathroom', 'living room']).as_variable('room')}")
        prompt = self._get_prompt(self._make_case(template))
        self.assertIn('Deutschlehrer', prompt)

    def test_answers_that_the_german_prompt_offers_are_accepted(self):
        case = self._make_case(Template(de=f"Ich gehe in {OptionsDub(['Küche']).as_variable('room')}"))
        prompt = self._get_prompt(case)
        for casus in ('Nominativ', 'Genitiv', 'Dativ', 'Akkusativ'):
            for article in ('kein', 'unbestimmter', 'bestimmter'):
                self.assertIn(f'{casus} (', prompt)
                self.assertIn(f'`{article}`', prompt)
                case.grammar_model.apply({'grammar': {'{room}': {'Kasus': casus, 'Artikeltyp': article}}})
