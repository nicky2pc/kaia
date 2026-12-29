import random
import re
from chara.paraphrasing.common import Paraphrase, ParsedTemplate, generate_values_for_variables
from chara.paraphrasing.common.template_paraphrasing.parsed_template import EXAMPLES_PER_FRAGMENT
from dataclasses import dataclass, replace
from pathlib import Path
from brainbox.deciders import Ollama
from grammatron import Template, OptionsDub, OrdinalDub, VariableDub
from chara.common import Chara, CaseCollection, CasePrioritization
from chara.common.llm import BrainBoxLLMEngine, LLMSetup

# How an ordinal is written with digits, "the alarm number 5", and what the noun after it looks like: in German, it has a capital
# letter, and in the other languages, a word of three letters is more often a preposition
_NOUN = r'(?!please|from|пожалуйста)\w{4,}'
NUMBER = {'en': ('number', _NOUN), 'de': ('Nummer', r'[A-ZÄÖÜ]\w+'), 'ru': ('номер', _NOUN)}
# The German prepositions that have an article in them
CONTRACTIONS = {
    'im': 'in dem', 'ins': 'in das', 'am': 'an dem', 'ans': 'an das', 'beim': 'bei dem', 'vom': 'von dem', 'zum': 'zu dem', 'zur': 'zu der',
}


@dataclass(frozen=True)
class TextDatasetFingerprint:
    template_name: str
    variables_tag: str
    language: str
    mood: str
    phrases: tuple[str, ...]  # of the template: if they are changed, the old paraphrases are not of this command any more


class TextDatasetCase(Paraphrase.Case):
    def __init__(self, template: Template, language: str, mood: str):
        super().__init__(template, language)
        self.mood = mood

    def to_fingerprint(self) -> TextDatasetFingerprint:
        """Needs the parsed template, so only after Paraphrase.prepare"""
        return TextDatasetFingerprint(
            self.original_template.get_name(),
            self.parsed_template.variables_tag,
            self.target_language_code,
            self.mood,
            tuple(parsed.representation for parsed in self.parsed_template.all_alternatives),
        )

    def restore_template(self, option: str) -> Template:
        """
        LLMs translate the name of the variable, "{Zimmer}", or write an example from the prompt, "Call Naruto".
        If there is only one, it is clear which
        """
        fragments = self.parsed_template.fragments
        if len(fragments) == 1 and isinstance(fragments[0].dub, VariableDub):
            variable = fragments[0]
            examples = '|'.join(re.escape(example) for example in variable.examples[:EXAMPLES_PER_FRAGMENT])
            written = r'\{+[^{}]*\}+' if '{' in option else rf'(?<![\w-])({examples})(?![\w-])'
            option = re.sub(written, variable.name, option)
        return super().restore_template(option)


def _put_number_after_noun(text: str, language: str) -> str:
    """An ordinal is before its noun, but it is not said so with a number: "the number 5 alarm" """
    number, noun = NUMBER[language]
    return re.sub(rf'\b({number} \d+) ({noun})', r'\2 \1', text)


def join_articles(text: str, language: str) -> str:
    """In "im {room}", both "im" and a German option have an article: "im dem Flur" is "im Flur", "im der Küche" is "in der Küche" """
    if language != 'de':
        return text
    return re.sub(rf'\b((?i:{"|".join(CONTRACTIONS)})) (der|die|das|dem|den)\b', _join_articles, text)


def _join_articles(match: re.Match) -> str:
    preposition = CONTRACTIONS[match[1].lower()].split()[0]
    words = f'{preposition} {match[2]}'
    words = next((contraction for contraction, full in CONTRACTIONS.items() if full == words), words)
    return words.capitalize() if match[1][0].isupper() else words


class TextDatasetPipeline:
    def __init__(self, model: str, prioritization: CasePrioritization[TextDatasetCase, TextDatasetFingerprint]):
        self.model = model
        self.prioritization = prioritization

    def __call__(self, cases: CaseCollection[TextDatasetCase]) -> list[TextDatasetCase]:
        selected = Chara.call(self.prioritization, 'prioritization')(cases).successes_collection
        if len(selected.cases) == 0:
            return []
        # If there is no such model, it fails here: the failed requests of the run are cached, and would not be repeated
        Chara.Apis.brainbox_api.execute(Ollama.new_task(parameter=self.model).question('Say "yes"'))
        setup = LLMSetup(BrainBoxLLMEngine(), self.model)
        settings = Paraphrase.Settings(
            paraphrase_request=setup.default().template(Path(__file__).parent / "template_prompt.jinja").to_request(),
            enable_words_translation=True,
            grammar_correction_attempts=3,
            words_translation_attempts=3,
            enable_options_expanding=False,
            enable_option_values_translation=False,
        )
        pipe = Paraphrase.Pipeline(settings)
        paraphrase_results = Chara.call(pipe)(selected)
        return list(paraphrase_results.successes)

    @staticmethod
    def export(cases, variants_count: int, seed: int = 0) -> list[dict]:
        # The dubs draw from the global random. The same cases must give the same dataset.json, as it is hashed
        # into the folder of the training, and the state is restored, so the seed does not affect the caller.
        state = random.getstate()
        random.seed(seed)
        try:
            return TextDatasetPipeline._export(cases, variants_count)
        finally:
            random.setstate(state)

    @staticmethod
    def _export(cases, variants_count: int) -> list[dict]:
        result = []
        for case in cases:
            intent, language = case.original_template.get_name(), case.target_language_code
            parsed = ParsedTemplate.parse_single(case.resulting_template)
            variables = parsed.variables
            # The same phrase with {the names of the variables} in the places of their options, see NluTrainingPipeline
            options = [v for v in parsed.sequence.sequence if isinstance(v, VariableDub) and isinstance(v.dub, OptionsDub)]
            marks = {v.name: OptionsDub([f'{{{v.name}}}']) for v in options}
            # The values of the options are written as the original template has them, whatever the language of the text
            original_options = {
                leaf.name: leaf.dub
                for template_dub in case.original_template.dub.dispatch.values()
                for sequence in template_dub.sequences
                for leaf in sequence.get_leaves()
                if isinstance(leaf, VariableDub) and isinstance(leaf.dub, OptionsDub)
            }
            if len(variables) == 0:
                values_instances = [{}]
            else:
                values_instances = generate_values_for_variables(list(variables), variants_count)

            for i, instance in enumerate(values_instances):
                # The recognizers write "10 minutes" as well as "ten minutes", and "the alarm number 5" as well as "the fifth alarm"
                with_digits = i % 2 == 1
                parameters = replace(case.resulting_template.get_default_parameters(), spoken=not with_digits)
                ordinals = {
                    v.name: OptionsDub({f'{NUMBER[language][0]} {instance[v.name]}': instance[v.name]})
                    for v in variables if isinstance(v.dub, OrdinalDub) and with_digits and language in NUMBER
                }
                template = case.resulting_template.substitute(**ordinals)
                pattern = template.substitute(**marks).utter({**instance, **{v.name: f'{{{v.name}}}' for v in options}})
                text, pattern = (join_articles(phrase.to_str(parameters), language) for phrase in (template.utter(instance), pattern))
                if len(ordinals) > 0:
                    text, pattern = _put_number_after_noun(text, language), _put_number_after_noun(pattern, language)
                values_description = []
                for variable in variables:
                    value = instance[variable.name]
                    dub = original_options.get(variable.name, variable.dub)
                    values_description.append(dict(
                        name=variable.name,
                        type=type(variable.dub).__name__,
                        value=dub.to_str(value)
                    ))

                result.append(dict(
                    text=text,
                    pattern=pattern,
                    options={v.name: v.to_str(instance, parameters) for v in options},  # as the text says them
                    intent=intent,
                    values=values_description,
                    language=language,
                ))

        return result
