import json
from datetime import datetime
from pathlib import Path
from grammatron import Template
from chara.common import Chara, CasePrioritization
from chara.paraphrasing.common import Paraphrase
from chara.nlu.datasets.text_dataset import TextDatasetPipeline, TextDatasetCase, TextDatasetFingerprint, TextDatasetPrioritization
from .common import default_ultimate_nlu_folder, LANGUAGES


MOODS = (
    'User speaks neutrally and clearly',
    'User speaks quickly and briefly, no filler words',
    "User is angry because of the previous unsuccessful attempts, speaks accordingly",
    "User is in a good mood and speaks with assistant as if it was a real person",
    'User tells what is going on or why they need it, and gives the command in the same breath',
    'User says what they need in their own words, not in those of the command: with other verbs, with idioms, or by a question '
    'that the command answers',
    'User does not command, but says what they want or need to have or to happen',
    'User adds a detail that the command has no words for: what it is about, what it is for, for which day it is, '
    'or what to do then, but no names',
)


def create_dataset(
        templates: list[Template],
        model: str = 'mistral-small',
        variants_count: int = 5,
        folder: Path | None = None,
        languages: tuple[str, ...] = LANGUAGES,
        moods: tuple[str, ...] = MOODS,
        strategy: CasePrioritization.Strategy = CasePrioritization.Strategy.only_new,
        budget: int | None = None,
) -> Path:
    """
    Paraphrases `templates` in all `languages` and `moods` into a new run in `folder`/positives (or resumes the last run if it is unfinished).
    The run takes at most `budget` cases (no limit if None), chosen by `strategy` against what the finished runs already have:
    `only_new` takes only the combinations of template, language and mood that are not there yet, `expand` adds to the least covered ones.
    If the run fails, it goes on the next time, but with the same answers of the LLM: if they are of no use, delete the run.
    Then rebuilds `folder`/dataset.json from what all the finished runs have for these templates, as they are now, and `languages`:
    the templates without parameters go as they are, the others get `variants_count` variants with random values.
    Returns the path to dataset.json.
    """
    if folder is None:
        folder = default_ultimate_nlu_folder()
    positives_folder = folder/'positives'

    runs = sorted(p for p in positives_folder.iterdir() if p.is_dir()) if positives_folder.is_dir() else []
    if len(runs) > 0 and not Chara.from_folder(runs[-1]).has_result:
        run = runs[-1]
    else:
        run = positives_folder/('$' + datetime.now().isoformat())

    cases = Paraphrase([
        TextDatasetCase(template, language, mood)
        for mood in moods
        for language in languages
        for template in templates
    ]).prepare()
    commands = {_command(case.to_fingerprint()) for case in cases.cases}
    if budget is None:
        budget = len(cases.cases)
    prioritization = TextDatasetPrioritization(positives_folder, strategy, budget)
    Chara.start(run)
    cases = Chara.call(TextDatasetPipeline(model, prioritization))(cases)
    print(f'{len(cases)} templates in {run}')

    all_cases = []
    for run in sorted(p for p in positives_folder.iterdir() if p.is_dir()):
        run_folder = Chara.from_folder(run)
        if run_folder.has_result:
            all_cases.extend(case for case in run_folder.result if _command(case.to_fingerprint()) in commands)
        else:
            print(f'Skipped unfinished run {run}')

    for name, language, phrases in sorted(commands - {_command(case.to_fingerprint()) for case in all_cases}):
        print(f'WARNING: {name} has nothing in `{language}` for {phrases}')
    records = TextDatasetPipeline.export(all_cases, variants_count)
    dataset_path = folder/'dataset.json'
    dataset_path.write_text(json.dumps(records, indent=2, ensure_ascii=False))
    print(f'{len(records)} records from {len(all_cases)} templates in {dataset_path}')
    return dataset_path


def _command(fingerprint: TextDatasetFingerprint) -> tuple[str, str, tuple[str, ...]]:
    return fingerprint.template_name, fingerprint.language, fingerprint.phrases
