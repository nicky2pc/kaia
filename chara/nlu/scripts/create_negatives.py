import hashlib
import json
from datetime import datetime
from pathlib import Path
from grammatron import Template
from chara.common import Chara
from chara.common.llm import BrainBoxLLMEngine, LLMSetup
from chara.nlu.datasets.negatives import (
    NegativeCase, NegativePipeline, OptionNegativeCase, OptionNegativePipeline, create_negative_request, create_option_negative_request,
)
from .common import default_ultimate_nlu_folder, short_run, LANGUAGES, OPTION_NEGATIVES


def create_negatives(
        model: str = 'mistral-small',
        languages: tuple[str, ...] = LANGUAGES,
        batches_per_language: int = 5,
        folder: Path | None = None,
) -> Path:
    """
    Asks the LLM for phrases that are not commands, `batches_per_language` lists of them per language,
    in a new run in `folder`/negatives (or resumes the last run if it is unfinished),
    then rebuilds `folder`/negatives.txt from all the finished runs.
    The slots model learns to answer them with `intent: none`, and Chroma not to take them for commands. Returns the path to negatives.txt.
    """
    if folder is None:
        folder = default_ultimate_nlu_folder()
    negatives_folder = folder/'negatives'

    runs = sorted(p for p in negatives_folder.iterdir() if p.is_dir()) if negatives_folder.is_dir() else []
    if len(runs) > 0 and not Chara.from_folder(runs[-1]).has_result:
        run = runs[-1]
    else:
        run = negatives_folder/('$' + datetime.now().isoformat())

    cases = [NegativeCase(language, index) for language in languages for index in range(batches_per_language)]
    pipeline = NegativePipeline(create_negative_request(LLMSetup(BrainBoxLLMEngine(), model)))
    with short_run(run):
        phrases = Chara.call(pipeline)(cases)
    print(f'{len(phrases)} negatives in {run}')

    all_phrases = []
    for run in sorted(p for p in negatives_folder.iterdir() if p.is_dir()):
        run_folder = Chara.from_folder(run)
        if run_folder.has_result:
            all_phrases.extend(run_folder.result)
        else:
            print(f'Skipped unfinished run {run}')

    all_phrases = list(dict.fromkeys(all_phrases))
    negatives_path = folder/'negatives.txt'
    negatives_path.write_text('\n'.join(all_phrases))
    print(f'{len(all_phrases)} negatives in {negatives_path}')
    return negatives_path


def create_option_negatives(
        templates: list[Template],
        model: str = 'mistral-small',
        languages: tuple[str, ...] = LANGUAGES,
        folder: Path | None = None,
) -> Path:
    """
    Asks the LLM for phrases that have an option of a command, but are not commands: "where can I buy {dish}" for "how to cook {dish}",
    and for phrases about the same thing as each command: "turn off the light" for "turn on the light".
    The classifiers of Chroma and the slots model learn from them to tell the commands from the other phrases about the same things.
    Each variable and each command in each language has a run of its own in `folder`/option-negatives/<hash of the model and the prompts>,
    so only the variables whose commands have changed are asked about again. The prompts about a command name the other commands,
    so all of these are asked again if any command has changed. Returns the path to `folder`/option-negatives.json.
    """
    if folder is None:
        folder = default_ultimate_nlu_folder()
    request = create_option_negative_request(LLMSetup(BrainBoxLLMEngine(), model))
    phrases = []
    for cases in OptionNegativeCase.create(templates, languages):
        questions = json.dumps([model, *map(request.build_prompt, cases)])
        run = folder/'option-negatives'/hashlib.sha256(questions.encode('utf-8')).hexdigest()[:16]
        with short_run(run):
            phrases.extend(dict(text=case.phrase, language=case.language) for case in Chara.call(OptionNegativePipeline(request))(cases))
    path = folder/OPTION_NEGATIVES
    path.write_text(json.dumps(phrases, indent=2, ensure_ascii=False))
    print(f'{len(phrases)} phrases in {path}')
    return path
