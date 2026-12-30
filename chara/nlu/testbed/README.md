# NLU testbed

A page with a microphone and a chat, to try the commands of `intents.py`. Each phrase gets a card: the command with its values,
how long it took, and the text that was heard. "Technical details" has the rest: all the texts and how probable the commands are.

## How a recording becomes a command

1. `GigaAM` writes the recording as a text in each language. It also looks for the options of the commands (names, rooms)
   that sound like a part of the text, so a new name does not need any training. It listens while you speak and works in the
   pauses, so the text is there soon after you stop.
2. `Chroma` compares the texts with the phrases of each command, and with the phrases that are not commands.
3. `Decima` answers if the user really wants this command. "I called Anna" is not a request.
4. The slots model reads the other variables, such as the number of minutes.

`GigaAMSTTService` asks the first one, `NLUService` asks the others and weighs the answers.

## Order of work

| Script | What it does | When |
|---|---|---|
| `training.py` | writes the phrases with an LLM, trains the models | a command is new, or its phrases have changed |
| `run_inference_brainbox.py` | starts the BrainBox of the testbed, instead of the research one | before the two scripts below |
| `run_testbed.py` | installs the deciders and opens the page | set `deploy_models=True` after each training |
| `run_evaluation.py` | recognizes your recordings with the deployed models and prints the mistakes | to compare before and after |

On a new machine, start `run_inference_brainbox.py` and `run_testbed.py` first: this installs the deciders that the training needs too.
Only Ollama with the model `mistral-small`, which writes the phrases, has to be installed separately.

`create_negatives` in `training.py` is commented out, because each call adds more phrases that are not commands. Run it at least once.

Everything is in `nlu_testbed` of the content folder: `dataset.json`, `option-negatives.json`, `negatives.txt`, and the models with
the training report in `$training`.

For Kaia itself, `kaia/run_nlu.py --generate` does it all: writes the phrases, trains and deploys the models, and starts Kaia.

## Your recordings

Press "Correct" or "Incorrect" on the card of a phrase. "No command" may be correct too. For a wrong answer you can also give the right one.
The recording goes to `nlu_testbed/recordings` of the content folder, and the answer to `recordings.json` there:

```json
[
  {
    "file": "1.wav", "intent": "TestbedIntents.call", "values": {"person": "Naruto"},
    "recognized": {"text": "Coal Narota.", "intent": "none", "values": {}}
  }
]
```

`intent` is `none` if the phrase is not a command, and `null` if it was recognized wrong and you have not given the right answer.
`run_evaluation.py` skips the latter. Add `"language": "en"` by hand to count the languages apart.
