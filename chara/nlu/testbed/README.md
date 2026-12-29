# NLU testbed

A page with a microphone and a chat, to try the commands of `intents.py`. Each phrase gets a report: what was heard,
how probable the commands are, and how long it took.

## How a recording becomes a command

1. `GigaAM` writes the recording as a text in each language. It also looks for the options of the commands (names, rooms)
   that sound like a part of the text, so a new name does not need any training.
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

The report in the chat ends with the name of the recording. Copy this file from `data/nlu-testbed/brainbox/cache` to
`nlu_testbed/recordings` of the content folder, and add the right answer to `recordings.json` there:

```json
[
  {"file": "1.wav", "language": "en", "intent": "TestbedIntents.call", "values": {"person": "Naruto"}},
  {"file": "2.wav", "language": "de", "intent": "none"}
]
```
