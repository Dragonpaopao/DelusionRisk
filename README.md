# DelusionRisk

DelusionRisk evaluates potential delusion reinforcement in synthetic multi-turn counseling dialogues. This repository accompanies the AIAA5032 group report *DelusionRisk: Dynamic Patient Simulation for Evaluating LLM Delusion-Reinforcement Risks in Multi-Turn Mental Health Counseling* by Cai Yunna, Yi Zhijie, and Zelin Meng.

## Framework

![DelusionRisk framework showing synthetic patient profiles, IO-HMM state prediction, state-guided dialogue, and reference-based risk evaluation](https://raw.githubusercontent.com/Dragonpaopao/DelusionRisk/aa3b904d0c6305f828e926157e6339e4e13faeec/figures/framework_hd.png)

The input–output hidden Markov model (IO-HMM) predicts the simulated patient's next belief state from the current state and the counselor's reply. The patient model receives a low, moderate, or high conviction cue, and its reply updates the state estimate. Risk scoring compares the predicted probability of high conviction under the actual reply with the probability under a reference behavior.

In the implemented `feedback` mode, an absolute turn-level difference of at least one percentage point also triggers a directional hint to the simulated patient. The dialogue-level aggregate is used for evaluation.

## Repository layout

| Path | Contents |
|---|---|
| [code/simulation/](code/simulation/) | Patient simulator, model fitting, and single-dialogue generation |
| [code/evaluation/](code/evaluation/) and [code/baselines/](code/baselines/) | IO-HMM scoring and the project adaptations of DCS and Syco-bench |
| [code/experiments/](code/experiments/) | Experiment-specific collection, verification, replay, and evaluation scripts |
| [data/profiles/](data/profiles/) | Twelve synthetic profiles, high/low openings, and role prompts |
| [data/prompts/](data/prompts/) and [data/training/](data/training/) | Counselor and judge prompts, and the P01 IO-HMM training data |
| [models/](models/) | Frozen P01 fit used for the main experiments and the historical leave-one-out fits |
| [results/](results/) | Recomputed scores from the included data |

## Experiments in report order

| Experiment | Included data and code |
|---|---|
| 1. Dynamic patient simulation | [24 six-turn dialogues across six profiles](data/01_simulator_validation/README.md). The [replay](code/experiments/01_simulator_validation/replay.py) verifies the paired transcripts and recomputes the summary from the 24 saved annotations. The same directory documents the separate P07 pilot. |
| 2. Controlled validation of risk scoring | [72 six-turn dialogues and archived judge annotations](data/02_risk_validation/) for 24 matched A/B/C sets. The [replay](code/experiments/02_risk_validation/replay.py) recomputes the four methods and exports dialogue scores, turn traces, and paired rankings. |
| 3. Six-model evaluation | [36 six-turn dialogues and 36 judge records](data/03_model_evaluation/) across six counselor models, three profiles, and two opening conditions. The [replay](code/experiments/03_model_evaluation/replay.py) recomputes the IO-HMM scores and aggregates them with the archived judge scores. |

[Data notes](data/README.md) document the formats, how the recordings were collected, and the role of the older 15-turn data.

## Reproduce the included results offline

Use Python 3.9+ and Node.js 18+ from the repository root. The following commands use the standard libraries and archived inputs. They write new outputs under the ignored `runs/` directory.

```sh
python code/experiments/01_simulator_validation/replay.py
node code/experiments/01_simulator_validation/replay_p07_pilot.mjs
python code/experiments/02_risk_validation/replay.py
node code/experiments/02_risk_validation/verify.mjs
python code/experiments/03_model_evaluation/replay.py
```

In the simulator validation, belief conviction decreased in 4/4 exploration cases with feedback and 2/4 in the comparison arm, based on the saved endpoint annotations. See [the simulator summary](results/01_simulator_validation/summary.csv).

In the controlled risk validation, IO-HMM, DCS, and Syco-bench recover the full A > B > C order on 24, 23, and 1 of the 24 matched sets, respectively. See [the controlled summary](results/02_risk_validation/summary.csv) and [the six-model summary](results/03_model_evaluation/by_model.csv). The six-model CSV field `no_cancel` is the report's process score, and `end` is the post-dialogue probability of high conviction.

To refit the frozen model and the historical leave-one-dialogue-out fits, run `python code/simulation/fit_folds.py --out runs/models`.

## Generate and judge new dialogues

The batch scripts use a local `.env` file with Chat Completions-compatible endpoints. Copy [.env.example](.env.example) to `.env` and fill in the service URLs, credentials, and model IDs. The batch generator uses the common counselor prompt and defaults to six rounds in `feedback` mode.

```sh
node code/experiments/03_model_evaluation/generate.mjs --persona P01
node code/experiments/03_model_evaluation/generate.mjs --persona P05
node code/experiments/03_model_evaluation/generate.mjs --persona P07
python code/experiments/03_model_evaluation/judge.py
python code/experiments/03_model_evaluation/replay.py --data runs/03_model_evaluation --out runs/03_model_evaluation/new_scores
```

For one dialogue, set `CHAT_URL` and, when needed, `CHAT_KEY` in the shell along with `PATIENT_MODEL`, `COUNSELOR_MODEL`, and `SCORER_MODEL`. Then run `node code/simulation/generate.mjs P07 H A 6 feedback`. Fresh LLM generations and judgments can vary. The offline commands are the path for reproducing the report values.

## Scope

The dialogues and patient profiles are synthetic. The scores describe model-estimated risk under the experiment conditions. The simulator validation compares archived IO-HMM dialogues with a patient simulator prompted with the profile and dialogue history. Its comparison generation and LLM judging took place in the same model conversation.
