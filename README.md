# When should an agent refresh a tool result?

A timing experiment on [TicToc](https://github.com/chengez/TicToc) from Cheng et al., [Your LLM Agents are Temporally Blind](https://aclanthology.org/2026.findings-acl.1848/).

**A 10-minute rule and a 60-minute rule agree on every row.** Measuring from the last tool response to the final user message, the largest age below 10 minutes was 363 seconds. The next observed age was 3,603 seconds. This gap appears across all 5,592 raw examples, before filtering for label agreement.

Any cutoff greater than 363 and at most 3,603 seconds gives identical decisions under this rule. The benchmark therefore cannot tell us which cutoff in that interval works best. The gap alone does not explain the high agreement with human labels.

## Does the type of tool help?

| Evaluation | Rows | Fixed balanced accuracy | Adaptive balanced accuracy |
| --- | ---: | ---: | ---: |
| Leave one training scenario out, pooled | 1,947 | 93.57% | 93.57% |
| Official test split, 26 scenarios | 1,069 | 96.28% | 96.28% |

Both groups learned the same cutoff. On the test split each rule correctly predicted 387 tool calls and 636 direct answers. Both predicted 40 unnecessary calls and missed 6 preferred calls. Ordinary accuracy was 95.70%. See the [scenario breakdown](results/scenarios.csv), [metrics](results/metrics.json) and [age coverage](results/coverage.json).

## Reproduce

Use Python 3.11 or newer from the project root. Only the standard library is required. The first run downloads the original train and test JSON files from the authors' repository and verifies their SHA-256 hashes. If upstream files change, the program stops. Matching files can also be placed in data/train.json and data/test.json.

```sh
python experiment.py
python audit.py
python -m unittest -v
```

## Method

1. Keep direct preferences scoring at most 0.5 and tool preferences scoring at least 2.5. Exclude the other 2,576 rows. Use the published 50/26 scenario split.
2. Predict a tool call when elapsed seconds reach the cutoff. Select the smallest cutoff maximizing training balanced accuracy over 17 candidates. Balanced accuracy averages recall for each class. Training ties occurred at 600, 1,800 and 3,600 seconds.
3. For the adaptive rule, match the last tool's name and description against the FAST regular expression in [experiment.py](experiment.py). It looks for terms such as “live”, “price” or “availability”. Fit one cutoff per group with the same grid and objective. Scenario identifiers are used for splitting and reporting only.
4. Refit both rules from scratch in each of 50 leave-one-scenario-out folds. Pool held-out predictions. Then fit on all training scenarios and evaluate on the official test set. The paired bootstrap resamples 26 test scenarios 5,000 times with seed 42. Its zero-width difference interval follows directly from identical predictions and says nothing about equivalence on future data.

## Limits and next experiment

This AI-assisted analysis is exploratory. Earlier work examined fixed-rule test errors before the adaptive experiment was designed. Cutoffs were fit on training data only. The coverage audit followed the comparison. The keyword grouping is a crude proxy for how quickly information changes. This study evaluates binary preferences on simulated conversations. It does not measure live tool execution or establish a universal refresh time.

A follow-up could pair the same stock quote and city population questions with delays of 10, 20, 30, 45 and 60 minutes. Collect fresh human preferences at each delay, hold out entire scenarios and compare the frozen rules against a new context-aware predictor. Changing timestamps while retaining old labels would assume the very behavior being tested.
