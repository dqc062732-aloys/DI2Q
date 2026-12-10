# DI2Q

Motion Forecasting, Trajectory Prediction.

## Datasets

| Configuration | Dataset / Task |
| --- | --- |
| `av1` | Argoverse 1 motion forecasting |
| `av2` | Argoverse 2 single-agent motion forecasting |
| `av2multi` | Argoverse 2 multi-agent motion forecasting |

## Project Structure

```text
ckpt/
  av1.ckpt
src/
  runtime.py
  datamodule/
  model/
    layers/
      mamba/
  metrics/
  utils/
config.yaml
eval.py
preprocess.py
train.py
```

## Official Benchmark Results

DI2Q was evaluated on the official Argoverse 1 Motion
Forecasting test set through EvalAI.

The results are available on the
[official leaderboard](https://eval.ai/web/challenges/challenge-page/454/leaderboard/1279)
under the submission name `aloys (demo_2interact_av1_tt)`,
which corresponds to DI2Q during its development stage.

**Note:** As the evaluation challenge has been closed,
the original submission name can no longer be updated.

## Entry Points

| File | Purpose |
| --- | --- |
| `config.yaml` | Dataset selection and model/training settings |
| `train.py` | Model training and validation during training |
| `eval.py` | Standalone validation or test prediction export |
| `preprocess.py` | Dataset preprocessing |

`src/datamodule/` contains dataset preprocessing and loading implementations;
`src/metrics/` contains the training and validation metrics. `ckpt/av1.ckpt`
provides the Argoverse 1 checkpoint.

`src/utils/` contains loss functions, learning-rate scheduling, prediction
export, and local scoring helpers. `src/runtime.py` handles configuration,
dataset selection, model construction, and checkpoint loading.


