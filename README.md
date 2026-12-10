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

The model implementation is not yet included; the model directories remain
placeholders. Training and inference require those implementations and their
dependencies, so the entry scripts cannot run with the current repository
contents alone. The optional multi-agent local scoring helper
`src/utils/av2_world_eval.py` also requires `vendor/av2_mf`, which is not
included in this repository.
