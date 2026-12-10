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

The model implementation and `src/runtime.py` are not yet included. The model
directories remain placeholders, and only the previously published utilities
are present in `src/utils/`. Training and inference require the remaining
source files and dependencies; the entry scripts cannot run with the current
repository contents alone.
