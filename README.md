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

The new source directories and `ckpt/` contain placeholders only. The entry
scripts require `src/runtime.py`, the model and dataset implementations, and
the complete training dependencies, which are not yet included in this
repository. They cannot run with the current repository contents alone.
