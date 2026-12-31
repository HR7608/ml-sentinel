# ML Sentinel (replication)

This project is a student team replication of [ML Sentinel](https://github.com/krishdef7/ml-sentinel) by Krish Garg, done with his permission.

## What it does

A model can become less accurate when the data it sees changes. This is called drift. ML Sentinel checks for drift and estimates how the model is performing on new data without labels.

## Main parts

- `drift.py`: measures how much the data has changed
- `sentinel.py`: monitors the model and estimates its accuracy
- `metrics.py`: supporting measurements
- `experiments/folktables_benchmark.py`: runs the experiment

## Setup

```
pip install -r requirements.txt
pip install -e .
```

## Run the tests

```
pytest
```

## Theory

See [the theory notes](paper/theoretical_framework.md).

## Results

To be added after the team's experiment is complete.

## License

MIT. See [LICENSE](LICENSE). Original work by Krish Garg.