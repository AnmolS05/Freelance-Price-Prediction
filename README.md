# Freelance price prediction

## Architecture

From FREELANCE run python app.py with Flask, Flask-Cors, SciPy and the training version of scikit-learn installed. Open index.html and submit skills and a timeline. The local API combines the skill vector with days multiplied by -100 and rounds the predicted price. The included training example uses synthetic data.

```mermaid
flowchart TD
    n0["Browser"] --> n1["Flask predict endpoint"] --> n2["Skill vector"] --> n3["Combined features"] --> n4["Model"] --> n5["Rounded estimate"]
    n6["Timeline in days"] --> n3["Combined features"]
```

### Run tests

```sh
cd FREELANCE && python -m unittest test_predict.py
```
