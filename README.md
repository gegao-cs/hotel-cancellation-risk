# Hotel Cancellation Risk

A reproducible Python portfolio demo of **ranking hotel bookings by cancellation risk at the moment of booking**. The intended decision is which bookings to review first, not which bookings to reject.

> This standalone, AI-assisted recreation uses only generated bookings. It does not include the course submission, original data, group code, or student identifiers. The numbers below are simulation results, not estimates for real hotels.

## What it demonstrates

- **Booking-time feature audit:** lead time, room rate, stay length, guest count, prior cancellations, hotel type, booking channel, and deposit requirement. The final reservation status and label-resolution date are excluded from model inputs.
- **Chronological validation:** train on bookings made before 1 January 2025 whose outcomes were known by then; test on bookings made from that date onward. Rows still unresolved at the cutoff are excluded from training.
- **Train-only preprocessing:** median imputation for randomly missing rates, standardisation, and one-hot encoding inside a scikit-learn pipeline. Test categories absent in training are handled without refitting.
- **Model comparison:** a constant prevalence baseline, logistic regression, decision tree, and random forest. Average precision (AP) is the primary ranking metric because most bookings do not cancel.

## Example results

Default seed 42 generated 6,000 bookings: 3,631 train, 1,966 test, and 403 older bookings unresolved at the cutoff. Test cancellation prevalence was **26.8%**.

| Model | AP | ROC-AUC | Precision at 0.50 | Recall at 0.50 |
|---|---:|---:|---:|---:|
| Prevalence baseline | 0.268 | 0.500 | n/a | 0.000 |
| Logistic regression | **0.471** | **0.703** | **0.417** | 0.630 |
| Decision tree | 0.418 | 0.671 | 0.369 | **0.706** |
| Random forest | 0.463 | 0.691 | 0.412 | 0.565 |

The baseline raised no flags at 0.50, so its precision is undefined (recorded as zero in the CSV). Logistic regression ranked bookings best on this synthetic holdout; at 0.50, the decision tree caught more cancellations but flagged more bookings (1,009 vs. 797). The 0.50 threshold is illustrative, not a recommendation; the scores are not assumed calibrated.

![Precision–recall curves for the synthetic holdout](examples/precision-recall.png)

## Run locally

Python 3.12 was used for verification. No downloaded data or API credentials are required.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python booking_risk.py
python -m unittest discover -s tests -v
```

The script writes `outputs/metrics.csv` and `outputs/precision-recall.png`. See `examples/` for a saved run and [the evaluation notes](METHODS.md) for assumptions and next steps.

## Coursework and individual contribution

This demo is inspired by a COMP5310 group project at the University of Sydney. In the original group project, my contribution was **describing and auditing the dataset, summarising exploratory findings, justifying feature selection, and discussing limitations**. The group’s original modelling notebook is not included. The code and examples here were newly prepared with AI assistance.
