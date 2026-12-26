# Week 02 – Mathematics & Statistics for Machine Learning

## Study-time Statistics

This project implements the Week 02 practical assignment using Python, NumPy and Matplotlib.

## Folder contents

```text
week-02/
├── week02_statistics.py
├── README.md
└── outputs/
    ├── actual_output.txt
    └── loss_vs_iteration.png
```

## Requirements

- Python 3.9 or later
- NumPy
- Matplotlib

Install dependencies:

```bash
python -m pip install numpy matplotlib
```

Run from inside the `week-02` folder:

```bash
python week02_statistics.py
```

The script prints the calculations and creates `outputs/loss_vs_iteration.png`.

## Data provenance

The eight paired observations are a self-created synthetic example based on the sample values in the assignment clarification. No external file or third-party dataset is used.

- `study_hours = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]`
- `quiz_marks = [42, 48, 55, 62, 68, 74, 81, 88]`

The dot-product demonstration uses two small vectors created directly in the script.

## Calculations included

1. Mean and median of study hours.
2. Population variance (`ddof=0`) and sample variance (`ddof=1`).
3. Population and sample standard deviation.
4. Dot product of `[1, 2, 3]` and `[4, 5, 6]`.
5. Population/sample covariance and Pearson correlation for the paired observations.
6. Gradient descent for a simple linear regression model with learning rates `0.01` and `0.1`.
7. Outlier test: replace the last study-hour value `5.0` with `25.0`.
8. Constant-vector test: eight values of `5`; zero standard deviation is detected and undefined correlation is handled without division by zero.

## Gradient descent method

A simple linear regression model is trained to predict quiz marks from study hours. The study-hour feature is standardized before training so that the two learning rates can be compared on a stable scale. The loss is `mean((prediction - actual)^2) / 2`. Both runs use 200 iterations and start with zero parameters.

## Key observations

- The paired data show a strong positive correlation. This describes an association only; it does not establish that more study time causes higher marks.
- Replacing `5.0` with `25.0` pulls the mean upward and increases variance substantially, while the median changes much less.
- The constant vector has standard deviation zero. Pearson correlation with a constant vector is undefined because its standard deviation is zero.
- For this standardized input and 200 iterations, learning rate `0.1` reduces loss faster than `0.01`. A learning rate that is too large in another setup may cause unstable or divergent updates.

## Variance convention

Population variance is reported with `ddof=0` (divide by `N`). Sample variance is reported with `ddof=1` (divide by `N-1`). Both are included to make the convention explicit.

## Walkthrough reproduction note

The assignment says to reproduce the walkthrough using the supplied inputs from **Sheet 3 – Hands-On Code Walkthrough**. That sheet was not included with the task text available here, so this folder implements the independent task and uses the assignment's stated sample data. To reproduce Sheet 3 exactly, compare its code and inputs with this project and add that walkthrough as a separate subfolder or script once Sheet 3 is available.

## Limitations

- The data are synthetic and contain only eight observations; they are for learning and demonstration, not real-world conclusions.
- Correlation does not imply causation.
- Gradient-descent results depend on feature scaling, initialization, learning rate and iteration count.
