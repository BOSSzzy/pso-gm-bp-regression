# PSO-GM-BP Numerical Prediction Framework

A MATLAB framework for ordered numerical prediction using a PSO-optimized
GM(1,1) trend and a PSO-initialized BP neural network for residual correction.

The final forecast is:

```text
prediction = PSO-GM trend + PSO-BP residual
```

This is a clean implementation inspired by the referenced methodology. It is
not a line-by-line reproduction of the legacy scripts or the paper.

## Requirements

- MATLAB R2020b or newer
- Deep Learning Toolbox

No Global Optimization Toolbox is required; PSO is implemented locally.

## Quick start

From the repository root:

```matlab
run("examples/run_excavation_example.m")
```

The example uses the first 45 ordered observations for model fitting and the
last 7 for independent testing. The fit function reserves the final 20% of its
input rows as a chronological validation block.

## API

```matlab
options = struct("Seed", 42, "HiddenSize", 5);
[model, info] = psogmbp.fit(X, y, options);
result = psogmbp.predict(model, XFuture);
```

`X` is an `n-by-p` numeric feature matrix and `y` is a positive `n-by-1`
target vector. Rows are treated as chronological and are never shuffled.
`XFuture` must contain the known feature values for the next contiguous time
steps. The result table contains `Trend`, `Residual`, and `Prediction`.

### Options

| Option | Default | Meaning |
| --- | ---: | --- |
| `Seed` | `42` | Random seed |
| `ValidationFraction` | `0.2` | Final training rows used for validation |
| `GMWindow` | `6` | Recent target rows used by rolling GM(1,1) |
| `ResidualWindow` | `8` | Recent rolling residuals used by PSO-BP |
| `HiddenSize` | `5` | BP hidden neurons |
| `SwarmSize` | `20` | Particles in each PSO search |
| `MaxIterations` | `50` | PSO iterations |
| `Inertia` | `0.8` | PSO inertia weight |
| `Cognitive`, `Social` | `1.49445` | PSO learning factors |
| `WeightLimit` | `1` | BP weight search bound `[-limit, limit]` |
| `Epochs` | `1000` | Maximum BP training epochs |
| `Goal` | `1e-6` | BP performance goal |
| `MaxFail` | `6` | Validation failures before early stopping |
| `ShowWindow` | `false` | Show MATLAB training UI |

## Data

`data/excavation_monitoring.csv` contains 52 anonymized, ordered observations:

- `step`: sequence index, not a model feature
- `stress_1`, `stress_2`, `water_settlement`: external features
- `target`: positive prediction target

The CSV contains values only; formulas, derived predictions, empty columns,
and identifying project information were removed.

## Tests

```matlab
results = runtests("tests");
assert(all([results.Passed]));
```

Tests cover deterministic training, an exponential GM trend, output
decomposition, finite dimensions, and input validation.

## Limitations

- GM(1,1) currently requires a positive target series.
- The GM component uses a configurable recent window to follow changing trends.
- The BP component uses recent residuals so obsolete operating regimes do not dominate.
- Future external features must already be known or forecast upstream.
- The first release supports one target and one hidden BP layer.
- Small monitoring datasets can still overfit; held-out evaluation remains
  essential.

## 中文简介

本项目使用 PSO 优化 GM(1,1) 的背景系数以预测主趋势，并使用 PSO 初始化的
BP 神经网络预测残差，最终输出为两部分之和。输入数据必须按时间排序；预测未来
目标时，需要同时提供对应时段的外部特征。首版仅实现单目标 MATLAB 算法库，不含
GUI、Python 版本或多模型基线比较。

## Reference

Shi, L. (2024). *Deformation prediction of supporting structure of deep
foundation pit based on PSO-BP neural network*.
[https://doi.org/10.3969/j.issn.1674-3636.2024.03.013](https://doi.org/10.3969/j.issn.1674-3636.2024.03.013)

## License

MIT
