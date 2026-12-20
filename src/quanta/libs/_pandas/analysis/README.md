# Quantitative Analysis (analysis)

Summary
-------
    `analysis` provides drawdown statistics, risk-adjusted returns and a
    factor-linearity score through the `.analysis` accessor. maxdown and
    sharpe are available on Series and DataFrame; effective is DataFrame-only.

    Core maxdown() and Series.analysis.maxdown() default iscumprod to True,
    while DataFrame.analysis.maxdown() defaults to False. Core sharpe()
    defaults to True; both accessors default to False.

Module Structure
----------------

```text
analysis/
├── __init__.py             # Package marker
├── core.py                 # Drawdown algorithms, Sharpe ratio and linearity score
├── main.py                 # Register Series and DataFrame accessors
└── dev.py                  # Development placeholder
```

Public API
----------

```text
# core.py
analysis.core       maxdown(df_obj, iscumprod)                Per-column max drawdown; pct is a peak-to-trough fraction
                    sharpe(df_obj, iscumprod, periods)        Mean / sample std; annualize by sqrt(min(n, periods))
                    effective(df_obj)                         Sum sign(diff) * diff**2 across ordered columns

# main.py
Series.analysis     maxdown(iscumprod)                        Default iscumprod=True; one-column DataFrame
                    sharpe(iscumprod, periods)                Default iscumprod=False; one-element Series
DataFrame.analysis  maxdown(iscumprod)                        Default iscumprod=False; statistic rows
                    sharpe(iscumprod, periods)                Default iscumprod=False; one value per column
                    effective()                               DataFrame only; columns must already be ordered
```

---

# 量化分析 (analysis)

概要
----
    `analysis` 通过 `.analysis` 访问器提供回撤统计, 风险调整收益和因子线性得分.
    maxdown 与 sharpe 可用于 Series 和 DataFrame; effective 仅用于 DataFrame.

    核心函数 maxdown() 与 Series.analysis.maxdown() 的 iscumprod 默认为 True,
    DataFrame.analysis.maxdown() 默认为 False. 核心函数 sharpe() 默认为 True,
    两个访问器默认为 False.

模块结构
--------

```text
analysis/
├── __init__.py             # 包初始化文件
├── core.py                 # 回撤算法, 夏普比率及线性得分
├── main.py                 # 注册 Series 与 DataFrame 分析访问器
└── dev.py                  # 开发占位文件
```

公开接口
--------

```text
# core.py
analysis.core       maxdown(df_obj, iscumprod)                逐列最大回撤; pct 为峰谷间的分数收益
                    sharpe(df_obj, iscumprod, periods)        均值 / 样本标准差; 乘以 sqrt(min(n, periods))
                    effective(df_obj)                         按有序相邻列求 sign(diff) * diff**2 之和

# main.py
Series.analysis     maxdown(iscumprod)                        默认 True; 返回单列 DataFrame
                    sharpe(iscumprod, periods)                默认 False; 返回单元素 Series
DataFrame.analysis  maxdown(iscumprod)                        默认 False; 返回统计指标行
                    sharpe(iscumprod, periods)                默认 False; 每列一个值
                    effective()                               仅 DataFrame; 列须已排序
```
