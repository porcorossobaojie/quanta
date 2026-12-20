# -*- coding: utf-8 -*-
"""
Created on Wed Feb  4 22:29:21 2026

@author: Porco Rosso
"""
import os
os.environ.pop('NUMBA_DISABLE_JIT', None)
os.environ['NUMBA_NUM_THREADS'] = f'{os.cpu_count()}'
os.environ['NUMBA_THREADING_LAYER'] = 'tbb'
import numpy as np
import pandas as pd
import statsmodels.api as sm
from typing import Optional, Union, Tuple, List, Dict, Any

from numba import njit, prange

__all__ = ['z', 'standard', 'OLS', 'const', 'neutral', 'expose']

def z(
    df_obj: Union[pd.Series, pd.DataFrame],
    periods: Optional[int],
    min_periods: Optional[int] = None
) -> Union[pd.Series, pd.DataFrame]:
    """
    ===========================================================================
    Calculates a z-score along axis 0 using full-sample or rolling statistics.
    Both paths use pandas standard deviation (ddof=1).

    Parameters
    ----------
    df_obj : Union[pd.Series, pd.DataFrame]
        The input data.
    periods : Optional[int]
        Rolling window size. If None, uses full-sample mean and std along axis 0.
    min_periods : Optional[int]
        Minimum observations for the rolling window. None uses periods // 4.
        If this argument is not None, the current implementation uses periods
        as the rolling min_periods and ignores its value. Ignored when periods
        is None.

    Returns
    -------
    Union[pd.Series, pd.DataFrame]
        The z-score transformed data.
    ---------------------------------------------------------------------------
    使用全样本或滚动统计量沿轴 0 计算 z-score.
    两种路径都使用 pandas 标准差 (ddof=1).

    参数
    ----
    df_obj : Union[pd.Series, pd.DataFrame]
        输入数据.
    periods : Optional[int]
        滚动窗口大小. 如果为 None, 则沿轴 0 使用全样本均值和标准差.
    min_periods : Optional[int]
        滚动窗口所需的最小观测数. None 时使用 periods // 4.
        该参数不为 None 时, 当前实现会把 periods 作为滚动 min_periods,
        忽略传入值. periods 为 None 时忽略该参数.

    返回
    ----
    Union[pd.Series, pd.DataFrame]
        z-score 转换后的数据.
    ---------------------------------------------------------------------------
    """
    if periods is None:
        return (df_obj - df_obj.mean()) / df_obj.std()
    else:
        x = df_obj.rolling(periods, min_periods=(periods // 4) if min_periods is None else periods)
        return (df_obj - x.mean()) / x.std()

def standard(
    df_obj: Union[pd.Series, pd.DataFrame],
    method: str = 'gauss',
    rank: Tuple[Optional[float], Optional[float]] = (-5, 5),
    axis: Optional[int] = None
) -> Union[pd.Series, pd.DataFrame]:
    """
    ===========================================================================
    Standardizes a Series or DataFrame using Gaussian or uniform ranking.
    An unknown method returns df_obj unchanged.

    Parameters
    ----------
    df_obj : Union[pd.Series, pd.DataFrame]
        The input data to standardize.
    method : str
        Standardization method: 'gauss' for mean/std standardization and
        clipping, or 'uniform' for ascending percentile ranks mapped to the
        rank interval. Default is 'gauss'.
    rank : Tuple[Optional[float], Optional[float]]
        Clipping range for 'gauss' or mapping range for 'uniform'. Default is
        (-5, 5). None leaves a 'gauss' side unclipped; for 'uniform', None lower
        and upper bounds use 0 and 1.
    axis : Optional[int]
        Axis along which to standardize. None uses 0. DataFrame.stats.standard
        defaults to 1; Series.stats.standard uses axis 0.

    Returns
    -------
    Union[pd.Series, pd.DataFrame]
        The standardized data.

    Notes
    -----
    Gaussian mode uses pandas mean and standard deviation (ddof=1). Uniform
    mode uses pandas rank(pct=True), then maps the values to the rank interval.
    ---------------------------------------------------------------------------
    使用高斯或均匀排名方法对 Series 或 DataFrame 进行标准化.
    未知 method 返回原 df_obj.

    参数
    ----
    df_obj : Union[pd.Series, pd.DataFrame]
        要标准化的输入数据.
    method : str
        标准化方法: 'gauss' 为均值/标准差标准化后裁剪; 'uniform' 将升序百分位排名
        映射到 rank 区间. 默认为 'gauss'.
    rank : Tuple[Optional[float], Optional[float]]
        'gauss' 的裁剪范围或 'uniform' 的映射范围. 默认为 (-5, 5).
        'gauss' 中 None 表示该侧不裁剪; 'uniform' 中 None 下界和上界分别使用 0 和 1.
    axis : Optional[int]
        标准化的轴. None 使用 0. DataFrame.stats.standard 默认 1;
        Series.stats.standard 使用轴 0.

    返回
    ----
    Union[pd.Series, pd.DataFrame]
        标准化后的数据.

    说明
    ----
    高斯模式使用 pandas 均值和标准差 (ddof=1). 均匀模式使用 pandas rank(pct=True),
    再将排名映射到 rank 区间.
    ---------------------------------------------------------------------------
    """
    axis = 0 if axis is None else axis
    if method == 'gauss':
        y = df_obj.sub(df_obj.mean(axis=axis), axis=0 if axis or isinstance(df_obj, pd.Series) else 1).div(df_obj.std(axis=axis), axis=0 if axis or isinstance(df_obj, pd.Series) else 1)
        y = y.clip(*rank)
    elif method == 'uniform':
        y = df_obj.rank(pct=True, axis=axis)
        rank = (0 if rank[0] is None else rank[0], 1 if rank[1] is None else rank[1])
        y = y * (rank[1] - rank[0]) + rank[0]
    else:
        y = df_obj
    return y

def OLS(
    df_obj: pd.DataFrame,
    const: bool = True,
    roll: Optional[int] = None,
    min_periods: Optional[int] = None,
    dropna: bool = True,
    keys: Tuple[int, int] = (0, -1),
    returns: type = dict,
    weight: Optional[pd.DataFrame] = None
) -> Union[Dict[Any, sm.regression.linear_model.RegressionResultsWrapper], List[sm.regression.linear_model.RegressionResultsWrapper]]:
    """
    ===========================================================================
    Fits OLS or WLS regressions on consecutive windows of rows.

    The first column is the dependent variable and the remaining columns are
    predictors. If const=True, a column named 'const' of ones is inserted after
    the dependent column. Windows step one row at a time.

    Parameters
    ----------
    df_obj : pd.DataFrame
        Input data: first column dependent, remaining columns independent.
    const : bool
        If True, insert a constant column named 'const'. Default is True.
    roll : Optional[int]
        Window length in rows. None or a value larger than len(df) uses the full
        length. Default is None.
    min_periods : Optional[int]
        Minimum number of complete rows required to fit a window. None uses 0.
    dropna : bool
        When complete rows are below min_periods, True omits the window key and
        False stores None. The fit always uses missing='drop'; this flag does not
        disable row removal. Default is True.
    keys : Tuple[int, int]
        Selects each result key from the window: keys[0] == 0 uses the index at
        position keys[1]; otherwise it uses the column at position keys[1].
        Default is (0, -1), the last window row label.
    returns : type
        The core default is dict. With the dict class, the function returns
        immediately after the first window. With list (the accessor default), it
        collects every fitted window and returns one result if only one window
        exists, otherwise a list.
    weight : Optional[pd.DataFrame]
        Per-window weights passed to sm.WLS. Default is None.

    Returns
    -------
    Union[Dict, List, sm.regression.linear_model.RegressionResultsWrapper]
        Regression result dictionary, list of results, or a single result.
        See returns for the current behavior.

    Notes
    -----
    min_periods counts rows where all columns are non-null. The WLS fit uses
    missing='drop', so rows with missing values are removed even when dropna is
    False. When keys[0] is zero, negative keys index the window rows. The early
    dict return means dict mode does not traverse later windows.
    ---------------------------------------------------------------------------
    对连续的行窗口执行 OLS 或 WLS 回归.

    第一列为因变量, 其余列为自变量. const=True 时会在因变量列之后插入名为
    'const' 的全 1 列. 窗口每次向下移动一行.

    参数
    ----
    df_obj : pd.DataFrame
        输入数据: 第一列为因变量, 其余为自变量.
    const : bool
        为 True 时插入名为 'const' 的常数项列. 默认为 True.
    roll : Optional[int]
        窗口行数. None 或大于 len(df) 的值使用全长. 默认为 None.
    min_periods : Optional[int]
        拟合窗口所需的最小完整行数. None 时使用 0.
    dropna : bool
        完整行数低于 min_periods 时, True 省略该窗口键, False 保存 None.
        拟合始终使用 missing='drop'; 此开关不会关闭缺失行删除. 默认为 True.
    keys : Tuple[int, int]
        从窗口中选取结果键: keys[0] == 0 时按位置 keys[1] 取索引标签;
        否则按位置 keys[1] 取列标签. 默认为 (0, -1), 即窗口最后一行标签.
    returns : type
        核心默认值为 dict. 传入 dict 类时, 函数在第一个窗口后立即返回.
        传入 list (访问器默认值) 时收集全部已拟合窗口; 只有一个窗口时返回
        单个结果, 否则返回列表.
    weight : Optional[pd.DataFrame]
        传给 sm.WLS 的逐窗口权重. 默认为 None.

    返回
    ----
    Union[Dict, List, sm.regression.linear_model.RegressionResultsWrapper]
        回归结果字典, 结果列表或单个结果. 当前行为取决于 returns.

    说明
    ----
    min_periods 统计所有列均非空的行数. WLS 拟合使用 missing='drop',
    因此即使 dropna=False 也会删除含缺失值的行. keys[0] 为 0 时, 负键按窗口
    行索引. dict 模式的提前返回意味着不会遍历后续窗口.
    ---------------------------------------------------------------------------
    """
    df = df_obj.copy()
    roll = len(df) if roll is None or roll > len(df) else roll
    min_periods = 0 if min_periods is None else min_periods
    df.insert(1, 'const', 1) if const is True else None
    dic = {}

    for i in range(len(df) - roll + 1):
        y = df.iloc[i: i + roll]
        w = weight.iloc[i: i + roll] if weight is not None else 1.0
        key = y.index[keys[1]] if keys[0] == 0 else y.columns[keys[1]]
        if len(y.dropna()) >= min_periods:
            dic[key] = sm.WLS(y.iloc[:, 0].astype(float), y.iloc[:, 1:].astype(float), weights=w, missing='drop').fit()
        elif dropna is False:
            dic[key] = None
        if returns is dict:
            return dic
    if isinstance(returns, dict):
        return dic
    else:
        results = list(dic.values())
        if len(results) == 1:
            return results[0]
        return results

def const(
    df_obj: Union[pd.Series, pd.DataFrame],
    columns: Optional[List[Any]] = None,
    prefix: Optional[Union[str, List[str]]] = None,
    sep: str = ''
) -> pd.DataFrame:
    """
    ===========================================================================
    Creates dummy/indicator variables for categorical data.

    Parameters
    ----------
    df_obj : Union[pd.Series, pd.DataFrame]
        Input data containing categorical values.
    columns : Optional[List[Any]]
        Specific columns to convert. Default is None (all columns).
    prefix : Optional[Union[str, List[str]]]
        Prefix to prepend to dummy column names. Default is None.
    sep : str
        Separator between prefix and dummy names. Default is ''.

    Returns
    -------
    pd.DataFrame
        DataFrame containing the dummy variables.
    ---------------------------------------------------------------------------
    为分类数据创建虚拟/指示变量.

    参数
    ----
    df_obj : Union[pd.Series, pd.DataFrame]
        包含分类值的输入数据.
    columns : Optional[List[Any]]
        要转换的特定列. 默认为 None (所有列).
    prefix : Optional[Union[str, List[str]]]
        添加到虚拟列名的前缀. 默认为 None.
    sep : str
        前缀与虚拟名之间的分隔符. 默认为 ''.

    返回
    ----
    pd.DataFrame
        包含虚拟变量的 DataFrame.
    ---------------------------------------------------------------------------
    """
    return pd.get_dummies(df_obj, prefix=prefix, prefix_sep=sep, columns=columns)

# Keep IEEE NaN checks: fastmath can remove the missing-value filter.
# 保留 NaN 判断,避免缺失值污染整个残差窗口.
@njit(parallel=True, cache=True, fastmath=False)
def fast_std(arr: np.ndarray) -> np.ndarray:
    """
    ===========================================================================
    Computes the uncentered root mean square along the last axis of a 3D array,
    ignoring NaNs. A slice with fewer than two non-NaN values returns NaN.

    Parameters
    ----------
    arr : np.ndarray
        A 3D input array.

    Returns
    -------
    np.ndarray
        Root mean square values with shape [rows, cols].
    ---------------------------------------------------------------------------
    计算三维数组深度轴上的未去均值均方根, 忽略 NaN 值.
    非 NaN 值少于两个的切片返回 NaN.

    参数
    ----
    arr : np.ndarray
        三维输入数组.

    返回
    ----
    np.ndarray
        形状为 [行, 列] 的均方根值.
    ---------------------------------------------------------------------------
    """
    n_rows, n_cols, n_depth = arr.shape
    result = np.full((n_rows, n_cols), np.nan, dtype=arr.dtype)
    for i in prange(n_rows):
        for j in range(n_cols):
            sum_sq = 0.0
            count = 0
            # 单次遍历, 只累加非 NaN 的平方
            for k in range(n_depth):
                val = arr[i, j, k]
                if not np.isnan(val):
                    sum_sq += val * val
                    count += 1
            if count > 1:
                result[i, j] = np.sqrt(sum_sq / count)
    return result

def neutral(
    df_obj: pd.DataFrame,
    const: bool = True,
    neu_axis: int = 1,
    periods: Optional[int] = None,
    w: Optional[Union[pd.DataFrame, pd.Series, np.ndarray]] = None,
    l2: float = 0,
    resid: bool = False,
    dtype: Any = None,
    **key_factors: Union[pd.DataFrame, pd.Series, np.ndarray]
) -> Any:
    """
    ===========================================================================
    Fits y on named factors and returns coefficients plus optional residuals.
    The low-level defaults are l2=0 and resid=False; DataFrame.stats.neutral
    defaults l2=1e-7 and resid=True.

    Parameters
    ----------
    df_obj : pd.DataFrame
        Response data.
    const : bool
        Include an intercept. Default is True.
    neu_axis : int
        Axis containing the samples: 0 for rows, 1 for columns. Default is 1.
    periods : Optional[int]
        Rolling window length along neu_axis. None fits each group once.
    w : Optional[Union[pd.DataFrame, pd.Series, np.ndarray]]
        Weights aligned to the panel or sample axis. Nonpositive and nonfinite
        weights are excluded from fitting.
    l2 : float
        Nonnegative ridge penalty. Default is 0.
    resid : bool
        Whether to return residuals. Default is False.
    dtype : Any
        float32 or float64. None uses float32 for rolling fits and float64 for
        nonrolling fits.
    **key_factors : Union[pd.DataFrame, pd.Series, np.ndarray]
        Named factor arrays aligned to df_obj or the sample axis.

    Returns
    -------
    SimpleNamespace
        Object with params and resid. Nonrolling resid is a DataFrame with input
        labels; rolling resid is a lazy rolling_residual object.

    Notes
    -----
    DataFrames align on both axes. Series align on the sample axis; 1-D arrays
    match that axis or act as window-relative vectors. Rolling params keep the
    input index and use (factor, input column) MultiIndex columns, with leading
    window positions as NaN. See regression.md for shapes.
    ---------------------------------------------------------------------------
    在命名因子上拟合 y, 返回系数及可选残差.
    底层默认值为 l2=0, resid=False; DataFrame.stats.neutral 默认 l2=1e-7,
    resid=True.

    参数
    ----
    df_obj : pd.DataFrame
        响应数据.
    const : bool
        是否包含截距. 默认为 True.
    neu_axis : int
        样本所在轴: 0 表示行, 1 表示列. 默认为 1.
    periods : Optional[int]
        沿 neu_axis 的滚动窗口长度. None 表示每个组只拟合一次.
    w : Optional[Union[pd.DataFrame, pd.Series, np.ndarray]]
        按面板或样本轴对齐的权重. 非正或非有限权重不参与拟合.
    l2 : float
        非负岭惩罚. 默认为 0.
    resid : bool
        是否返回残差. 默认为 False.
    dtype : Any
        float32 或 float64. None 时滚动拟合使用 float32, 非滚动使用 float64.
    **key_factors : Union[pd.DataFrame, pd.Series, np.ndarray]
        按 df_obj 或样本轴对齐的命名因子数组.

    返回
    ----
    SimpleNamespace
        包含 params 和 resid 的对象. 非滚动 resid 为沿用输入标签的 DataFrame;
        滚动 resid 为延迟计算的 rolling_residual 对象.

    说明
    ----
    DataFrame 按双轴对齐. Series 按样本轴对齐; 一维数组匹配该轴, 或作为
    窗口内相对向量. 滚动 params 保留输入索引, 列使用 (因子, 输入列) 多重索引,
    前部窗口位置为 NaN. 形状说明见 regression.md.
    ---------------------------------------------------------------------------
    """
    from ._neutral import neutral as fit
    return fit(df_obj, const, neu_axis, periods, w, l2, resid, dtype, **key_factors)


def expose(
    df_obj: pd.DataFrame,
    *xs: Tuple[pd.DataFrame, float],
    limit: float = 0.05,
    max_iter: int = 2
) -> pd.DataFrame:
    """
    ===========================================================================
    Iteratively adjusts a DataFrame toward target mean row-wise correlations
    with factor inputs. The initial value is the residual after neutralizing
    against all supplied factors. Each pass applies a one-factor
    residualize-and-shift step to factors still above tolerance. Final mean
    correlations and targets are printed for every input factor.

    Parameters
    ----------
    df_obj : pd.DataFrame
        Input data to adjust.
    *xs : Tuple[pd.DataFrame, float]
        Factor and target pairs. Targets are compared with the mean of row-wise
        Pearson correlations (corrwith(..., axis=1)).
    limit : float
        Factors with absolute mean correlation difference above this value
        remain active for another pass. Default is 0.05.
    max_iter : int
        Pass limit. The loop condition is itered <= max_iter, so up to
        max_iter + 1 passes can run. Default is 2.

    Returns
    -------
    pd.DataFrame
        Adjusted data with the same index and columns.

    Notes
    -----
    The target is a correlation, not a regression beta. The one-factor shift
    uses pandas std(axis=1) (ddof=1). Reaching the target is not guaranteed
    within the iteration bound.
    ---------------------------------------------------------------------------
    迭代地将 DataFrame 调整到因子输入的目标平均逐行相关水平. 初始值为对所有
    输入因子中性化后的残差. 每轮对仍超过容差的因子执行单因子残差化并平移.
    函数最后打印每个输入因子的平均相关及目标.

    参数
    ----
    df_obj : pd.DataFrame
        要调整的输入数据.
    *xs : Tuple[pd.DataFrame, float]
        因子及目标配对. 目标与逐行 Pearson 相关的均值 (corrwith(..., axis=1)) 比较.
    limit : float
        平均相关差的绝对值大于此值的因子会进入下一轮. 默认为 0.05.
    max_iter : int
        轮次上限. 循环条件为 itered <= max_iter, 最多可执行 max_iter + 1 轮.
        默认为 2.

    返回
    ----
    pd.DataFrame
        与输入索引和列相同的调整后数据.

    说明
    ----
    目标是相关性, 不是回归系数. 单因子平移使用 pandas std(axis=1) (ddof=1).
    在迭代上限内不保证达到目标.
    ---------------------------------------------------------------------------
    """
    df_neu = df_obj.stats.neutral(**{i.__str__():j[0] for i,j in enumerate(xs)}).resid
    def expose_1dim(
        y: pd.DataFrame,
        x: pd.DataFrame,
        v: float
    ) -> pd.DataFrame:
        """Adjusts exposure to a single factor dimension | 调整单一因子维度的风险暴露"""
        y = y.stats.neutral(fac=x).resid
        y_std = y.std(axis=1)
        beta = (y_std * v) / (x.std(axis=1) * (1 - v ** 2))
        hat = y + x.mul(beta, axis=0)
        return hat
    itered = 0
    _xs = xs
    while (itered <= max_iter) and len(_xs):
        for i in _xs:
            df_neu = expose_1dim(df_neu, i[0], i[1])
        check = {i:np.abs(df_neu.corrwith(j[0], axis=1).mean()-j[1]) for i,j in enumerate(_xs)}
        _xs = [_xs[i] for i,j in check.items() if j > limit]
        itered += 1
    for i,j in enumerate(xs):
        print(f"factor_{i+1}: expose -> <{round(df_neu.corrwith(j[0], axis=1).mean(), 4)}> with hope <{j[1]}>")
    return df_neu

'''
import quanta
from quanta import flow
df_obj = flow.astock(flow.config.returns)
key_factors = {'amount':flow.astock(flow.config.turnover)}
const: bool = True
neu_axis: int = 0
periods: Optional[int] = 252
#w: Optional[np.ndarray] = None
resid: bool = True
#w = quanta.faclib.barra.us4.size()
w = pd.tools.halflife(252, 63)
p = periods
dtype=None
g1 = df_obj.stats.neutral(amount=flow.astock(flow.config.turnover), w=w, neu_axis=0, periods=252)
'''
