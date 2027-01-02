"""Portfolio preparation | 组合对齐与分组收益."""
from dataclasses import dataclass
from numbers import Integral

import numpy as np
import pandas as pd

from quanta.libs._pandas.tools.core import fillna as fillna_func
from quanta.libs._pandas.gen.group import GroupResult, group_codes
from quanta.libs._pandas.gen.portfolio._aggregate import aggregate

__all__ = ['portfolio', 'group_return', 'PortfolioResult']


@dataclass(slots=True)
class PortfolioResult:
    """
    ===========================================================================
    Keep the same date and group axes for all portfolio statistics.

    Attributes
    ----------
    returns : pd.DataFrame
        Group returns after applying min_count.
    count : pd.DataFrame
        Assigned members before checking returns or weights, including missing-
        factor buckets.
    valid_count : pd.DataFrame
        Members with non-missing returns and required weights. Zero weights
        count as observations.
    weight_sum : pd.DataFrame
        Sum of valid raw weights, or valid_count for equal weights.
    coverage : pd.DataFrame
        valid_count divided by count. Empty groups return NaN.
    ---------------------------------------------------------------------------
    所有组合统计使用相同的日期和组合标签.

    属性
    --
    returns : pd.DataFrame
        应用 min_count 门槛后的组合收益.
    count : pd.DataFrame
        筛选收益和权重之前的成员数, 包括缺失因子组.
    valid_count : pd.DataFrame
        收益和所需权重均非缺失的成员数. 零权重计入有效样本.
    weight_sum : pd.DataFrame
        有效成员的原始权重和. 等权时等于 valid_count.
    coverage : pd.DataFrame
        有效数除以成员数. 空组返回 NaN.
    ---------------------------------------------------------------------------
    """
    returns: pd.DataFrame
    count: pd.DataFrame
    valid_count: pd.DataFrame
    weight_sum: pd.DataFrame

    @property
    def coverage(self) -> pd.DataFrame:
        """Return valid_count / count, or NaN for an empty group | 返回有效占比, 空组为 NaN"""
        return self.valid_count.div(self.count.where(self.count > 0))


def _align(
    frame: pd.DataFrame,
    returns: pd.DataFrame,
    shift: int,
    fillna: bool,
    missing: float | int,
) -> pd.DataFrame:
    """
    ===========================================================================
    Align group assignments without reviving missing constituents.

    Parameters
    ----------
    frame : pd.DataFrame
        Signal labels or integer codes.
    returns : pd.DataFrame
        Asset returns. The sorted index sets the output calendar.
    shift : int
        Signal lag in rows, default 1. Applied after calendar expansion when
        fillna is True, otherwise before alignment.
    fillna : bool
        Carry entire signal and weight rows to new dates, not missing cells
        within a row. Accessors default to True.
    missing : float or int
        NaN for labels or -1 for packed codes.

    Returns
    -------
    pd.DataFrame
        Assignments with the same axes as returns.
    ---------------------------------------------------------------------------
    按收益日历对齐分组, 不恢复已缺失的成员.

    参数
    --
    frame : pd.DataFrame
        信号标签或整数编码.
    returns : pd.DataFrame
        资产收益率. 排序后的日期索引决定输出日历.
    shift : int
        分组信号滞后行数, 默认 1. fillna=True 时先扩展至收益日历再移位, 否则先按原始行移位.
    fillna : bool
        按整行延续分组信号及权重至新增日期, 不填补原有行内的缺失值. 访问器默认 True.
    missing : float or int
        标签使用 NaN, 整数编码使用 -1.

    返回
    --
    pd.DataFrame
        与收益表同轴的分组结果.
    ---------------------------------------------------------------------------
    """
    if fillna:
        # Carry rows, not cells. | 延续整行信号, 保留行内缺失值.
        frame = frame.sort_index().reindex(returns.index, method='ffill', fill_value=missing)
    if shift:
        frame = frame.shift(shift, fill_value=missing)
    return frame.reindex(index=returns.index, columns=returns.columns, fill_value=missing)


def _calculate(
    source: pd.DataFrame | GroupResult,
    returns: pd.DataFrame,
    weight: pd.DataFrame | None,
    shift: int,
    roll: int,
    fillna: bool,
    return_stats: bool,
    weight_shift: int,
    min_count: int,
) -> pd.DataFrame | PortfolioResult:
    """
    ===========================================================================
    Align labels or packed codes and aggregate returns on a shared calendar.

    Parameters
    ----------
    source : pd.DataFrame or GroupResult
        Existing group labels or packed factor codes.
    returns : pd.DataFrame
        Asset returns. The sorted index sets the output calendar.
    weight : pd.DataFrame, optional
        Raw asset weights. None gives equal weights.
    shift : int
        Signal lag in rows, default 1. Applied after calendar expansion when
        fillna is True, otherwise before alignment.
    roll : int
        Forward arithmetic mean window including the current row, default 1.
        It averages the current and next roll-1 rows; trailing rows without
        a complete window are NaN.
    fillna : bool
        Carry entire signal and weight rows to new dates, not missing cells
        within a row. Accessors default to True.
    return_stats : bool
        Return membership statistics with returns if True. Default False.
    weight_shift : int
        Nonnegative weight lag after alignment to the return calendar. Default
        0, independent of shift.
    min_count : int
        Minimum valid observations per group, default 1. Only returns are
        masked below this threshold.

    Returns
    -------
    pd.DataFrame or PortfolioResult
        Returns by date and group. Rows with no assigned members are omitted.
        Columns are sorted group labels (lexicographic for string labels).
        With return_stats=True, returns a PortfolioResult containing count,
        valid_count, weight_sum and coverage on the same axes.
    ---------------------------------------------------------------------------
    对齐标签或整数编码, 在统一日历上聚合收益.

    参数
    --
    source : pd.DataFrame or GroupResult
        已有分组标签或因子组合编码.
    returns : pd.DataFrame
        资产收益率. 排序后的日期索引决定输出日历.
    weight : pd.DataFrame, optional
        原始资产权重. 默认 None, 表示等权.
    shift : int
        分组信号滞后行数, 默认 1. fillna=True 时先扩展至收益日历再移位, 否则先按原始行移位.
    roll : int
        含当日的向前算术平均窗口, 默认 1. 对当前行及之后 roll-1 行取均值;
        末尾不足完整窗口的行为 NaN.
    fillna : bool
        按整行延续分组信号及权重至新增日期, 不填补原有行内的缺失值. 访问器默认 True.
    return_stats : bool
        是否同时返回组合成员统计, 默认 False.
    weight_shift : int
        权重对齐收益日历后的滞后行数, 非负, 默认 0, 与 shift 独立.
    min_count : int
        每组最少有效样本数, 默认 1. 低于门槛时只将收益置为 NaN, 保留统计量.

    返回
    --
    pd.DataFrame or PortfolioResult
        行是日期, 列是组合. 没有分配成员的日期会被省略.
        列按标签排序 (字符串标签按字典序). return_stats=True 时返回
        PortfolioResult, 包含同轴的 count, valid_count, weight_sum 和 coverage.
    ---------------------------------------------------------------------------
    """
    for name, value, lower in [('weight_shift', weight_shift, 0), ('min_count', min_count, 1)]:
        if isinstance(value, bool) or not isinstance(value, Integral) or value < lower:
            raise ValueError(f'{name} must be an integer >= {lower}')
    if weight_shift and weight is None:
        raise ValueError('weight_shift requires weight')
    returns = returns.sort_index()
    if roll > 1:
        returns = returns.rolling(roll).mean().shift(1 - roll)

    if isinstance(source, GroupResult):
        frame = pd.DataFrame(source.codes, index=source.index, columns=source.columns)
        aligned = _align(frame, returns, shift, fillna, -1)
        # Decode only aligned groups. | 只解码对齐后实际出现的组合.
        codes = aligned.to_numpy().ravel()
        max_code = int(codes.max(initial=-1))
        if max_code <= 65535:
            unique = pd.unique(codes)
            selected = unique[unique >= 0]
            labels = source.labels(selected)
            remap = np.full(max_code + 1, -1, dtype=np.int64)
        else:
            # Compact large code ranges. | 压缩大范围编码, 避免分配过大的映射表.
            codes, unique = pd.factorize(codes)
            selected = np.flatnonzero(unique >= 0)
            labels = source.labels(unique[selected])
            remap = np.full(len(unique), -1, dtype=np.int64)
    else:
        aligned = _align(source, returns, shift, fillna, np.nan)
        codes, labels = pd.factorize(aligned.to_numpy().ravel())
        selected = slice(None)
        remap = np.empty(len(labels), dtype=np.int64)
    if not len(labels):
        empty = pd.DataFrame(dtype='float64')
        if not return_stats:
            return empty
        return PortfolioResult(empty, pd.DataFrame(dtype='int64'), pd.DataFrame(dtype='int64'), empty.copy())
    sorted_labels = np.sort(labels)
    remap[selected] = np.searchsorted(sorted_labels, labels)
    weights = None
    if weight is not None:
        if fillna:
            weight = fillna_func(weight, returns.index)
        weight = weight.reindex_like(returns)
        if weight_shift:
            weight = weight.shift(int(weight_shift))
        weights = np.ascontiguousarray(weight.values, dtype=np.float64)
    values = np.ascontiguousarray(returns.values, dtype=np.float64)
    shape = (len(returns), len(labels))
    counts = np.zeros(shape, np.int64) if return_stats else None
    valid = np.zeros(shape, np.int64) if return_stats or min_count > 1 else None
    sums = np.empty(shape, np.float64) if return_stats else None
    result, keep = aggregate(values, codes.reshape(values.shape), weights, remap,
                             len(labels), counts, valid, sums, int(min_count))
    index = returns.index[keep]
    columns = pd.Index(sorted_labels, name='portfolio')

    def frame(data: np.ndarray) -> pd.DataFrame:
        """Build the labeled output table | 构造带标签的输出表"""
        return pd.DataFrame(data[keep], index=index, columns=columns)

    if return_stats:
        return PortfolioResult(frame(result), frame(counts), frame(valid), frame(sums))
    return frame(result)


def portfolio(
    df_obj: pd.DataFrame,
    returns: pd.DataFrame,
    weight: pd.DataFrame | None = None,
    shift: int = 1,
    roll: int = 1,
    fillna: bool = False,
    *,
    return_stats: bool = False,
    weight_shift: int = 0,
    min_count: int = 1,
) -> pd.DataFrame | PortfolioResult:
    """
    ===========================================================================
    Aggregate returns for existing group labels. The standalone function
    defaults to fillna=False.

    Parameters
    ----------
    df_obj : pd.DataFrame
        Date by asset labels. A date with labels is retained even if all
        returns are missing.
    returns : pd.DataFrame
        Asset returns. The sorted index sets the output calendar.
    weight : pd.DataFrame, optional
        Raw asset weights. None gives equal weights.
    shift : int
        Signal lag in rows, default 1. Applied after calendar expansion when
        fillna is True, otherwise before alignment.
    roll : int
        Forward arithmetic mean window including the current row, default 1.
        It averages the current and next roll-1 rows; trailing rows without
        a complete window are NaN.
    fillna : bool
        Carry entire signal and weight rows to new dates, not missing cells
        within a row. Accessors default to True.
    return_stats : bool
        Return membership statistics with returns if True. Default False.
    weight_shift : int
        Nonnegative weight lag after alignment to the return calendar. Default
        0, independent of shift.
    min_count : int
        Minimum valid observations per group, default 1. Only returns are
        masked below this threshold.

    Returns
    -------
    pd.DataFrame or PortfolioResult
        Returns by date and group. Rows with no assigned members are omitted.
        Columns are sorted group labels (lexicographic for string labels).
        With return_stats=True, returns a PortfolioResult containing count,
        valid_count, weight_sum and coverage on the same axes.
    ---------------------------------------------------------------------------
    按照已有分组标签聚合收益. 独立函数默认 fillna=False.

    参数
    --
    df_obj : pd.DataFrame
        日期乘资产的分组标签表. 当日存在标签时, 即使收益全缺失也保留该日.
    returns : pd.DataFrame
        资产收益率. 排序后的日期索引决定输出日历.
    weight : pd.DataFrame, optional
        原始资产权重. 默认 None, 表示等权.
    shift : int
        分组信号滞后行数, 默认 1. fillna=True 时先扩展至收益日历再移位, 否则先按原始行移位.
    roll : int
        含当日的向前算术平均窗口, 默认 1. 对当前行及之后 roll-1 行取均值;
        末尾不足完整窗口的行为 NaN.
    fillna : bool
        按整行延续分组信号及权重至新增日期, 不填补原有行内的缺失值. 访问器默认 True.
    return_stats : bool
        是否同时返回组合成员统计, 默认 False.
    weight_shift : int
        权重对齐收益日历后的滞后行数, 非负, 默认 0, 与 shift 独立.
    min_count : int
        每组最少有效样本数, 默认 1. 低于门槛时只将收益置为 NaN, 保留统计量.

    返回
    --
    pd.DataFrame or PortfolioResult
        行是日期, 列是组合. 没有分配成员的日期会被省略.
        列按标签排序 (字符串标签按字典序). return_stats=True 时返回
        PortfolioResult, 包含同轴的 count, valid_count, weight_sum 和 coverage.
    ---------------------------------------------------------------------------
    """
    return _calculate(df_obj, returns, weight, shift, roll, fillna,
                      return_stats, weight_shift, min_count)


def group_return(
    df: pd.DataFrame,
    returns: pd.DataFrame,
    rule: int | list | np.ndarray | dict = 10,
    order: bool = False,
    weight: pd.DataFrame | None = None,
    shift: int = 1,
    roll: int = 1,
    fillna: bool = True,
    *,
    return_stats: bool = False,
    weight_shift: int = 0,
    min_count: int = 1,
) -> pd.DataFrame | PortfolioResult:
    """
    ===========================================================================
    Compute group returns directly from factor codes without expanding all
    labels to strings. The default sort is independent.

    Parameters
    ----------
    df : pd.DataFrame
        Dates by assets, or by (factor, asset) pairs. Selected factors share
        the sorted intersection of their asset columns.
    returns : pd.DataFrame
        Asset returns. The sorted index sets the output calendar.
    rule : int, list, np.ndarray or dict
        Bin count, increasing edges from 0 to 1, or a dict of rules. A dict
        selects factors and their order; otherwise all factors use first-
        appearance order. Percentiles equal to an upper edge stay in that bin;
        equal values receive sequential ranks and may cross a bin boundary.
        The function defaults to ten bins.
    order : bool
        True ranks the first factor independently and later factors within each
        parent. False ranks every factor independently. Independent sorts
        exclude any missing factor; conditional sorts exclude a missing first
        factor but retain later missing values as digit 0.
    weight : pd.DataFrame, optional
        Raw asset weights. None gives equal weights.
    shift : int
        Signal lag in rows, default 1. Applied after calendar expansion when
        fillna is True, otherwise before alignment.
    roll : int
        Forward arithmetic mean window including the current row, default 1.
        It averages the current and next roll-1 rows; trailing rows without
        a complete window are NaN.
    fillna : bool
        Carry entire signal and weight rows to new dates, not missing cells
        within a row. Accessors default to True.
    return_stats : bool
        Return membership statistics with returns if True. Default False.
    weight_shift : int
        Nonnegative weight lag after alignment to the return calendar. Default
        0, independent of shift.
    min_count : int
        Minimum valid observations per group, default 1. Only returns are
        masked below this threshold.

    Returns
    -------
    pd.DataFrame or PortfolioResult
        Returns by date and group. Rows with no assigned members are omitted.
        Columns are sorted group labels (lexicographic for string labels).
        With return_stats=True, returns a PortfolioResult containing count,
        valid_count, weight_sum and coverage on the same axes.
    ---------------------------------------------------------------------------
    直接用因子编码计算组合收益, 不生成整张字符串标签表. 默认独立分组.

    参数
    --
    df : pd.DataFrame
        行是日期, 列为资产或 (因子, 资产). 多因子取所选因子资产列的交集并升序排列.
    returns : pd.DataFrame
        资产收益率. 排序后的日期索引决定输出日历.
    rule : int, list, np.ndarray or dict
        等分组数, 从 0 到 1 严格递增的边界, 或规则字典. 字典键选择因子并决定顺序;
        否则所有因子按首次出现顺序处理. 百分位等于上界时留在该组; 相同数值获得
        连续排名, 可能跨越分箱边界. 本函数默认十组.
    order : bool
        True 时首因子独立排名, 后续因子在各父组内排名. False 时每个因子独立排名.
        独立分组排除任一因子缺失; 条件分组排除首因子缺失, 后续因子缺失时保留 0 位.
    weight : pd.DataFrame, optional
        原始资产权重. 默认 None, 表示等权.
    shift : int
        分组信号滞后行数, 默认 1. fillna=True 时先扩展至收益日历再移位, 否则先按原始行移位.
    roll : int
        含当日的向前算术平均窗口, 默认 1. 对当前行及之后 roll-1 行取均值;
        末尾不足完整窗口的行为 NaN.
    fillna : bool
        按整行延续分组信号及权重至新增日期, 不填补原有行内的缺失值. 访问器默认 True.
    return_stats : bool
        是否同时返回组合成员统计, 默认 False.
    weight_shift : int
        权重对齐收益日历后的滞后行数, 非负, 默认 0, 与 shift 独立.
    min_count : int
        每组最少有效样本数, 默认 1. 低于门槛时只将收益置为 NaN, 保留统计量.

    返回
    --
    pd.DataFrame or PortfolioResult
        行是日期, 列是组合. 没有分配成员的日期会被省略.
        列按标签排序 (字符串标签按字典序). return_stats=True 时返回
        PortfolioResult, 包含同轴的 count, valid_count, weight_sum 和 coverage.
    ---------------------------------------------------------------------------
    """
    return _calculate(group_codes(df, rule, order), returns, weight, shift, roll,
                      fillna, return_stats, weight_shift, min_count)
