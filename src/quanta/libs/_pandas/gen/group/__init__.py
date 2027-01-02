"""Factor grouping | 单因子与多因子截面分组."""
from dataclasses import dataclass
from math import prod
from numbers import Integral

import numpy as np
import pandas as pd

from quanta.libs._pandas.gen.group._rank import rank_into

__all__ = ['group']


@dataclass(slots=True)
class GroupResult:
    """
    ===========================================================================
    Store group codes without creating a panel of strings.

    Attributes
    ----------
    codes : np.ndarray
        Signed integer codes. -1 excludes the asset; a zero digit denotes a
        missing conditional bin.
    index : pd.Index
        Signal dates.
    columns : pd.Index
        Sorted asset columns used for calculation.
    radices : tuple of int
        Number of bins plus one per factor, reserving digit 0.
    multi : bool
        Whether the input has factor and asset column levels.
    ---------------------------------------------------------------------------
    保存组合编码, 避免生成整张字符串表.

    属性
    --
    codes : np.ndarray
        有符号整数编码. -1 表示排除该资产, 编码中的 0 位表示条件分组缺失.
    index : pd.Index
        信号日期.
    columns : pd.Index
        用于计算的已排序资产列.
    radices : tuple of int
        各因子的分组数加一, 为 0 组留位.
    multi : bool
        输入列是否分为因子和资产两层.
    ---------------------------------------------------------------------------
    """
    codes: np.ndarray  # -1 excludes an asset; 0 is a missing digit. | -1 排除资产, 0 表示缺失组号.
    index: pd.Index
    columns: pd.Index
    radices: tuple[int, ...]
    multi: bool

    def labels(self, unique: np.ndarray) -> np.ndarray:
        """
        =======================================================================
        Decode distinct codes for display.

        Parameters
        ----------
        unique : np.ndarray
            Distinct packed codes. The caller handles excluded cells.

        Returns
        -------
        np.ndarray
            Numeric bins or underscore-separated factor labels.
        -----------------------------------------------------------------------
        将去重后的编码还原为分组标签.

        参数
        --
        unique : np.ndarray
            去重后的组合编码. 排除值由调用方处理.

        返回
        --
        np.ndarray
            数值组号或以下划线连接的多因子标签.
        -----------------------------------------------------------------------
        """
        if not self.multi:
            return unique.astype(np.float64)
        result = []
        for value in unique.tolist():
            parts = []
            for radix in reversed(self.radices):
                value, digit = divmod(value, radix)
                parts.append(str(digit))
            result.append('_'.join(reversed(parts)))
        return np.asarray(result, dtype=object)

    def frame(self) -> pd.DataFrame:
        """Build the labeled output table | 构造带标签的输出表"""
        if self.multi:
            ids, unique = pd.factorize(self.codes.ravel())
            labels = self.labels(unique)
            labels[unique == -1] = np.nan
            values = labels[ids].reshape(self.codes.shape)
        else:
            values = self.codes.astype(np.float64)
            values[self.codes < 0] = np.nan
        return pd.DataFrame(values, index=self.index, columns=self.columns)


def _edges(rule: int | list | np.ndarray) -> np.ndarray:
    """
    ===========================================================================
    Convert one factor rule to right-closed percentile bins.

    Parameters
    ----------
    rule : int, list or np.ndarray
        Positive bin count or strictly increasing edges including 0 and 1.

    Returns
    -------
    np.ndarray
        One-dimensional array of bin edges.
    ---------------------------------------------------------------------------
    将单个因子的规则转换为右闭分位区间.

    参数
    --
    rule : int, list or np.ndarray
        正整数分组数或包含 0 和 1 的严格递增边界.

    返回
    --
    np.ndarray
        一维分箱边界数组.
    ---------------------------------------------------------------------------
    """
    if isinstance(rule, Integral) and not isinstance(rule, bool):
        if rule < 1:
            raise ValueError('group count must be positive')
        # Use the same division as ranks. | 与排名使用相同除法, 避免边界舍入误差.
        return np.arange(int(rule) + 1, dtype=float) / int(rule)
    edges = np.asarray(rule, dtype=float)
    if (edges.ndim != 1 or len(edges) < 2 or not np.isfinite(edges).all()
            or edges[0] != 0 or edges[-1] != 1 or not (np.diff(edges) > 0).all()):
        raise ValueError('expected strictly increasing percentile edges from 0 to 1')
    return edges


def group_codes(
    df: pd.DataFrame,
    rule: int | list | np.ndarray | dict,
    order: bool,
) -> GroupResult:
    """
    ===========================================================================
    Align asset columns before appending each factor digit to the group code.
    Asset columns are sorted; equal values receive sequential ranks rather
    than averaged ranks and may cross a percentile boundary.

    Parameters
    ----------
    df : pd.DataFrame
        Dates by assets, or by (factor, asset) pairs. Selected factors share
        the sorted intersection of their asset columns.
    rule : int, list, np.ndarray or dict
        Bin count, increasing edges from 0 to 1, or a dict of rules. A dict
        selects factors and their order; otherwise all factors use first-
        appearance order. Percentiles equal to an upper edge stay in that bin.
        The accessor defaults to ten bins.
    order : bool
        True ranks the first factor independently and later factors within
        each parent. False ranks every factor independently on its own
        non-missing values.

    Returns
    -------
    GroupResult
        Packed codes with original dates and sorted asset columns.
    ---------------------------------------------------------------------------
    先对齐资产列, 再逐个因子追加分组编码.
    资产列会排序; 相同数值获得连续排名而非平均排名, 可能跨越分位边界.

    参数
    --
    df : pd.DataFrame
        行是日期, 列为资产或 (因子, 资产). 多因子取所选因子资产列的交集并升序排列.
    rule : int, list, np.ndarray or dict
        等分组数, 从 0 到 1 严格递增的边界, 或规则字典. 字典键选择因子并决定顺序;
        否则所有因子按首次出现顺序处理. 分位数恰好等于上界时归入本组.
        访问器默认十组.
    order : bool
        True 时首因子独立排名, 后续因子在各父组内排名. False 时每个因子均对各
        自的非缺失值独立排名.

    返回
    --
    GroupResult
        包含原始日期和排序后资产列的组合编码.
    ---------------------------------------------------------------------------
    """
    multi = df.columns.nlevels > 1
    if not multi:
        if isinstance(rule, dict):
            raise ValueError('factor rules require MultiIndex columns')
        keys, rules, columns = [None], [_edges(rule)], df.columns
    else:
        if df.columns.nlevels != 2 or not df.columns.is_unique:
            raise ValueError('expected unique (factor, asset) columns')
        factors = df.columns.get_level_values(0)
        keys = list(rule) if isinstance(rule, dict) else list(factors.unique())
        if not keys:
            raise ValueError('at least one factor is required')
        rules = [_edges(rule[k] if isinstance(rule, dict) else rule) for k in keys]
        assets = df.columns.get_level_values(1)
        columns = None
        for key in keys:
            if key not in factors:
                raise KeyError(key)
            current = assets[factors == key]
            columns = current if columns is None else columns.intersection(current, sort=False)
        columns = columns.sort_values()

    radices = tuple(map(len, rules))
    max_code = prod(radices) - 1
    if max_code > np.iinfo(np.int64).max:
        raise OverflowError('too many factor combinations for int64')
    dtype = next(t for t in (np.int8, np.int16, np.int32, np.int64) if max_code <= np.iinfo(t).max)
    codes = np.zeros((len(df), len(columns)), dtype=dtype)
    parent_count = previous_radix = 1
    for i, (key, edges) in enumerate(zip(keys, rules)):
        block = df[key].reindex(columns=columns) if multi else df
        values = block.to_numpy(copy=False)
        if multi or values.dtype.kind not in 'iuf' or values.dtype == np.float16:
            values = block.to_numpy(dtype=np.float64, na_value=np.nan)
        rank_into(np.ascontiguousarray(values), codes, edges, bool(order and i), previous_radix, parent_count)
        previous_radix = len(edges)
        parent_count *= previous_radix
        del values, block
    return GroupResult(codes, df.index, columns, radices, multi)


def group(
    df: pd.DataFrame,
    rule: int | list | np.ndarray | dict,
    order: bool = True,
) -> pd.DataFrame:
    """
    ===========================================================================
    Assign cross-sectional bins by date. Equal values receive sequential ranks,
    not averaged ranks, and may cross a percentile boundary. The accessor
    defaults to order=False; the standalone function defaults to True.

    Parameters
    ----------
    df : pd.DataFrame
        Dates by assets, or by (factor, asset) pairs. Selected factors share
        the sorted intersection of their asset columns.
    rule : int, list, np.ndarray or dict
        Bin count, increasing edges from 0 to 1, or a dict of rules. A dict
        selects factors and their order; otherwise all factors use first-
        appearance order. Percentiles equal to an upper edge stay in that bin.
        The accessor defaults to ten bins.
    order : bool
        True ranks the first factor independently and later factors within
        each parent. False ranks every factor independently on its own
        non-missing values.

    Returns
    -------
    pd.DataFrame
        Date by asset labels. Single-factor labels are floats; multi-factor
        labels are underscore-separated strings. Independent sorts exclude any
        incomplete combination. Conditional sorts exclude a missing first
        factor but retain later missing values as 0 and stop ranking, e.g.
        1_0_0.
    ---------------------------------------------------------------------------
    逐日对因子截面分组. 相同数值获得连续排名而非平均排名, 可能跨越分位边界.
    访问器默认 order=False, 独立函数默认 True.

    参数
    --
    df : pd.DataFrame
        行是日期, 列为资产或 (因子, 资产). 多因子取所选因子资产列的交集并升序排列.
    rule : int, list, np.ndarray or dict
        等分组数, 从 0 到 1 严格递增的边界, 或规则字典. 字典键选择因子并决定顺序;
        否则所有因子按首次出现顺序处理. 分位数恰好等于上界时归入本组.
        访问器默认十组.
    order : bool
        True 时首因子独立排名, 后续因子在各父组内排名. False 时每个因子均对各
        自的非缺失值独立排名.

    返回
    --
    pd.DataFrame
        日期乘资产的分组标签表. 单因子标签为浮点数; 多因子标签为以下划线连接的
        字符串. 独立分组排除任一因子缺失的组合. 条件分组排除首因子缺失的资产,
        后续因子缺失时保留 0 组并停止排名, 如 1_0_0.
    ---------------------------------------------------------------------------
    """
    return group_codes(df, rule, order).frame()
