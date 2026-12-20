"""Cross-sectional ranks | 截面排序和条件分箱."""
import numpy as np
from numba import njit, prange


@njit(parallel=True, cache=True)
def rank_into(
    values: np.ndarray,
    codes: np.ndarray,
    edges: np.ndarray,
    conditional: bool,
    previous_radix: int,
    parent_count: int,
) -> None:
    """
    ===========================================================================
    Append one factor digit in place across dates in parallel. Equal values
    receive sequential ranks rather than averaged ranks.

    Parameters
    ----------
    values : np.ndarray
        Date by asset factor values.
    codes : np.ndarray
        Date by asset parent codes updated in place.
    edges : np.ndarray
        Percentile edges including 0 and 1.
    conditional : bool
        Rank within valid parents only. A previous 0 stays in the missing
        branch.
    previous_radix : int
        Radix used to extract the preceding digit.
    parent_count : int
        Number of possible parent codes, including unused combinations.

    Returns
    -------
    None
        The new digit is written to codes.
    ---------------------------------------------------------------------------
    按日期并行, 原地追加一位因子组号. 相同数值获得连续排名而非平均排名.

    参数
    --
    values : np.ndarray
        日期乘资产的因子值.
    codes : np.ndarray
        日期乘资产的父组编码, 原地更新.
    edges : np.ndarray
        包含 0 和 1 的分位边界.
    conditional : bool
        是否只在有效父组内排名. 上一层为 0 时沿用缺失分支.
    previous_radix : int
        用于提取上一层组号的进制.
    parent_count : int
        父组编码空间大小, 包括未出现的组合.

    返回
    --
    None
        新组号直接写回 codes.
    ---------------------------------------------------------------------------
    """
    for i in prange(values.shape[0]):
        _rank_row(values[i], codes[i], edges, conditional, previous_radix, parent_count)


@njit(cache=True)
def _rank_row(
    values: np.ndarray,
    codes: np.ndarray,
    edges: np.ndarray,
    conditional: bool,
    previous_radix: int,
    parent_count: int,
) -> None:
    """
    ===========================================================================
    Sort one cross-section once and advance a separate rank for each parent.
    Equal values receive sequential ranks rather than averaged ranks.

    Parameters
    ----------
    values : np.ndarray
        Single-date factor values.
    codes : np.ndarray
        Single-date parent codes updated in place.
    edges : np.ndarray
        Percentile edges including 0 and 1.
    conditional : bool
        Rank within valid parents only. A previous 0 stays in the missing
        branch.
    previous_radix : int
        Radix used to extract the preceding digit.
    parent_count : int
        Number of possible parent codes, including unused combinations.

    Returns
    -------
    None
        The new digit is written to codes.
    ---------------------------------------------------------------------------
    单日截面只排序一次, 分别推进各父组的名次. 相同数值获得连续排名而非平均排名.

    参数
    --
    values : np.ndarray
        单日截面的因子值.
    codes : np.ndarray
        单日截面的父组编码, 原地更新.
    edges : np.ndarray
        包含 0 和 1 的分位边界.
    conditional : bool
        是否只在有效父组内排名. 上一层为 0 时沿用缺失分支.
    previous_radix : int
        用于提取上一层组号的进制.
    parent_count : int
        父组编码空间大小, 包括未出现的组合.

    返回
    --
    None
        新组号直接写回 codes.
    ---------------------------------------------------------------------------
    """
    asset_count = len(values)
    radix = len(edges)
    # Index observed parents only. | 稀疏分组只为实际出现的父组分配位置.
    sparse = conditional and parent_count > max(256, asset_count)
    lookup = {np.int64(-1): np.int64(-1)}
    capacity = min(parent_count, max(256, asset_count)) if conditional else 1
    counts = np.zeros(capacity, np.int64)
    ranks = np.zeros(capacity, np.int64)
    bins = np.ones(capacity, np.int64)
    positions = np.empty(asset_count, np.int64)
    parents = np.empty(asset_count, np.int64)
    valid_values = np.empty(asset_count, values.dtype)
    valid_size = 0
    for j in range(asset_count):
        prefix = np.int64(codes[j])
        active = not conditional or (prefix >= 0 and prefix % previous_radix != 0)
        if prefix >= 0:
            codes[j] = prefix * radix
        if not active or np.isnan(values[j]):
            if not conditional:
                codes[j] = -1
            continue
        # Rank each factor separately. | 独立排名不因前一因子缺失而排除资产.
        parent = prefix if conditional else 0
        if sparse:
            if parent not in lookup:
                lookup[parent] = len(lookup) - 1
            parent = lookup[parent]
        counts[parent] += 1
        parents[valid_size] = parent
        positions[valid_size] = j
        valid_values[valid_size] = values[j]
        valid_size += 1

    # Sort once; ties take consecutive ranks from each parent cursor.
    # 一次排序; 并列值由各父组游标依次获得连续排名.
    for k in np.argsort(valid_values[:valid_size]):
        parent_id = parents[k]
        ranks[parent_id] += 1
        pct = ranks[parent_id] / counts[parent_id]
        bin_id = bins[parent_id]
        while bin_id < radix - 1 and pct > edges[bin_id]:
            bin_id += 1
        bins[parent_id] = bin_id
        j = positions[k]
        if codes[j] >= 0:
            codes[j] += bin_id
