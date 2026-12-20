"""Per-date portfolio reductions | 按交易日并行聚合."""
import numpy as np
from numba import njit, prange


@njit(parallel=True, cache=True, error_model='numpy')
def aggregate(
    returns: np.ndarray,
    codes: np.ndarray,
    weights: np.ndarray | None,
    remap: np.ndarray,
    groups: int,
    counts: np.ndarray | None,
    valid: np.ndarray | None,
    sums: np.ndarray | None,
    minimum: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    ===========================================================================
    Accumulate weighted returns and optional statistics in parallel by date.

    Parameters
    ----------
    returns : np.ndarray
        Aligned asset returns.
    codes : np.ndarray
        Group codes with negative values excluded.
    weights : np.ndarray, optional
        Aligned raw weights or None for equal weights. Values are not
        normalized or clipped; NaNs skip a member and zero still counts as valid.
    remap : np.ndarray
        Map codes to sorted output columns.
    groups : int
        Number of output groups.
    counts : np.ndarray, optional
        Output buffer for assigned members.
    valid : np.ndarray, optional
        Output buffer for members with non-missing return and weight.
    sums : np.ndarray, optional
        Output buffer for valid weight sums.
    minimum : int
        Minimum valid members required for a return.

    Returns
    -------
    tuple of np.ndarray
        Group returns and a row mask indicating at least one assigned member.
    ---------------------------------------------------------------------------
    按日期并行累计加权收益及可选统计量.

    参数
    --
    returns : np.ndarray
        已对齐的资产收益.
    codes : np.ndarray
        分组编码, 负值表示排除.
    weights : np.ndarray, optional
        已对齐的原始权重, None 表示等权. 权重不归一化也不裁剪; NaN 跳过成员,
        零权重仍计为有效.
    remap : np.ndarray
        将编码映射到排序后的输出列.
    groups : int
        输出组合数.
    counts : np.ndarray, optional
        成员数输出缓冲区.
    valid : np.ndarray, optional
        收益与权重均非缺失的成员数输出缓冲区.
    sums : np.ndarray, optional
        有效权重和输出缓冲区.
    minimum : int
        计算收益所需的最少有效成员数.

    返回
    --
    tuple of np.ndarray
        组合收益矩阵及标识当日至少有一个成员的行掩码.
    ---------------------------------------------------------------------------
    """
    # Numba specializes both paths. | 等权和加权分别编译.
    rows, cols = returns.shape
    result = np.zeros((rows, groups), np.float64)
    keep = np.zeros(rows, np.bool_)
    for i in prange(rows):
        weight_total = np.zeros(groups, np.float64)
        for j in range(cols):
            key = codes[i, j]
            if key < 0:
                continue
            group_id = remap[key]
            if group_id < 0:
                continue
            keep[i] = True  # Keep labeled dates. | 有分组即保留该日.
            if counts is not None:
                counts[i, group_id] += 1  # Count before filtering. | 先统计成员数.
            asset_return = returns[i, j]
            if np.isnan(asset_return):
                continue
            asset_weight = 1.0 if weights is None else weights[i, j]
            if not np.isnan(asset_weight):
                result[i, group_id] += asset_return * asset_weight
                weight_total[group_id] += asset_weight
                if valid is not None:
                    valid[i, group_id] += 1
        for group_id in range(groups):
            if sums is not None:
                sums[i, group_id] = weight_total[group_id]
            if valid is not None and valid[i, group_id] < minimum:
                result[i, group_id] = np.nan
            else:
                result[i, group_id] /= weight_total[group_id]
    return result, keep
