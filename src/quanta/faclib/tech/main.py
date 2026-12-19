# -*- coding: utf-8 -*-
"""
Created on Thu May 14 16:29:13 2026

@author: Porco Rosso
"""

import numpy as np
import pandas as pd

def rsi(ret: pd.Series, periods: int) -> pd.Series:
    """
    ===========================================================================
    Calculate the relative strength index (RSI) using signed losses.

    Parameters
    ----------
    ret : pd.DataFrame
        Returns with the .f.tradestatus() accessor. The Series in the
        signature lacks this method.
    periods : int
        Rolling window for positive and non-positive return sums.

    Returns
    -------
    pd.DataFrame
        Trading-status filtered values. Missing ratios are set to zero
        before the RSI transformation.
    ---------------------------------------------------------------------------
    使用保留负号的亏损收益计算相对强弱指标 (RSI).

    参数
    ----
    ret : pd.DataFrame
        支持 .f.tradestatus() 的收益率表. 签名标注的 Series 没有该方法.
    periods : int
        正收益与非正收益分别滚动求和的窗口长度.

    返回
    ----
    pd.DataFrame
        按交易状态过滤的指标值. 计算 RSI 前将缺失比值填为零.
    ---------------------------------------------------------------------------
    """
    ag = ret[ret > 0].rolling(periods).sum()
    al = ret[ret <= 0].rolling(periods).sum().replace(0, np.nan)
    rs = ag / al
    rsi = 100 - (100 / (1 + rs.fillna(0))).f.tradestatus()
    return rsi


    
