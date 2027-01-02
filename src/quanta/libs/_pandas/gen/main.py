# -*- coding: utf-8 -*-
"""
Created on Wed Feb  4 21:49:44 2026

@author: Porco Rosso
"""

import numpy as np
from pathlib import Path

import pandas as pd
from typing import Union, Optional, List, Dict
from quanta.libs._pandas.gen.core import *
from quanta.libs._pandas.gen.portfolio import PortfolioResult
from quanta.libs.utils._decorator import defaults, doc_inherit

MODULE_DIR = Path(__file__).parent.name

@pd.api.extensions.register_dataframe_accessor(MODULE_DIR)
class main():
    """
    ===========================================================================
    Pandas DataFrame accessor for generation operations: group, weight,
    portfolio, group_return, cut, d_cut, roll_weight and peaks.
    ---------------------------------------------------------------------------
    用于生成操作的 Pandas DataFrame 访问器, 提供 group, weight,
    portfolio, group_return, cut, d_cut, roll_weight 和 peaks.
    ---------------------------------------------------------------------------
    """

    def __init__(self, pandas_obj: pd.DataFrame) -> None:
        """Initializes the DataFrame accessor | 初始化 DataFrame 访问器"""
        self._obj = pandas_obj

    @defaults('gen')
    @doc_inherit(group)
    def group(
        self,
        rule: Union[int, Dict, List] = np.linspace(0, 1, 11).round(2).tolist(),
        order: bool = False,
    ) -> pd.DataFrame:
        df = group(self._obj, rule=rule, order=order)
        return df

    @doc_inherit(weight)
    def weight(
        self,
        w_df: Optional[pd.DataFrame] = None,
        fillna: bool = True,
        pct: bool = True,
    ) -> pd.DataFrame:
        return weight(self._obj, w_df=w_df, fillna=fillna, pct=pct)

    @defaults('returns')
    @doc_inherit(portfolio)
    def portfolio(
        self,
        returns: pd.DataFrame,
        weight: Optional[pd.DataFrame] = None,
        shift: int = 1,
        roll: int = 1,
        fillna: bool = True,
        *,
        return_stats: bool = False,
        weight_shift: int = 0,
        min_count: int = 1,
    ) -> pd.DataFrame | PortfolioResult:
        return portfolio(
            self._obj, returns, weight, shift, roll, fillna,
            return_stats=return_stats, weight_shift=weight_shift, min_count=min_count,
        )

    @defaults('gen', 'returns')
    @doc_inherit(group_return)
    def group_return(
        self,
        returns: pd.DataFrame,
        rule: Union[int, Dict, List] = 10,
        order: bool = False,
        weight: Optional[pd.DataFrame] = None,
        shift: int = 1,
        roll: int = 1,
        fillna: bool = True,
        *,
        return_stats: bool = False,
        weight_shift: int = 0,
        min_count: int = 1,
    ) -> pd.DataFrame | PortfolioResult:
        return group_return(
            self._obj, returns, rule, order, weight, shift, roll, fillna,
            return_stats=return_stats, weight_shift=weight_shift, min_count=min_count,
        )

    @doc_inherit(cut)
    def cut(
        self,
        right: Union[int, float],
        rng_right: Union[int, float] = 0,
        left: Union[int, float] = 0,
        rng_left: Union[int, float] = 0,
        pct: bool = False,
        ascending: bool = False
    ) -> pd.DataFrame:
        return cut(self._obj, left, right, rng_left, rng_right, pct, ascending)
    
    @doc_inherit(d_cut)
    def d_cut(
        self,
        count: Union[int, List[int]],
        max_count: Union[int, List[int]],
        delay: int = 1
    ) -> pd.DataFrame:
        return d_cut(self._obj, count, max_count, delay)

    @doc_inherit(roll_weight)
    def roll_weight(
        self,
        weight_array: Union[List, np.ndarray, pd.Series],
        fillna: bool = 0
    ) -> pd.DataFrame:
        return roll_weight(self._obj, weight_array, fillna)
    
    @doc_inherit(peaks)
    def peaks(
        self,
        periods = 15,
        top = 0.5,
        bottom = 0.5,
        median = 0.3,
        standard = True,
        smooth = True
    ) -> pd.DataFrame:
        return peaks(self._obj, periods, top, bottom, median, standard, smooth)

@pd.api.extensions.register_series_accessor(MODULE_DIR)
class main():
    """
    ===========================================================================
    Pandas Series accessor for roll_weight; it returns a Series.
    ---------------------------------------------------------------------------
    用于 roll_weight 的 Pandas Series 访问器; 返回 Series.
    ---------------------------------------------------------------------------
    """

    def __init__(self, pandas_obj: pd.Series) -> None:
        """Initializes the Series accessor | 初始化 Series 访问器"""
        self._obj = pandas_obj
    @doc_inherit(roll_weight)
    def roll_weight(
        self,
        weight_array: Union[List, np.ndarray, pd.Series],
        fillna: bool = 0
    ) -> pd.DataFrame:
        return roll_weight(self._obj.to_frame(), weight_array, fillna).iloc[:, 0]
    
