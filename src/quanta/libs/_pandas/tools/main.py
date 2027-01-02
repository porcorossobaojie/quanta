# -*- coding: utf-8 -*-
"""
Created on Wed Feb  4 21:52:33 2026

@author: Porco Rosso
"""

import numpy as np
from pathlib import Path

import pandas as pd
from typing import Union, List, Any
from quanta.libs._pandas.tools.core import *
from quanta.libs.utils._decorator import doc_inherit

MODULE_DIR = Path(__file__).parent.name


@pd.api.extensions.register_dataframe_accessor(MODULE_DIR)
class main():
    """
    ===========================================================================
    Pandas DataFrame accessor for utility tools: fillna, shift, log and
    array_roll. array_roll passes DataFrame.values to the NumPy helper.
    ---------------------------------------------------------------------------
    用于实用工具的 Pandas DataFrame 访问器, 提供 fillna, shift, log 和
    array_roll. array_roll 将 DataFrame.values 传给 NumPy 辅助函数.
    ---------------------------------------------------------------------------
    """

    def __init__(self, pandas_obj: pd.DataFrame) -> None:
        """Initializes the DataFrame accessor | 初始化 DataFrame 访问器"""
        self._obj = pandas_obj

    @doc_inherit(fillna)
    def fillna(
        self,
        fill_list: List[Any]
    ) -> pd.DataFrame:
        return fillna(self._obj, fill_list)

    @doc_inherit(shift)
    def shift(
        self,
        n: int = 1
    ) -> pd.DataFrame:
        return shift(self._obj, n)

    @doc_inherit(log)
    def log(
        self,
        bias_adj: Union[int, float] = 1,
        abs_adj: bool = True
    ) -> pd.DataFrame:
        return log(self._obj, bias_adj, abs_adj)

    @doc_inherit(array_roll)
    def array_roll(
        self,
        periods: int
    ) -> np.ndarray:
        return array_roll(self._obj.values, periods)


@pd.api.extensions.register_series_accessor(MODULE_DIR)
class main():
    """
    ===========================================================================
    Pandas Series accessor for utility tools, specifically logarithmic
    transformations.
    ---------------------------------------------------------------------------
    用于实用工具的 Pandas Series 访问器, 特指对数变换.
    ---------------------------------------------------------------------------
    """

    def __init__(self, pandas_obj: pd.Series) -> None:
        """Initializes the Series accessor | 初始化 Series 访问器"""
        self._obj = pandas_obj

    @doc_inherit(log)
    def log(
        self,
        bias_adj: Union[int, float] = 1,
        abs_adj: bool = True
    ) -> pd.Series:
        return log(self._obj, bias_adj, abs_adj)


class class_obj:
    """
    ===========================================================================
    Static helper class bound to pd.tools. It exposes halflife and array_roll.
    ---------------------------------------------------------------------------
    绑定到 pd.tools 的静态辅助类, 提供 halflife 和 array_roll.
    ---------------------------------------------------------------------------
    """
    halflife = staticmethod(halflife)
    array_roll = staticmethod(array_roll)


setattr(pd, MODULE_DIR, class_obj)
