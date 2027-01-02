# -*- coding: utf-8 -*-
"""
Created on Wed Feb  4 22:19:29 2026

@author: Porco Rosso
"""

from pathlib import Path

import pandas as pd
from typing import Optional
from quanta.libs._pandas.rollings.core import _rolls as rolls

MODULE_DIR = Path(__file__).parent.name

@pd.api.extensions.register_series_accessor(MODULE_DIR)
class main:
    """
    ===========================================================================
    Pandas Series accessor for rolling window operations. ts_rank() returns
    a Series; max() and min() currently raise AttributeError for Series input.
    ---------------------------------------------------------------------------
    用于滚动窗口操作的 Pandas Series 访问器. ts_rank() 返回 Series;
    Series 输入的 max() 和 min() 当前会抛出 AttributeError.
    ---------------------------------------------------------------------------
    """

    def __init__(self, pandas_obj: pd.Series) -> None:
        """Initializes the Series accessor | 初始化 Series 访问器"""
        self._obj = pandas_obj

    def __call__(
        self,
        window: int,
        min_periods: Optional[int] = None
    ) -> rolls:
        """
        =======================================================================
        Initializes a rolling window object for the Series.

        Parameters
        ----------
        window : int
            The size of the rolling window.
        min_periods : Optional[int]
            Minimum number of non-null observations required in the window.
            Default is None, which uses window.

        Returns
        -------
        rolls
            A rolling window operation container.
        -----------------------------------------------------------------------
        为 Series 初始化滚动窗口对象.

        参数
        ----
        window : int
            滚动窗口的大小.
        min_periods : Optional[int]
            窗口中所需的非空观测数. 默认为 None, 此时使用 window.

        返回
        ----
        rolls
            滚动窗口操作容器.
        -----------------------------------------------------------------------
        """
        x = rolls(self._obj, window, min_periods)
        return x

@pd.api.extensions.register_dataframe_accessor(MODULE_DIR)
class main():
    """
    ===========================================================================
    Pandas DataFrame accessor for rolling window operations.
    ---------------------------------------------------------------------------
    用于滚动窗口操作的 Pandas DataFrame 访问器.
    ---------------------------------------------------------------------------
    """

    def __init__(self, pandas_obj: pd.DataFrame) -> None:
        """Initializes the DataFrame accessor | 初始化 DataFrame 访问器"""
        self._obj = pandas_obj

    def __call__(
        self,
        window: int,
        min_periods: Optional[int] = None
    ) -> rolls:
        """
        =======================================================================
        Initializes a rolling window object for the DataFrame.

        Parameters
        ----------
        window : int
            The size of the rolling window.
        min_periods : Optional[int]
            Minimum number of non-null observations required in the window.
            Default is None, which uses window.

        Returns
        -------
        rolls
            A rolling window operation container.
        -----------------------------------------------------------------------
        为 DataFrame 初始化滚动窗口对象.

        参数
        ----
        window : int
            滚动窗口的大小.
        min_periods : Optional[int]
            窗口中所需的非空观测数. 默认为 None, 此时使用 window.

        返回
        ----
        rolls
            滚动窗口操作容器.
        -----------------------------------------------------------------------
        """
        x = rolls(self._obj, window, min_periods)
        return x
