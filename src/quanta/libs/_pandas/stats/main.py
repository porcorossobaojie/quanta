# -*- coding: utf-8 -*-
"""
Created on Wed Feb  4 22:29:28 2026

@author: Porco Rosso
"""

import statsmodels as sm
import numpy as np
from pathlib import Path

import pandas as pd
from typing import Optional, Union, Tuple, List, Dict, Any
from quanta.libs._pandas.stats.core import *
from quanta.libs.utils._decorator import defaults, doc_inherit
MODULE_DIR = Path(__file__).parent.name

@pd.api.extensions.register_dataframe_accessor(MODULE_DIR)
class main():
    """
    ===========================================================================
    Pandas DataFrame accessor for statistical operations: standard, const,
    OLS, neutral, expose and z.
    ---------------------------------------------------------------------------
    用于统计操作的 Pandas DataFrame 访问器, 提供 standard, const, OLS, neutral,
    expose 和 z.
    ---------------------------------------------------------------------------
    """

    def __init__(self, pandas_obj: pd.DataFrame) -> None:
        """Initializes the DataFrame accessor | 初始化 DataFrame 访问器"""
        self._obj = pandas_obj

    @defaults('stats.standard')
    @doc_inherit(standard)
    def standard(
        self,
        method: str = 'gauss',
        rank: Tuple[Optional[float], Optional[float]] = (-5, 5),
        axis: int = 1
    ) -> pd.DataFrame:
        x = standard(self._obj, method=method, rank=rank, axis=axis)
        return x

    @doc_inherit(const)
    def const(
        self,
        columns: Optional[List[Any]] = None,
        prefix: Optional[Union[str, List[str]]] = None,
        sep: str = ''
    ) -> pd.DataFrame:
        return const(self._obj, columns=columns, prefix=prefix, sep=sep)

    @doc_inherit(OLS)
    def OLS(
        self,
        const: bool = True,
        roll: Optional[int] = None,
        min_periods: Optional[int] = None,
        dropna: bool = True,
        keys: Tuple[int, int] = (0, -1),
        returns: type = list,
        weight: Optional[pd.DataFrame] = None
    ) -> Union[Dict[Any, sm.regression.linear_model.RegressionResultsWrapper], List[sm.regression.linear_model.RegressionResultsWrapper]]:
        return OLS(self._obj, const=const, roll=roll, min_periods=min_periods, dropna=dropna, keys=keys, returns=returns, weight=weight)

    @defaults('stats.neutral')
    def neutral(
        self,
        const: bool = True,
        neu_axis: int = 1,
        periods: Optional[int] = None,
        w: Optional[Union[pd.DataFrame, pd.Series, np.ndarray]] = None,
        l2: float = 1e-7,
        resid: bool = True,
        dtype: Any = None,
        **key_factors: Union[pd.DataFrame, pd.Series, np.ndarray]
    ) -> Any:
        """
        =======================================================================
        OLS/WLS with shared vectors and lazy rolling residuals. Defaults here are
        l2=1e-7 and resid=True; core neutral() uses l2=0 and resid=False.

        DataFrames align on both axes. Series align to the sample axis; 1-D arrays
        match that axis or are repeated within every window. Nonpositive or
        nonfinite weights are excluded from fitting. Nonrolling resid is a
        DataFrame. Rolling resid is a lazy rolling_residual object; use .values to
        materialize, .std() for the original residual RMS, and .centered_std() for
        centered deviation.
        -----------------------------------------------------------------------
        使用共享向量和延迟滚动残差的 OLS/WLS. 此处默认 l2=1e-7, resid=True;
        核心函数 neutral() 默认 l2=0, resid=False.

        DataFrame 按双轴对齐. Series 按样本轴对齐; 一维数组匹配该轴, 或在每个窗口中
        重复. 非正或非有限的权重不参与拟合. 非滚动 resid 为 DataFrame. 滚动 resid
        为延迟计算的 rolling_residual 对象; 用 .values 展开, .std() 计算原版残差
        均方根, .centered_std() 计算去均值标准差.
        -----------------------------------------------------------------------
        """
        return neutral(self._obj, const, neu_axis, periods, w, l2, resid, dtype, **key_factors)

    @doc_inherit(expose)
    def expose(
        self,
        *xs: Tuple[pd.DataFrame, float],
        limit: float = 0.05,
        max_iter: int = 2
    ) -> pd.DataFrame:
        return expose(self._obj, *xs, limit = limit, max_iter=max_iter)

    @doc_inherit(z)
    def z(
        self,
        periods: Optional[int] = None,
        min_periods: Optional[int] = None
    ) -> Union[pd.Series, pd.DataFrame]:
        return z(self._obj, periods, min_periods)

@pd.api.extensions.register_series_accessor(MODULE_DIR)
class main():
    """
    ===========================================================================
    Pandas Series accessor for statistical operations: standard, const and z.
    ---------------------------------------------------------------------------
    用于统计操作的 Pandas Series 访问器, 提供 standard, const 和 z.
    ---------------------------------------------------------------------------
    """

    def __init__(self, pandas_obj: pd.Series) -> None:
        """Initializes the Series accessor | 初始化 Series 访问器"""
        self._obj = pandas_obj

    @defaults('stats.standard')
    @doc_inherit(standard)
    def standard(
        self,
        method: str = 'gauss',
        rank: Tuple[Optional[float], Optional[float]] = (-5, 5)
    ) -> pd.Series:
        return standard(self._obj, method=method, rank=rank, axis=None)

    @doc_inherit(const)
    def const(
        self,
        prefix: Optional[str] = None,
        sep: str = ''
    ) -> pd.DataFrame:
        return const(self._obj, prefix=prefix, sep=sep)

    @doc_inherit(z)
    def z(
        self,
        periods: Optional[int] = None,
        min_periods: Optional[int] = None
    ) -> Union[pd.Series, pd.DataFrame]:
        return z(self._obj, periods, min_periods)
