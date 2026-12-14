# -*- coding: utf-8 -*-
"""
Created on Fri Feb 27 16:50:12 2026

@author: Porco Rosso
"""

import pandas as pd
from functools import lru_cache
from typing import Optional, Tuple
from ....config import settings
from ....libs.utils._decorator import doc_inherit

from .core import *
from .._cap.core import *

config = settings('flow')


class class_obj:
    """
    ===========================================================================
    Static utility class registered to Pandas for standalone flow extra
    operations.
    ---------------------------------------------------------------------------
    注册到 Pandas 的静态工具类, 用于独立的数据流额外操作.
    ---------------------------------------------------------------------------
    """
    merge = staticmethod(merge)
    Series = staticmethod(Series)
    DataFrame = staticmethod(DataFrame)
    unit = staticmethod(Unit)
    chain = staticmethod(Chain)
    industry = staticmethod(industry)

setattr(pd, config.extra_pandas_attrname, class_obj)


@pd.api.extensions.register_dataframe_accessor(config.extra_pandas_attrname)
class flow_extra():
    """
    ===========================================================================
    Pandas DataFrame accessor for extended data flow operations, including
    filtering, indexing, and backtesting.
    ---------------------------------------------------------------------------
    用于扩展数据流操作的 Pandas DataFrame 访问器, 包括过滤, 指数成份股和回测.
    ---------------------------------------------------------------------------
    """

    def __init__(self, df_obj: pd.DataFrame) -> None:
        """Initializes the DataFrame accessor | 初始化 DataFrame 访问器"""
        self._obj = df_obj

    @doc_inherit(listing)
    def listing(
        self,
        limit: int,
        portfolio_type: Optional[str] = None
    ) -> pd.DataFrame:
        portfolio_type = self._obj.columns.name.split('_')[0] if portfolio_type is None else portfolio_type
        x = listing(limit, portfolio_type).reindex_like(self._obj).fillna(False)
        return self._obj[x]

    @doc_inherit(not_st)
    def not_st(
        self,
        value: int = 1,
        portfolio_type: Optional[str] = None
    ) -> pd.DataFrame:
        portfolio_type = self._obj.columns.name.split('_')[0] if portfolio_type is None else portfolio_type
        x = not_st(value, portfolio_type).reindex_like(self._obj).fillna(False)
        return self._obj[x]

    @doc_inherit(enstatus)
    def tradestatus(
        self,
        periods: int = None,
        min_periods:int = None,
        portfolio_type: Optional[str] = None
    ) -> pd.DataFrame:
        portfolio_type = self._obj.columns.name.split('_')[0] if portfolio_type is None else portfolio_type
        x = enstatus(portfolio_type, periods, min_periods).reindex_like(self._obj).fillna(False)
        return self._obj[x]

    @doc_inherit(filtered)
    def filtered(
        self,
        listing_limit: int = 126,
        drop_st: int = 1,
        tradestatus: bool = True,
        portfolio_type: Optional[str] = None,
        periods: int = None,
        min_periods:int = None
    ) -> pd.DataFrame:
        portfolio_type = self._obj.columns.name.split('_')[0] if portfolio_type is None else portfolio_type
        x = filtered(listing_limit, drop_st, tradestatus, portfolio_type, periods, min_periods).reindex_like(self._obj).fillna(False)
        return self._obj[x]

    @doc_inherit(trend_old)
    def trend_old(self, periods: int = 21) -> pd.DataFrame:
        return trend_old(self._obj, periods)

    @doc_inherit(trend)
    def trend(
        self,
        periods: int = 21,
        *, method: str = 'corr', normalize: Optional[str] = None,
        min_periods: Optional[int] = None, l2: float = 0.0, dtype=None
    ) -> pd.DataFrame:
        return trend(self._obj, periods, method=method, normalize=normalize,
                     min_periods=min_periods, l2=l2, dtype=dtype)

    @lru_cache(maxsize=2)
    @doc_inherit(index_members)
    def index_members(
        self,
        index_code: str,
        invert: bool = False
    ) -> pd.DataFrame:
        x = index_members(index_code).reindex_like(self._obj).fillna(False)
        x = ~x if invert else x
        return self._obj[x]

    @doc_inherit(label)
    def label(
        self,
        code: Optional[str] = None,
        label_df: Optional[pd.DataFrame] = None,
        portfolio_type: Optional[str] = None
    ) -> pd.DataFrame:
        portfolio_type = self._obj.columns.name.split('_')[0] if portfolio_type is None else portfolio_type
        x = label(code, label_df, portfolio_type)
        reindex_key = list(set(self._obj.columns.names) & set(x.columns.names))[0]
        df = self._obj.reindex(x.columns.get_level_values(reindex_key), axis=1)
        df.columns = x.columns
        x = x.reindex_like(df).fillna(False)
        return df[x]

    @doc_inherit(expand)
    def expand(self, portfolio_type: str = 'astock') -> pd.DataFrame:
        if portfolio_type == 'astock':
            target_df = label(self._obj.columns.name, portfolio_type=portfolio_type)
            x = expand(self._obj, target_df)
            return x
        else:
            raise ValueError('Warning: only support stock -- industry translate...')

    @doc_inherit(info)
    def info(
        self,
        column: str,
        portfolio_type: Optional[str] = None
    ) -> pd.DataFrame:
        return info(self._obj, column, portfolio_type)

    @doc_inherit(ic)
    def ic(
        self,
        shift: int = 1,
        listing_limit: int = 126,
        drop_st: int = 1,
        tradestatus: bool = True,
        portfolio_type: Optional[str] = None
    ) -> pd.Series:
        return ic(self._obj, shift, listing_limit, drop_st, tradestatus, portfolio_type)

    @doc_inherit(ir)
    def ir(
        self,
        listing_limit: int = 126,
        drop_st: int = 1,
        tradestatus: bool = True,
        portfolio_type: Optional[str] = None
    ) -> pd.Series:
        x = self.ic(listing_limit, drop_st, tradestatus, portfolio_type)
        return ir(x)

    @doc_inherit(port)
    def port(
        self,
        ret: Optional[pd.DataFrame] = None,
        listing_limit: int = 126,
        drop_st: int = 1,
        tradestatus: bool = True,
        portfolio_type: Optional[str] = None
    ) -> pd.DataFrame:
        if not hasattr(self, '_internal_port_result'):
            x = port(self._obj, ret, listing_limit, drop_st, tradestatus, portfolio_type)
            self._internal_port_result = x
        x = self._internal_port_result
        return x

    @doc_inherit(corr)
    def corr(self, others: Optional[pd.DataFrame] = None) -> pd.Series:
        return corr(self._obj, others)

    @lru_cache(maxsize=2)
    @doc_inherit(Chain)
    def chain(
        self,
        cash: float = 10000,
        trade_cost: bool = True
    ) -> Chain:
        return Chain(self._obj, cash, trade_cost)

    @doc_inherit(test)
    def test(
        self,
        shift: int = 1
    ) -> 'test':
        return test(self._obj, shift)

    @doc_inherit(concept)
    def concept(
        self,
        label: str,
        label_df: Optional[pd.DataFrame] = None,
        expand: bool = True,
        how: str = 'sum',
        w: Optional[pd.DataFrame] = None,
        portfolio_type: Optional[str] = None
    ) -> pd.DataFrame:
        return concept(self._obj, label, label_df, expand, how, w, portfolio_type)
    
    @doc_inherit(expose)
    def expose(
        self,
        standard=True,
        **kwargs
    ) -> pd.DataFrame:
        return expose(df_obj=self._obj, standard=standard, **kwargs)
    
    @doc_inherit(at)
    def at(self, start=None, end=None, head=1):
        return at(self._obj, start, end, head)


@pd.api.extensions.register_series_accessor(config.extra_pandas_attrname)
class flow_extra_series():
    """
    ===========================================================================
    Pandas Series accessor for extended data flow operations.
    ---------------------------------------------------------------------------
    用于扩展数据流操作的 Pandas Series 访问器.
    ---------------------------------------------------------------------------
    """

    def __init__(self, series_obj: pd.Series) -> None:
        """Initializes the Series accessor | 初始化 Series 访问器"""
        self._obj = series_obj

    @doc_inherit(series_info)
    def info(
        self,
        column: str,
        portfolio_type: Optional[str] = None,
        **kwargs
    ) -> pd.Series:
        return series_info(self._obj, column, portfolio_type, **kwargs)

    @doc_inherit(day_shift)
    def day_shift(self, shift: int = 1, copy: bool = True) -> pd.Series:
        return day_shift(self._obj, shift, copy)

    @doc_inherit(ic_predict)
    def ic_predict(
        self,
        windows: Tuple[int, ...] = (5, 10, 15, 21, 42, 63),
        diff: Tuple[int, ...] = (1,),
        periods: int = 42
    ) -> pd.DataFrame:
        return ic_predict(self._obj, windows, diff, periods)
