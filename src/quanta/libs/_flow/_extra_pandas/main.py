# -*- coding: utf-8 -*-
"""
Created on Fri Feb 27 16:50:12 2026

@author: Porco Rosso
"""

import pandas as pd
from quanta.libs._pandas.gen.portfolio import PortfolioResult as _PortfolioResult
from functools import lru_cache
from typing import Optional, Tuple
from quanta.libs.utils._decorator import defaults, doc_inherit
from quanta.libs.utils._options import group_values
from quanta.libs._pandas._options import accessor_name, options_api, register

from quanta.libs._flow._extra_pandas.core import *
from quanta.libs._flow._extra_pandas.core import _filter_defaults
from quanta.libs._flow._cap.core import *


@register
class class_obj(options_api):
    """
    ===========================================================================
    Static utility class registered to Pandas for standalone flow extra
    operations. Experiment defaults are available through set_options,
    options, and default_options.
    ---------------------------------------------------------------------------
    注册到 Pandas 的静态工具类, 用于独立的数据流额外操作.
    实验默认值通过 set_options, options 和 default_options 访问.
    ---------------------------------------------------------------------------
    """
    merge = staticmethod(merge)
    Series = staticmethod(Series)
    DataFrame = staticmethod(DataFrame)
    unit = staticmethod(Unit)
    chain = staticmethod(Chain)
    industry = staticmethod(industry)


@pd.api.extensions.register_dataframe_accessor(accessor_name)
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

    @defaults('flow.listing')
    @doc_inherit(listing)
    def listing(
        self,
        limit: int = 126,
        portfolio_type: Optional[str] = None
    ) -> pd.DataFrame:
        portfolio_type = self._obj.columns.name.split('_')[0] if portfolio_type is None else portfolio_type
        x = listing(limit, portfolio_type).reindex_like(self._obj).fillna(False)
        return self._obj[x]

    @defaults('flow.not_st')
    @doc_inherit(not_st)
    def not_st(
        self,
        value: Optional[int] = 1,
        portfolio_type: Optional[str] = None
    ) -> pd.DataFrame:
        if value is None:
            return self._obj.copy()
        portfolio_type = self._obj.columns.name.split('_')[0] if portfolio_type is None else portfolio_type
        x = not_st(value, portfolio_type).reindex_like(self._obj).fillna(False)
        return self._obj[x]

    @defaults('flow.tradestatus')
    @doc_inherit(enstatus)
    def tradestatus(
        self,
        periods: Optional[int] = 126,
        min_periods: Optional[int] = None,
        portfolio_type: Optional[str] = None
    ) -> pd.DataFrame:
        portfolio_type = self._obj.columns.name.split('_')[0] if portfolio_type is None else portfolio_type
        x = enstatus(portfolio_type, periods, min_periods).reindex_like(self._obj).fillna(False)
        return self._obj[x]

    @_filter_defaults('flow.tradestatus')
    @doc_inherit(filtered)
    def filtered(
        self,
        listing_limit: int = 126,
        drop_st: Optional[int] = 1,
        tradestatus: bool = True,
        portfolio_type: Optional[str] = None,
        periods: Optional[int] = 126,
        min_periods: Optional[int] = None
    ) -> pd.DataFrame:
        portfolio_type = self._obj.columns.name.split('_')[0] if portfolio_type is None else portfolio_type
        x = filtered(listing_limit, drop_st, tradestatus, portfolio_type, periods, min_periods).reindex_like(self._obj).fillna(False)
        return self._obj[x]

    def event(self, periods: int, *, mask: Optional[pd.DataFrame] = None,
              threshold: float = 0.0, min_periods: int = 1):
        """
        =======================================================================
        Track events independently by column and carry each result forward
        until the next event. Only finite values can trigger events.

        Parameters
        ----------
        periods : int
            Maximum number of events to retain, including the latest one.
        mask : pd.DataFrame, optional
            Boolean triggers aligned by row and column labels. Missing flags
            are False. Leave threshold at zero when supplying a mask.
        threshold : float, default 0.0
            Without a mask, the absolute row difference must exceed this
            nonnegative cutoff. Use the value itself if the difference is NaN.
        min_periods : int, default 1
            Minimum observations for rolling statistics, from 1 to periods.

        Returns
        -------
        event_window
            lag(0) selects the latest event. With at least five slots,
            mean(4, offset=1) averages the preceding four events.
        -----------------------------------------------------------------------
        各列独立识别事件, 将结果沿用到下次事件发生前. 只有有限值可触发事件.

        参数
        ----
        periods : int
            窗口最多保留的事件数, 包含最新一次事件.
        mask : pd.DataFrame, 可选
            按行列标签对齐的布尔触发条件, 缺失标记视为 False.
            传入时 threshold 须为零.
        threshold : float, 默认 0.0
            未传 mask 时, 相邻行差值的绝对值须严格大于该非负阈值.
            差值缺失时用当前值的绝对值比较.
        min_periods : int, 默认 1
            滚动统计所需的最少观测数, 取值范围为 1 到 periods.

        返回
        ----
        event_window
            lag(0) 取最新事件值. 窗口至少有五个位置时,
            mean(4, offset=1) 计算此前四次事件的均值.
        -----------------------------------------------------------------------
        """
        # Load the window implementation on demand. | 调用时再加载事件窗口实现.
        from quanta.libs._pandas.gen.event import event_window
        return event_window(self._obj, periods, mask=mask, threshold=threshold, min_periods=min_periods)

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

    @_filter_defaults('returns')
    @doc_inherit(ic)
    def ic(
        self,
        shift: int = 1,
        listing_limit: int = 126,
        drop_st: Optional[int] = 1,
        tradestatus: bool = True,
        portfolio_type: Optional[str] = None,
        *,
        fillna: bool = True,
    ) -> pd.Series:
        return ic(self._obj, shift, listing_limit, drop_st, tradestatus, portfolio_type, fillna=fillna)

    @_filter_defaults('flow.ir')
    @doc_inherit(ir)
    def ir(
        self,
        listing_limit: int = 126,
        drop_st: Optional[int] = 1,
        tradestatus: bool = True,
        portfolio_type: Optional[str] = None,
        *,
        periods: int = 126,
    ) -> pd.Series:
        x = self.ic(
            listing_limit=listing_limit,
            drop_st=drop_st,
            tradestatus=tradestatus,
            portfolio_type=portfolio_type
        )
        return ir(x, periods=periods)

    @_filter_defaults('gen', 'returns')
    @doc_inherit(port)
    def port(
        self,
        ret: Optional[pd.DataFrame] = None,
        listing_limit: int = 126,
        drop_st: Optional[int] = 1,
        tradestatus: bool = True,
        portfolio_type: Optional[str] = None,
        *,
        rule: int | list | dict = 10,
        order: bool = False,
        weight: str | pd.DataFrame | None = None,
        shift: int = 1,
        roll: int = 1,
        fillna: bool = True,
        weight_shift: int = 0,
        min_count: int = 1,
        return_stats: bool = False,
        start_date: str | pd.Timestamp | None = '2017',
    ) -> pd.DataFrame | _PortfolioResult:
        return port(
            self._obj, ret, listing_limit, drop_st, tradestatus, portfolio_type,
            rule=rule, order=order, weight=weight, shift=shift, roll=roll,
            fillna=fillna, weight_shift=weight_shift, min_count=min_count,
            return_stats=return_stats, start_date=start_date,
        )

    @doc_inherit(corr)
    def corr(self, others: Optional[pd.DataFrame] = None) -> pd.Series:
        return corr(self._obj, others)

    @defaults('flow.chain')
    @doc_inherit(Chain)
    def chain(
        self,
        cash: float = 10000,
        trade_cost: bool = True
    ) -> Chain:
        cap = tuple(group_values('flow.cap').items())
        return self._chain(cash, trade_cost, cap)

    @lru_cache(maxsize=2)
    def _chain(self, cash: float, trade_cost: bool, cap: tuple) -> Chain:
        return Chain(self._obj, cash, trade_cost, _cap=cap)

    @defaults('flow.test')
    @doc_inherit(test)
    def test(
        self,
        shift: int = 1,
        *,
        cost: float = 0.00075,
        limit: float = 0.01
    ) -> 'test':
        return test(self._obj, shift, cost=cost, limit=limit)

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


@pd.api.extensions.register_series_accessor(accessor_name)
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
