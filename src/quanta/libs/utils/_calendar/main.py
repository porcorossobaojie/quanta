# -*- coding: utf-8 -*-
"""
Created on Fri Aug  7 12:29:07 2026

@author: Porco Rosso
"""
from functools import lru_cache
from typing import Optional, Union

import pandas as pd
from quanta.config import settings, login_info
from quanta.libs.db.main import main as db

class main():
    """
    ===========================================================================
    Builds daily calendar days and JoinQuant trade days with configurable
    time offsets. Trade days fall back to a local backup table.
    ---------------------------------------------------------------------------
    构建带可配置时间偏移的每日日历和聚宽交易日; 交易日支持回退至本地备份表.
    ---------------------------------------------------------------------------
    """

    def __init__(
        self,
        start: Union[str, pd.Timestamp],
        bias: str = '19 hours',
        daily_bias: Optional[str] = '15 hours',
        name: Optional[str] = None,
        baktable: str = 'astockeodprices'
    ) -> None:
        """
        =======================================================================
        Initializes the calendar from a start date and time offsets.

        Parameters
        ----------
        start : Union[str, pd.Timestamp]
            First date of both calendars.
        bias : str
            Offset subtracted from today when building calendar days and
            querying JoinQuant. Default is '19 hours'.
        daily_bias : str, optional
            Offset added to both date series. None skips the offset.
            Default is '15 hours'.
        name : str, optional
            Column or index name for dates. None uses flow.config.trade_dt.
        baktable : str
            Backup table used when the JoinQuant request fails.
            Default is 'astockeodprices'.

        Returns
        -------
        None
            Always None.
        -----------------------------------------------------------------------
        用起始日期和时间偏移初始化日历.

        参数
        ----
        start : Union[str, pd.Timestamp]
            两个日历序列的首个日期.
        bias : str
            构建自然日历及向聚宽查询时, 从今天减去的偏移量.
            默认为 '19 hours'.
        daily_bias : str, optional
            加到两个日期序列上的偏移量. None 表示不添加.
            默认为 '15 hours'.
        name : str, optional
            日期的列名或索引名. None 时使用 flow.config.trade_dt.
        baktable : str
            聚宽请求失败时读取的备份表. 默认为 'astockeodprices'.

        返回
        ----
        None
            始终返回 None.
        -----------------------------------------------------------------------
        """
        self.start = pd.to_datetime(start)
        self.bias = bias
        self.daily_bias = daily_bias
        # Preserve explicit source labels. | 数据源指定的索引名优先于公共配置.
        if name is None:
            from quanta import flow
            name = flow.config.trade_dt
        self.name = name
        self.baktable = baktable

    @lru_cache(maxsize=1)
    def _internal_calendar_days(
        self,
        start: Union[str, pd.Timestamp],
        bias: str,
        daily_bias: Optional[str],
        name: str
    ) -> pd.Series:
        """Builds the daily calendar series with the configured biases | 构建带配置偏置的每日日历序列"""
        calendar_days = pd.date_range(
            start = start,
            freq = 'd',
            end = pd.Timestamp.today() - pd.Timedelta(bias),
            name = name)
        if daily_bias is not None:
            calendar_days = calendar_days + pd.Timedelta(daily_bias)
        calendar_days = pd.Series(calendar_days, index = calendar_days)
        return calendar_days

    @property
    def calendar_days(self) -> pd.Series:
        """Returns the daily calendar series | 返回每日日历序列"""
        x = self._internal_calendar_days(self.start, self.bias, self.daily_bias, self.name)
        return x

    @lru_cache(maxsize=1)
    def _internal_trade_days(
        self,
        start: Union[str, pd.Timestamp],
        bias: str,
        daily_bias: Optional[str],
        name: str
    ) -> pd.Series:
        """
        =======================================================================
        Fetches JoinQuant trade days from start through today minus bias.
        On any exception, reads the backup column, removes the stored data
        time bias, filters from start, then sorts and deduplicates. The
        optional daily_bias is added in both branches.
        -----------------------------------------------------------------------
        从 start 到 今天减 bias 获取聚宽交易日. 任意异常时读取备份表列,
        扣除数据存储时的时间偏移, 从 start 起筛选后排序并去重.
        两个分支都会应用可选的 daily_bias.
        -----------------------------------------------------------------------
        """
        try:
            import jqdatasdk as jq
            jq.auth(**login_info('account').joinquant)
            trade_days = pd.to_datetime(
                jq.get_trade_days(
                    start,
                    pd.Timestamp.today() - pd.Timedelta(bias)
                )
            )
            trade_days.name = name

        except Exception:
            # Use stored trade dates on any exception. | 任意异常时回退到本地存储的交易日.
            trade_days = db().__read__(
                table = self.baktable,
                columns = name).iloc[:, 0] - pd.Timedelta(settings('data').public_keys.recommend_settings.time_bias)
            trade_days = pd.to_datetime(
                sorted(
                    trade_days[trade_days >= pd.to_datetime(start)].unique()
                )
            ).rename(name)
        if daily_bias is not None:
            trade_days = trade_days + pd.Timedelta(daily_bias)
        trade_days =  pd.Series(trade_days, index = trade_days)
        return trade_days

    @property
    def trade_days(self) -> pd.Series:
        """Returns the trade day series | 返回交易日序列"""
        x = self._internal_trade_days(self.start, self.bias, self.daily_bias, self.name)
        return x

    def units(
        self,
        start: Optional[Union[str, pd.Timestamp]] = None,
        end: Optional[Union[str, pd.Timestamp]] = None,
        window: Optional[int] = None,
        day_set: str = 'trade_days'
    ) -> pd.Series:
        """
        =======================================================================
        Selects a slice of days bounded by start, end, or a window of length.
        Exactly one of start, end and window must be None. Bounds are
        inclusive. With start and window, take the first window rows; with
        end and window, take the last window rows.

        Parameters
        ----------
        start : Optional[Union[str, pd.Timestamp]]
            The start bound. Default is None.
        end : Optional[Union[str, pd.Timestamp]]
            The end bound. Default is None.
        window : Optional[int]
            The number of days to keep. Default is None.
        day_set : str
            Which day series to use ('trade_days' or 'calendar_days').
            Default is 'trade_days'.

        Returns
        -------
        pd.Series
            The selected day slice.
        -----------------------------------------------------------------------
        按 start, end 或 window 长度选取一段日期切片.
        start, end 和 window 中必须恰好一个为 None. 起止边界均包含.
        与 start 同用窗口时取前 window 行, 与 end 同用时取后 window 行.

        参数
        ----
        start : Optional[Union[str, pd.Timestamp]]
            起始边界. 默认为 None.
        end : Optional[Union[str, pd.Timestamp]]
            结束边界. 默认为 None.
        window : Optional[int]
            保留的天数. 默认为 None.
        day_set : str
            使用的日期序列 ('trade_days' 或 'calendar_days'). 默认为 'trade_days'.

        返回
        ----
        pd.Series
            选取的日期切片.
        -----------------------------------------------------------------------
        """
        # Exactly one selector must be omitted. | 三个选择参数中必须恰好一个省略.
        parameter_bool = [i is None for i in [start, end, window]]
        if all(parameter_bool) or not any(parameter_bool):
            raise ValueError("<start>, <end>, <window> must have 2 not None values and 1 None value")
        days = getattr(self, day_set)
        if start is not None:
            days = days.loc[pd.to_datetime(start):]
            if window is not None:
                days = days.iloc[:window]
        if end is not None:
            days = days.loc[:pd.to_datetime(end)]
            if window is not None:
                days = days.iloc[-window:]
        return days
