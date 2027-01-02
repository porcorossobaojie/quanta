# -*- coding: utf-8 -*-
"""
Created on Wed Aug 12 16:07:35 2026

@author: Porco Rosso
"""
from pathlib import Path
from typing import Optional, Union, Any

import pandas as pd

from quanta.libs._mins._connect import main as meta_table
from quanta.config import settings
from quanta.libs.utils import defaults, get_options

TABLE_DIC = {i: {} for i in settings('data').public_keys.minfreq_settings.portfolio_types}
table_info = settings('libs').db.DuckDB.recommend_settings
TABLES = [i.name for i in (Path(table_info.path) / table_info.parquet).iterdir() if i.is_dir()]

for table in TABLES:
    x = meta_table(table=table)
    TABLE_DIC[x.portfolio_type].update({table: x})    
    

class main():
    """
    ===========================================================================
    Main entry point for minute-frequency data across portfolio types.
    It attaches the table readers discovered for the selected type.
    ---------------------------------------------------------------------------
    按资产类型访问分钟频数据的主入口.
    初始化时绑定该类型下发现的数据表读取器.
    ---------------------------------------------------------------------------
    """

    def __init__(self, portfolio_type: str = 'astock') -> None:
        """
        =======================================================================
        Initializes a portfolio reader and attaches its discovered table readers.

        Parameters
        ----------
        portfolio_type : str
            Portfolio type to read (e.g., 'astock', 'afund').
            Default is 'astock'.
        -----------------------------------------------------------------------
        初始化资产类型读取器, 并绑定该类型下已发现的数据表读取器.

        参数
        ----
        portfolio_type : str
            要读取的资产类型 (例如 'astock', 'afund'). 默认为 'astock'.
        -----------------------------------------------------------------------
        """
        self.portfolio_type = portfolio_type
        for name, reader in TABLE_DIC[portfolio_type].items():
            setattr(self, name, reader)

    @property
    def window(self) -> int:
        """Returns the rolling window shared by this portfolio type | 返回当前资产类型各表共享的滚动窗口"""
        return self._window if hasattr(self, '_window') else get_options('mins.window')

    @window.setter
    def window(self, v: int) -> None:
        """Sets the rolling window on every table reader when changed | 窗口变化时更新该资产类型的全部表读取器"""
        if v is not None and getattr(self, '_window', None) != v:
            for table in TABLE_DIC[self.portfolio_type].values():
                table.window = v
            self._window = v

    @defaults('mins')
    def __call__(
        self,
        end: Union[str, pd.Timestamp],
        window: Optional[int] = 1,
        start: Optional[Union[str, pd.Timestamp]] = None,
        table: str = 'eodprices',
        **kwargs: Any
    ) -> Union[pd.Series, pd.DataFrame]:
        """
        =======================================================================
        Reads data ending at the given day with a rolling window.

        Parameters
        ----------
        end : Union[str, pd.Timestamp]
            The end trading day.
        window : int
            Rolling window applied to every table reader. Default is 1.
            Pass None when start is supplied.
        start : Optional[Union[str, pd.Timestamp]]
            Optional start bound. When supplied, pass window=None.
        table : str
            Table suffix appended to portfolio_type, e.g. 'eodprices' selects
            'astockeodprices'. Default is 'eodprices'.
        **kwargs : Any
            Reserved; not forwarded to the table reader.

        Returns
        -------
        Union[pd.Series, pd.DataFrame]
            The requested data slice.
        -----------------------------------------------------------------------
        读取以给定日期结束且带滚动窗口的数据.

        参数
        ----
        end : Union[str, pd.Timestamp]
            结束交易日.
        window : int
            应用到全部表读取器的滚动窗口. 默认为 1.
            指定 start 时传入 None.
        start : Optional[Union[str, pd.Timestamp]]
            可选的起始边界. 指定时必须令 window=None.
        table : str
            拼接到 portfolio_type 后的表后缀, 例如 'eodprices' 会选择
            'astockeodprices'. 默认为 'eodprices'.
        **kwargs : Any
            保留参数, 不会传给表读取器.

        返回
        ----
        Union[pd.Series, pd.DataFrame]
            请求的数据切片.
        -----------------------------------------------------------------------
        """
        # Propagate the window to every table reader. | 将窗口同步到全部表读取器.
        self.window = window
        table = getattr(self, f"{self.portfolio_type}{table}")
        return table(start, end, window)

    @defaults('mins')
    def shift(
        self,
        n: int = 1,
        calendar: str = 'trade_days',
        table: str = 'eodprices'
    ) -> Union[pd.Series, pd.DataFrame]:
        """
        =======================================================================
        Shifts by n calendar positions from the latest cached date and reads
        a window ending there. Raises ValueError when there are too few
        calendar positions in the requested direction.

        Parameters
        ----------
        n : int
            Calendar positions to move from the latest cached date. Positive
            moves to later dates, negative to earlier dates, zero keeps it.
            Default is 1.
        calendar : str
            Calendar series used for positions ('trade_days' or
            'calendar_days'). Default is 'trade_days'.
        table : str
            Table suffix appended to portfolio_type. Default is 'eodprices'.

        Returns
        -------
        Union[pd.Series, pd.DataFrame]
            The data slice ending at the shifted day.
        -----------------------------------------------------------------------
        从最新缓存日期起按日历位置平移 n 期, 读取以平移后日期结束的窗口.
        请求方向上可用日历位置不足时抛出 ValueError.

        参数
        ----
        n : int
            从最新缓存日期起移动的日历位置数. 正数移动到更晚日期,
            负数移动到更早日期, 零保持原日期. 默认为 1.
        calendar : str
            用于确定位置的日历序列 ('trade_days' 或 'calendar_days').
            默认为 'trade_days'.
        table : str
            拼接到 portfolio_type 后的表后缀. 默认为 'eodprices'.

        返回
        ----
        Union[pd.Series, pd.DataFrame]
            以平移后日期结束的数据切片.
        -----------------------------------------------------------------------
        """
        last_day = max(getattr(self, f"{self.portfolio_type}{table}").internal_data.keys())
        if n >= 0:
            day_list = getattr(getattr(self, f"{self.portfolio_type}{table}").calendar, calendar).loc[last_day:]
            if len(day_list) > n:
                end = day_list.iloc[n]
            else:
                raise ValueError(f"max of last day is: {day_list.iloc[-1]}, last day now is: {last_day}, n is: {n}")
        else:
            day_list = getattr(getattr(self, f"{self.portfolio_type}{table}").calendar, calendar).loc[:last_day].iloc[:-1]
            if len(day_list) > -n:
                end = day_list.iloc[n]
            else:
                raise ValueError(f"max of last day is: {day_list.iloc[-1]}, last day now is: {last_day}, n is: {n}")
        return self.__call__(end, window=self.window, table=table)
