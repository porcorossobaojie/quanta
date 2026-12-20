# -*- coding: utf-8 -*-
"""
Created on Wed Aug 12 15:42:44 2026

@author: Porco Rosso
"""
from pathlib import Path
from cachetools import LRUCache
from typing import Optional, Union, Dict
import pandas as pd
from quanta.libs.db.main import main as db
from quanta.config import settings
from quanta.libs.utils import calendar as cal
"""

from ...db.main import main as db
from ....config import settings
from ....libs.utils import calendar as cal

"""
config = settings('data').public_keys
columns_info = config.minfreq_settings.key

class main(type('recommend_settings', (), config.minfreq_settings.key), db):
    """
    ===========================================================================
    Table reader for one minute-frequency table. It inherits the configured
    database facade and minfreq key settings, with a shared calendar helper.
    ---------------------------------------------------------------------------
    单张分钟表的读取类. 继承配置的数据库门面及分钟频键设置, 并使用共享日历工具.
    ---------------------------------------------------------------------------
    """
    date_start = pd.to_datetime(config.minfreq_settings.key.date_start)
    calendar = cal(
        start = config.minfreq_settings.key.date_start,
        daily_bias = None,
        name = columns_info.trade_dt,
        baktable = 'aindexeodprices'
    )

    @property
    def portfolio_type(self) -> Optional[str]:
        """
        =======================================================================
        Determines the portfolio type from the table name. Returns 'other' when
        no configured type matches.

        Returns
        -------
        Optional[str]
            The identified portfolio type (e.g., 'astock', 'afund').
        -----------------------------------------------------------------------
        根据表名确定资产类型. 没有匹配的配置类型时返回 'other'.

        返回
        ----
        Optional[str]
            识别出的投资组合类型 (例如 'astock', 'afund').
        -----------------------------------------------------------------------
        """
        for i in config.recommend_settings.portfolio_types:
            if i in self.table:
                return i
        return 'other'

    @property
    def code(self) -> str:
        """
        =======================================================================
        Returns the security code column name as '<portfolio_type>_code'.

        Returns
        -------
        str
            The code column name (e.g., 'astock_code').
        -----------------------------------------------------------------------
        以 '<portfolio_type>_code' 的形式返回当前资产类型的证券代码列名.

        返回
        ----
        str
            代码列名 (例如 'astock_code').
        -----------------------------------------------------------------------
        """
        attr = f"{self.portfolio_type}_code"
        return attr

    def __read_from_db__(
        self,
        date,
        ):
        """
        =======================================================================
        Reads the Parquet partition for a trading date and transposes it. The
        result is indexed by minute timestamp, with field and code columns.

        Parameters
        ----------
        date : date-like
            Trading date used in the date=<date> partition.

        Returns
        -------
        pd.DataFrame
            Minute-timestamp-indexed data with (field, code) columns.
        -----------------------------------------------------------------------
        读取指定交易日的 Parquet 分区并转置. 结果以分钟时间戳为索引,
        列为字段和证券代码.

        参数
        ----
        date : date-like
            用于 date=<date> 分区目录的交易日期.

        返回
        ----
        pd.DataFrame
            以分钟时间戳为索引, 列为 (字段, 证券代码) 的 DataFrame.
        -----------------------------------------------------------------------
        """
        path = Path(self.path) / self.parquet / self.table /f"date={date}"
        df = self.__read_parquet__(path)
        df = df.T
        return df

    @property
    def window(self) -> int:
        """Returns cache capacity; initializes a one-entry cache if absent | 返回缓存容量; 缓存不存在时创建容量为 1 的缓存"""
        if not hasattr(self, '_internal_data'):
            self._internal_data = LRUCache(1)
            return 1
        else:
            return self._internal_data.maxsize

    @window.setter
    def window(self, v: int) -> None:
        """Rebuilds the cache at the new capacity and copies existing entries; None keeps it | 按新容量重建缓存并复制已有条目; None 表示保持不变"""
        if  (v is not None) & (v != self.window):
            x = self.internal_data
            self._internal_data = LRUCache(v)
            self._internal_data.update(x)

    @property
    def start(self) -> Optional[pd.Timestamp]:
        """Earliest date in the initialized cache, or None when it is empty | 返回已初始化缓存中的最早日期, 缓存为空时返回 None"""
        return min(self._internal_data.keys()) if len(self._internal_data.keys()) else None

    @property
    def end(self) -> Optional[pd.Timestamp]:
        """Latest date in the initialized cache, or None when it is empty | 返回已初始化缓存中的最晚日期, 缓存为空时返回 None"""
        return max(self._internal_data.keys()) if len(self._internal_data.keys()) else None

    @property
    def internal_data(self) -> LRUCache:
        """Returns the internal LRU cache, creating a one-entry cache if absent | 返回内部 LRU 缓存, 不存在时创建容量为 1 的缓存"""
        if not hasattr(self, '_internal_data'):
            self._internal_data = LRUCache(1)
        return self._internal_data

    def __read_from_internal__(
        self,
        dates: pd.Series
    ) -> Dict[pd.Timestamp, pd.DataFrame]:
        """
        =======================================================================
        Reads each requested date from the LRU cache or its Parquet partition.
        If the batch exceeds cache capacity, a new cache is created and
        populated with this batch only. Returns a dict keyed by requested dates.

        Parameters
        ----------
        dates : pd.Series
            Dates to load, usually from calendar.units().

        Returns
        -------
        Dict[pd.Timestamp, pd.DataFrame]
            Requested dates mapped to their minute-data frames.
        -----------------------------------------------------------------------
        逐个从 LRU 缓存或 Parquet 分区读取请求日期. 批次大于缓存容量时,
        新建批次大小的缓存并仅写入本批次. 返回以请求日期为键的字典.

        参数
        ----
        dates : pd.Series
            要加载的日期序列, 通常来自 calendar.units().

        返回
        ----
        Dict[pd.Timestamp, pd.DataFrame]
            请求日期到分钟数据框的映射.
        -----------------------------------------------------------------------
        """
        dic = {}
        for i in dates:
            j = self.internal_data.get(i)
            if j is None:
                # Load a partition only on a cache miss. | 仅在缓存未命中时读取分区.
                j = self.__read_from_db__(pd.to_datetime(i).date())
            dic[i] = j
        if not hasattr(self, '_internal_data'):
            self._internal_data = LRUCache(max([len(dic.keys()), 1]))
        else:
            # A new batch-sized cache is populated with this batch only.
            # 新建批次大小的缓存, 仅写入本批次.
            if self._internal_data.maxsize < len(dic):
                self._internal_data = LRUCache(len(dic))
        self._internal_data.update(dic)
        return dic

    def __call__(
        self,
        start: Optional[Union[str, pd.Timestamp]] = None,
        end: Optional[Union[str, pd.Timestamp]] = None,
        window: int = 1
    ) -> pd.DataFrame:
        """
        =======================================================================
        Reads and concatenates minute data for the dates selected by
        calendar.units(). Exactly one of start, end and window must be None.

        Parameters
        ----------
        start : Optional[Union[str, pd.Timestamp]]
            The start bound. Default is None.
        end : Optional[Union[str, pd.Timestamp]]
            The end bound. Default is None.
        window : int
            Number of dates to read. Default is 1. Use None when both
            start and end are supplied.

        Returns
        -------
        pd.DataFrame
            Minute data indexed by timestamp; multiple dates are concatenated
            along the row index.
        -----------------------------------------------------------------------
        读取并拼接由 calendar.units() 选出的分钟数据.
        start, end 和 window 中必须恰好一个为 None.

        参数
        ----
        start : Optional[Union[str, pd.Timestamp]]
            起始边界. 默认为 None.
        end : Optional[Union[str, pd.Timestamp]]
            结束边界. 默认为 None.
        window : int
            读取的日期数. 默认为 1. 同时指定 start 和 end 时使用 None.

        返回
        ----
        pd.DataFrame
            以时间戳为索引的分钟数据; 多个日期沿行索引拼接.
        -----------------------------------------------------------------------
        """
        dates = self.calendar.units(start, end, window)
        x = self.__read_from_internal__(dates)
        x = list(x.values())
        x = x[0] if len(x) == 1 else pd.concat(x)
        self.window = window
        return x
