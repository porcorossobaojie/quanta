# -*- coding: utf-8 -*-
"""
Created on Fri Feb 13 14:11:56 2026

@author: Porco Rosso
"""

from functools import lru_cache
from typing import Optional, Union, List, Dict, Any
import pandas as pd

from quanta.libs.db.main import main as db
from quanta.config import settings
from quanta.libs.utils import calendar as cal


config = settings('data').public_keys
columns_info = config.recommend_settings.key


class main(db, type('public_keys', (), config.recommend_settings.key)):
    """
    ===========================================================================
    A specialized database connection class for financial data flow,
    inheriting from the base database class and dynamic public keys.
    ---------------------------------------------------------------------------
    用于金融数据流的专用数据库连接类, 继承自基础数据库类和动态公共键.
    ---------------------------------------------------------------------------
    """
    time_bias = pd.Timedelta(config.recommend_settings.time_bias)
    start_date = pd.to_datetime(settings('flow').start_date) + pd.Timedelta(config.recommend_settings.time_bias)
    calendar = cal(
        start = pd.to_datetime(settings('flow').start_date), 
        daily_bias = config.recommend_settings.time_bias,
        name = columns_info.trade_dt,
        baktable = 'aindexeodprices'
    )
    
    @classmethod
    @lru_cache(maxsize=1)
    def table_info(cls) -> pd.DataFrame:
        """
        =======================================================================
        Retrieves cached schema information for all tables.

        Returns
        -------
        pd.DataFrame
            DataFrame containing schema metadata.
        -----------------------------------------------------------------------
        获取所有表的缓存模式信息.

        返回
        ----
        pd.DataFrame
            包含模式元数据的 DataFrame.
        -----------------------------------------------------------------------
        """
        return cls.__schema_info__()

    @property
    def columns(self) -> List[str]:
        """
        =======================================================================
        Returns the list of column names for the current table.

        Returns
        -------
        List[str]
            List of column names.
        -----------------------------------------------------------------------
        返回当前表的列名列表.

        返回
        ----
        List[str]
            列名列表.
        -----------------------------------------------------------------------
        """
        x = self.table_info()
        x = x[x['table_name'] == self.table]
        return x['column_name'].to_list()

    @property
    def portfolio_type(self) -> Optional[str]:
        """
        =======================================================================
        Determines the portfolio type based on the table name.

        Returns
        -------
        Optional[str]
            The identified portfolio type (e.g., 'astock', 'afund').
        -----------------------------------------------------------------------
        根据表名确定投资组合类型.

        返回
        ----
        Optional[str]
            识别出的投资组合类型 (例如 'astock', 'afund').
        -----------------------------------------------------------------------
        """
        for i in config.recommend_settings.portfolio_types:
            if i in self.table:
                return i
        return None

    @property
    def code(self) -> str:
        """
        =======================================================================
        Returns the specific code column name for the current portfolio type.

        Returns
        -------
        str
            The code column name (e.g., 'astock_code').
        -----------------------------------------------------------------------
        返回当前投资组合类型的特定代码列名.

        返回
        ----
        str
            代码列名 (例如 'astock_code').
        -----------------------------------------------------------------------
        """
        attr = f"{self.portfolio_type}_code"
        return getattr(self, attr)

    @property
    def index_keys(self) -> List[str]:
        """
        =======================================================================
        Identifies the primary index keys present in the current table.

        Returns
        -------
        List[str]
            List of index column names.
        -----------------------------------------------------------------------
        识别当前表中存在的主要索引键.

        返回
        ----
        List[str]
            索引列名列表.
        -----------------------------------------------------------------------
        """
        keys = [i for i in [self.trade_dt, self.ann_dt, self.report_period] if i in self.columns] + [self.code]
        return keys

    @property
    def filter_key(self) -> str:
        """
        =======================================================================
        Returns the primary time-based filtering key for the current table.

        Returns
        -------
        str
            The filtering column name.
        -----------------------------------------------------------------------
        返回当前表的主要基于时间的过滤键.

        返回
        ----
        str
            过滤列名.
        -----------------------------------------------------------------------
        """
        return self.index_keys[0]

    def __columns_standard__(self, columns: Union[str, List[Any]]) -> List[str]:
        """
        =======================================================================
        Validates and standardizes a list of column names.

        Parameters
        ----------
        columns : Union[str, List[Any]]
            Single column name or list of columns to validate.

        Returns
        -------
        List[str]
            Standardized list of valid column names.

        Raises
        ------
        ValueError
            If any column name is invalid for the current table.
        -----------------------------------------------------------------------
        验证并标准化列名列表.

        参数
        ----
        columns : Union[str, List[Any]]
            要验证的单个列名或列列表.

        返回
        ----
        List[str]
            标准化后的有效列名列表.

        异常
        ----
        ValueError
            如果任何列名对于当前表无效.
        -----------------------------------------------------------------------
        """
        columns = [columns] if isinstance(columns, str) else [str(i) for i in columns]
        not_have_columns = [i for i in columns if i not in self.columns]
        if not len(not_have_columns):
            return columns
        else:
            raise ValueError(f"Invalid value '{not_have_columns}' for parameter 'columns'. Valid values are: {self.columns}")

    def __read_from_db__(
        self,
        returns: bool = False,
        **kwargs: Any
    ) -> Optional[Union[pd.Series, pd.DataFrame, Dict[str, pd.DataFrame]]]:
        """
        =======================================================================
        Loads data from the database into an internal cache and reshapes it
        if necessary.

        Parameters
        ----------
        returns : bool
            Whether to return the loaded data immediately. Default is False.
        **kwargs : Any
            Additional arguments for the database read method.

        Returns
        -------
        Optional[Union[pd.Series, pd.DataFrame, Dict[str, pd.DataFrame]]]
            The cached data if returns is True.
        -----------------------------------------------------------------------
        从数据库加载数据到内部缓存, 并在必要时对其进行重塑.

        参数
        ----
        returns : bool
            是否立即返回加载的数据. 默认为 False.
        **kwargs : Any
            数据库读取方法的附加参数.

        返回
        ----
        Optional[Union[pd.Series, pd.DataFrame, Dict[str, pd.DataFrame]]]
            如果 returns 为 True, 则返回缓存的数据.
        -----------------------------------------------------------------------
        """
        if not hasattr(self, '_internal_data'):
            if self.trade_dt in self.filter_key or self.ann_dt in self.filter_key:
                filter_value = self.start_date if self.filter_key == self.trade_dt else self.start_date + pd.offsets.YearEnd(-9)
                where = f"{self.filter_key} >='{filter_value}'"
            else:
                where = kwargs.get('where', None)
            df = self.__read__(where=where, show_time=True)
            df.columns = pd.CategoricalIndex(df.columns)
            df[self.code] = pd.CategoricalIndex(df[self.code])
            df = df.set_index(self.index_keys)

            if self.filter_key == self.trade_dt:
                try:
                    columns = [i for i in self.columns if i not in [self.trade_dt, self.ann_dt, self.report_period, self.code]]
                    df = df.unstack()
                    df = {i: df[i] for i in columns}
                except Exception:
                    print(f"WARNING: UNSTANDARD LOADING ON DATA SOURCE <{self.table}>")
            self._internal_data = df
        if returns:
            return self._internal_data
        return None

    def __read_from_internal__(
        self,
        columns: Union[str, List[Any]]
    ) -> Union[pd.Series, pd.DataFrame]:
        """
        =======================================================================
        Extracts specific columns from the internal data cache.

        Parameters
        ----------
        columns : Union[str, List[Any]]
            Column names to extract.

        Returns
        -------
        Union[pd.Series, pd.DataFrame]
            The extracted data slice.
        -----------------------------------------------------------------------
        从内部数据缓存中提取特定列.

        参数
        ----
        columns : Union[str, List[Any]]
            要提取的列名.

        返回
        ----
        Union[pd.Series, pd.DataFrame]
            提取的数据切片.
        -----------------------------------------------------------------------
        """
        adj = True if isinstance(columns, str) else False
        self.__read_from_db__()
        columns = self.__columns_standard__(columns)
        if self.filter_key == self.trade_dt:
            if not adj:
                df = pd.concat({i: getattr(self, '_internal_data')[i] for i in columns}, axis=1)
                df.columns.names = ['value_key'] + list(df.columns.names)[1:]
            else:
                df = getattr(self, '_internal_data')[columns[0]]
        else:
            df = getattr(self, '_internal_data')[columns]
            if adj:
                df = df.iloc[:, 0]
        return df

    def __call__(
        self,
        columns: Union[str, List[Any]],
        end: Optional[pd.Timestamp] = None,
        quarter_adj: bool = False,
        quarter_diff: bool = False,
        shift: int = 0,
        **kwargs: Any
    ) -> Union[pd.Series, pd.DataFrame]:
        """
        =======================================================================
        Read a table by trading date or reporting period. For a daily
        history of disclosures as known at the time, use finance().

        Parameters
        ----------
        columns : Union[str, List[Any]]
            Column names to fetch.
        end : Optional[pd.Timestamp]
            End date for time-based filtering. Default is None.
        quarter_adj : bool
            Month whose quarter-end value is kept before differencing.
            False disables adjustment.
        quarter_diff : bool
            Quarter lag for differencing, e.g. 1 for adjacent quarters.
        shift : int
            Maximum shifts for columns missing the last quarter. Default is 0.
        **kwargs : Any
            Additional keyword arguments.

        Returns
        -------
        Union[pd.Series, pd.DataFrame]
            The processed and aligned data.
        -----------------------------------------------------------------------
        按交易日或报告期读取单表数据. 如需逐日还原当时可见的公告, 使用 finance().

        参数
        ----
        columns : Union[str, List[Any]]
            要获取的列名.
        end : Optional[pd.Timestamp]
            基于时间的过滤的结束日期. 默认为 None.
        quarter_adj : bool
            差分时保留原值的季末月份, False 表示不调整.
        quarter_diff : bool
            差分间隔的季度数, 如 1 表示相邻季度.
        shift : int
            末季缺值的列最多向后移动的期数, 默认为 0.
        **kwargs : Any
            附加关键字参数.

        返回
        ----
        Union[pd.Series, pd.DataFrame]
            处理并对齐后的数据.
        -----------------------------------------------------------------------
        """
        df = self.__read_from_internal__(columns, **kwargs)
        if end is not None and len(set([self.trade_dt, self.ann_dt]) & set(self.columns)):
            df = df[df.index.get_level_values(self.filter_key) <= end]

        if self.ann_dt in df.index.names:
            # Keep report periods, not announcement dates. | 保留报告期, 移除公告日.
            df.index = df.index.droplevel(self.ann_dt)
            try:
                df = df.unstack()
                filter_end = pd.Timestamp.today() if end is None else end
                df = df.reindex(pd.date_range(df.index.min(), filter_end, freq='QE', name=df.index.name))
                df = df.sort_index(axis=1).sort_index()
                if quarter_adj:
                    df = self.__finance_quarter_adjust__(df, quarter_adj, quarter_diff)
                if shift:
                    df = self.__finance_shift__(df, shift)
            except Exception:
                pass
        elif self.trade_dt in df.index.names:
            df = df.loc[self.start_date:]
        return df

    def __finance_shift__(self, df: pd.DataFrame, n: int) -> pd.DataFrame:
        """
        =======================================================================
        Conditionally shifts columns in financial data based on NaN values in
        the last row.

        Parameters
        ----------
        df : pd.DataFrame
            The financial DataFrame to shift.
        n : int
            Maximum number of shifts.

        Returns
        -------
        pd.DataFrame
            The shifted DataFrame.
        -----------------------------------------------------------------------
        根据最后一行中的 NaN 值有条件地移动财务数据中的列.

        参数
        ----
        df : pd.DataFrame
            要移动的财务 DataFrame.
        n : int
            最大移动次数.

        返回
        ----
        pd.DataFrame
            移动后的 DataFrame.
        -----------------------------------------------------------------------
        """
        bools = df.iloc[-1].isnull()
        while n > 0 and bools.any():
            n -= 1
            df.loc[:, bools] = df.loc[:, bools].shift()
            bools = df.iloc[-1].isnull()
        return df

    def __finance_quarter_adjust__(
        self,
        df: pd.DataFrame,
        month: int,
        quarter_diff: int
    ) -> pd.DataFrame:
        """
        =======================================================================
        Adjusts financial data based on reporting quarters.

        Parameters
        ----------
        df : pd.DataFrame
            The input financial DataFrame.
        month : int
            The target reporting month for adjustment.
        quarter_diff : int
            The number of quarters to difference.

        Returns
        -------
        pd.DataFrame
            The quarter-adjusted DataFrame.
        -----------------------------------------------------------------------
        根据报告季度调整财务数据.

        参数
        ----
        df : pd.DataFrame
            输入财务 DataFrame.
        month : int
            调整的目标报告月份.
        quarter_diff : int
            差分季度数.

        返回
        ----
        pd.DataFrame
            季度调整后的 DataFrame.
        -----------------------------------------------------------------------
        """
        if self.report_period in df.index.names:
            day = 31 if month in [1, 3, 5, 7, 8, 10, 12] else (30 if month in [4, 6, 9, 11] else 28)
            index = df.index.get_level_values(self.report_period)
            tmp = df[(index.month == month) & (index.day == day)]
            df = df.diff(quarter_diff)
            df.loc[tmp.index] = tmp
        return df
