# -*- coding: utf-8 -*-
"""
Created on Fri Feb  6 11:11:28 2026

@author: Porco Rosso
"""

from typing import Any, Literal
import numpy as np
import pandas as pd

from quanta.data.joinquant.meta.main import main as meta
from quanta.config import settings

config = settings('data')


class main(meta):
    """
    ===========================================================================
    Updates JoinQuant tables in batches using the largest record ID.
    ---------------------------------------------------------------------------
    按记录 ID 的最大值分批更新 JoinQuant 数据表.
    ---------------------------------------------------------------------------
    """

    def create_table_afundshare(self, **kwargs: Any) -> None:
        """
        =======================================================================
        Specialized table creation for 'afundshare', mapping report periods
        to trade dates in the schema.

        Parameters
        ----------
        **kwargs : Any
            Additional arguments for table creation.

        Returns
        -------
        None
        -----------------------------------------------------------------------
        'afundshare' 的专用表创建方法, 在模式中将报告期映射到交易日期.

        参数
        ----
        **kwargs : Any
            表创建的附加参数.

        返回
        ----
        None
        -----------------------------------------------------------------------
        """
        columns = {self.trade_dt if i == self.report_period else i: j for i, j in self.columns.items()}
        self.create_table(columns=columns)

    def __data_standard_afundshare__(
        self,
        df: pd.DataFrame,
        **kwargs: Any
    ) -> pd.DataFrame:
        """
        =======================================================================
        Standardizes 'afundshare' data by mapping report periods to trade
        dates and applying time bias.

        Parameters
        ----------
        df : pd.DataFrame
            The input fund share data.
        **kwargs : Any
            Additional arguments.

        Returns
        -------
        pd.DataFrame
            Standardized fund share data.
        -----------------------------------------------------------------------
        通过将报告期映射到交易日期并应用时间偏移来标准化 'afundshare' 数据.

        参数
        ----
        df : pd.DataFrame
            输入的基金份额数据.
        **kwargs : Any
            附加参数.

        返回
        ----
        pd.DataFrame
            标准化后的基金份额数据.
        -----------------------------------------------------------------------
        """
        df = self.__data_standard__(df, date=self.report_period)
        df = df.rename({self.report_period: self.trade_dt}, axis=1)
        df[self.trade_dt] = pd.to_datetime(df[self.trade_dt]) + pd.Timedelta(config.tables.recommend_settings.time_bias)
        return df

    def __data_standard_astockhkhold__(
        self,
        df: pd.DataFrame,
        **kwargs: Any
    ) -> pd.DataFrame:
        """
        =======================================================================
        Standardizes Stock Connect holdings without normalizing stock codes.

        Parameters
        ----------
        df : pd.DataFrame
            The input holdings data.
        **kwargs : Any
            If supplied, 'start_date' fills a configured date column
            when the column is absent from the source.

        Returns
        -------
        pd.DataFrame
            Holdings with the configured time offset applied to dates
            and infinite values replaced by NaN.
        -----------------------------------------------------------------------
        标准化沪深港通持仓数据, 保留原始证券代码.

        参数
        ----
        df : pd.DataFrame
            输入的持仓数据.
        **kwargs : Any
            若源数据缺少配置中的日期列, 则用传入的 'start_date' 补充该列.

        返回
        ----
        pd.DataFrame
            按配置调整日期时间偏移并将无穷值替换为 NaN 后的持仓数据.
        -----------------------------------------------------------------------
        """
        df = self.__columns_rename__(df)
        # Apply the time offset to both dates. | 对公告日和交易日应用时间偏移.
        for i in [self.ann_dt, self.trade_dt]:
            if i in df.columns:
                df[i] = pd.to_datetime(df[i]) + pd.Timedelta(config.tables.recommend_settings.time_bias)
            if (i not in df.columns) and i in self.columns.keys():
                try:
                    df[i] = pd.to_datetime(kwargs['start_date']) + pd.Timedelta(config.tables.recommend_settings.time_bias)
                except KeyError:
                    pass
        # Replace infinite values with NaN. | 将正负无穷值替换为 NaN.
        df = df.replace({np.inf: np.nan, -np.inf: np.nan})
        return df

    def __data_standard_astockhktrade__(
        self,
        df: pd.DataFrame,
        **kwargs: Any
    ) -> pd.DataFrame:
        """
        =======================================================================
        Standardizes Stock Connect trading data using the holdings date rules.

        Parameters
        ----------
        df : pd.DataFrame
            The input trading data.
        **kwargs : Any
            Arguments passed to __data_standard_astockhkhold__().

        Returns
        -------
        pd.DataFrame
            Trading data with the link identifier in the configured
            A-share code column.
        -----------------------------------------------------------------------
        按持仓表的日期规则标准化沪深港通成交数据.

        参数
        ----
        df : pd.DataFrame
            输入的成交数据.
        **kwargs : Any
            传给 __data_standard_astockhkhold__() 的附加参数.

        返回
        ----
        pd.DataFrame
            将市场通编码存入配置的 A 股代码列后的成交数据.
        -----------------------------------------------------------------------
        """
        df = self.__data_standard_astockhkhold__(df, **kwargs)
        df = df.rename({'link_id':config.tables.recommend_settings.key.astock_code}, axis=1)
        return df

    def daily(self, if_exists: Literal['append', 'replace'] = 'append') -> None:
        """
        =======================================================================
        Fetches successive batches after the largest stored ID until the
        query returns no rows.

        Parameters
        ----------
        if_exists : Literal['append', 'replace']
            Determines how to handle existing data. 'append' adds new data,
            'replace' drops the table and recreates it. Default is 'append'.

        Returns
        -------
        None
        -----------------------------------------------------------------------
        从表中已有的最大 ID 之后分批读取数据, 直到查询结果为空.

        参数
        ----
        if_exists : Literal['append', 'replace']
            确定如何处理现有数据. 'append' 添加新数据, 'replace' 删除并重新
            创建表格. 默认为 'append'.

        返回
        ----
        None
        -----------------------------------------------------------------------
        """
        if if_exists == 'replace':
            self.drop_table()

        if not self.table_exist():
            getattr(self, f"create_table_{self.table}", self.create_table)()

        id_key = self.__find_max_of_exist_table__(self.id_key)
        df = self.pipeline(id_key=id_key)
        self.__write__(df, log=True)
        while len(df):
            id_key = df[self.id_key].max()
            df = self.pipeline(id_key=id_key)
            self.__write__(df, log=True)
