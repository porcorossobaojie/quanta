# -*- coding: utf-8 -*-
"""
Created on Wed Aug 12 14:13:20 2026

@author: Porco Rosso
"""
import shutil
import os
import jqdatasdk as jq
from typing import Any, Literal
import pandas as pd
from pathlib import Path
from quanta.data.joinquant.meta.mins import main as meta
from quanta.config import settings

config = settings('data')

class main(meta):
    """
    ===========================================================================
    Processes JoinQuant minute data and writes one Parquet partition
    per trading day.
    ---------------------------------------------------------------------------
    处理 JoinQuant 分钟数据, 按交易日写入 Parquet 分区.
    ---------------------------------------------------------------------------
    """
    def pipeline(self, **kwargs: Any) -> pd.DataFrame:
        """
        =======================================================================
        Overrides the base pipeline to include automatic return calculation.
        It uses (adjusted) close prices to derive returns and filters out rows
        containing only metadata.

        Parameters
        ----------
        **kwargs : Any
            Keyword arguments for the data extraction process.

        Returns
        -------
        pd.DataFrame
            Rows are indexed by field and security code. Columns are
            minute timestamps.
        -----------------------------------------------------------------------
        重写基类流水线以包含自动收益率计算. 它使用 (复权) 收盘价来推导收益率, 并
        过滤掉仅包含元数据的行.

        参数
        ----
        **kwargs : Any
            数据提取过程的关键字参数.

        返回
        ----
        pd.DataFrame
            行索引为字段和证券代码, 列为分钟时间戳.
        -----------------------------------------------------------------------
        """
        df = super().pipeline(**kwargs)

        # Locate the return field before computing it. | 先确定收益率字段, 再计算收益率.
        if isinstance(self.columns_information, dict):
            ret_key = self.columns_information.get('returns', None)
        else:
            x = eval(f"jq.get_table_info({self.columns_information})")
            x.iloc[:, 0] = x.iloc[:, 0].replace(config.tables.transform | {'code': self.code})
            x.iloc[:, 2] = x.iloc[:, 2].replace({'date': 'datetime', 'DATE': 'datetime'})
            x = x.set_index(x.columns[0]).iloc[:, [1, 0]].T.to_dict('list')
            ret_key = x.get('returns', None)
        if ret_key is not None:
            ret_key = list(ret_key.keys())[0]
            df[ret_key] = self._price_returns(df)
        df = df[df.drop([self.trade_dt, self.code], axis=1, errors='ignore').notnull().any(axis=1)]
        df.columns.name = 'values'
        df.columns = pd.CategoricalIndex(df.columns)
        df[self.code] = pd.CategoricalIndex(df[self.code])
        df = df.set_index([self.trade_dt, self.code]).unstack(self.code).T.sort_index()
        return df

    def daily(self, if_exists: Literal['append', 'replace'] = 'append') -> None:
        """
        =======================================================================
        Writes minute data for trading days after the latest partition,
        or after date_start if no partition exists. Stops when the
        remaining query quota is at most 10,000,000.

        Parameters
        ----------
        if_exists : Literal['append', 'replace']
            'append' keeps existing partitions. 'replace' removes the
            table directory before updating. Default is 'append'.

        Returns
        -------
        None
        -----------------------------------------------------------------------
        从最新分区日期之后逐日写入分钟数据. 尚无分区时从 date_start 之后开始.
        剩余查询额度小于或等于 10,000,000 时停止更新.

        参数
        ----
        if_exists : Literal['append', 'replace']
            'append' 保留现有分区, 'replace' 在更新前删除该表目录.
            默认为 'append'.

        返回
        ----
        None
        -----------------------------------------------------------------------
        """
        table_path = Path(self.path) / self.parquet / self.table
        if if_exists == 'replace':
            if os.path.exists(table_path):
                shutil.rmtree(table_path)
        table_path.mkdir(parents=True, exist_ok=True)

        id_key = [p for p in table_path.iterdir() if p.is_dir()]
        id_key = self.date_start if not len(id_key) else max(id_key).__str__().split('date=')[-1]
        days = self.trade_days[self.trade_days > id_key]

        for i in days:
            if jq.get_query_count()['spare'] > 10000000:
                print(f"Update to date: {i.date()}; Query count left: {jq.get_query_count()['spare']}")
                df = self.pipeline(start_date= str(i.date()), end_date=str(i.date()))
                df.db.write_parquet(path=table_path/f"date={i.date()}", log=True)
            else:
                print("not enough token...")
                break

