
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd

from quanta.data.joinquant.dt_table import daily as dt_daily
from quanta.data.joinquant.id_table import daily as id_daily
from quanta.data.joinquant.mt_table import daily as _minute_daily
from quanta.libs.utils import dict_to_dataclass

__all__ = ['daily', 'minute', 'check']


def daily() -> None:
    """Builds the local daily database from JoinQuant | 从聚宽构建本地日频数据库"""
    import jqdatasdk as jq
    from quanta.config import login_info
    jq.auth(**login_info('account').joinquant)
    id_daily()
    dt_daily()

def minute() -> None:
    """Builds the local minute database from JoinQuant | 从聚宽构建本地分钟频数据库"""
    import jqdatasdk as jq
    from quanta.config import login_info
    jq.auth(**login_info('account').joinquant)
    _minute_daily()

def check(tables={'astockeodprices', 'astockindicator', 'astockeodderivativeindicator'}, start_date='2014', limit=10):
    """
    ===========================================================================
    Checks for missing records in local A-share tables.

    Parameters
    ----------
    tables : iterable of str
        Names of the local tables to check.
    start_date : str
        First date to check, inclusive. Default is '2014'.
    limit : int
        Minimum listing age passed to listing(). Default is 10.

    Returns
    -------
    object
        One DataFrame per table, indexed by trade date and stock code.
        Only eligible rows with all data fields missing are included.
    ---------------------------------------------------------------------------
    检查本地 A 股数据表中的缺失记录.

    参数
    ----
    tables : iterable of str
        待检查的本地数据表名.
    start_date : str
        检查的起始日期, 包含当日. 默认为 '2014'.
    limit : int
        传给 listing() 的最小上市时长. 默认为 10.

    返回
    ----
    object
        每张表对应一个以交易日和股票代码为索引的 DataFrame.
        仅保留满足上市时长要求且所有数据字段均缺失的行.
    ---------------------------------------------------------------------------
    """
    from quanta import flow
    df = flow.astock.listing(limit=limit).loc[start_date:].stack()
    dic = {}
    for i in tables:
        t = pd.db.__read__(table=i).set_index(df.index.names).reindex(df.index)[df]
        t = t[t.isnull().all(axis=1)]
        dic[i] = t
    x = dict_to_dataclass(dic)
    return x
