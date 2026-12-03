
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd

from .dt_table import daily as dt_daily
from .id_table import daily as id_daily
from .mt_table import daily as _minute_daily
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
    from quanta import flow
    df = flow.astock.listing(limit=limit).loc[start_date:].stack()
    dic = {}
    for i in tables:
        t = pd.db.__read__(table=i).set_index(df.index.names).reindex(df.index)[df]
        t = t[t.isnull().all(axis=1)]
        dic[i] = t
    x = dict_to_dataclass(dic)
    return x
