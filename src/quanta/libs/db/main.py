# -*- coding: utf-8 -*-
"""
Created on Thu Feb 12 14:59:31 2026

@author: Porco Rosso
"""

from quanta.libs.db._engines.DuckDB import main as DuckDB
from quanta.libs.db._engines.MySQL import main as MySQL
from quanta.config import settings

config = settings('libs').db
ENGINES = {'DuckDB': DuckDB, 'MySQL': MySQL}
meta = ENGINES.get(config.recommend_settings)

__all__ = ['main']


class main(meta):
    """
    ===========================================================================
    Selects DuckDB or MySQL as the base class when the module is imported.
    Calls then use that engine's read, write and table management methods.
    ---------------------------------------------------------------------------
    在模块导入时选择 DuckDB 或 MySQL 作为基类.
    后续调用使用该引擎的读取, 写入和表管理方法.
    ---------------------------------------------------------------------------
    """
    engine_type = config.recommend_settings

    def __init__(self, **kwargs) -> None:
        """Initializes the database facade with keyword attributes | 用关键字属性初始化数据库门面"""
        [setattr(self, i, j) for i, j in kwargs.items()]
