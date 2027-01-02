# -*- coding: utf-8 -*-
"""
Created on Wed Feb  4 21:30:52 2026

@author: Porco Rosso
"""

from pathlib import Path

import pandas as pd
from typing import Literal, Optional, Any
from quanta.libs.db.main import main as db

MODULE_DIR = Path(__file__).parent.name
# Register the configured database facade as pd.db.
# 将配置的数据库门面注册为 pd.db.
setattr(pd, MODULE_DIR, db())
# Initialize the engine environment at import. | 导入时初始化引擎环境.
db.__env_init__()

@pd.api.extensions.register_dataframe_accessor(MODULE_DIR)
class main:
    """
    ===========================================================================
    Pandas DataFrame accessor for persistence operations. It writes to the
    configured database through its engine or directly to Parquet files.
    ---------------------------------------------------------------------------
    用于持久化操作的 Pandas DataFrame 访问器. 可通过配置的数据库引擎写入表,
    也可直接写入 Parquet 文件.
    ---------------------------------------------------------------------------
    """

    def __init__(self, pandas_obj: pd.DataFrame) -> None:
        """Initializes the DataFrame accessor | 初始化 DataFrame 访问器"""
        self._obj: pd.DataFrame = pandas_obj

    def write(
        self,
        table: str,
        if_exists: Literal['fail', 'replace', 'append'] = 'append',
        index: bool = False,
        log: bool = True,
        **kwargs: Any
    ) -> None:
        """
        =======================================================================
        Writes the DataFrame to a configured database table through the
        engine's write method. Table creation and type handling depend on the
        configured engine.

        Parameters
        ----------
        table : str
            The name of the target table in the database.
        if_exists : Literal['fail', 'replace', 'append']
            How to behave if the table already exists. Default is 'append'.
        index : bool
            Whether to write the DataFrame index as a column. Default is False.
        log : bool
            Whether to print the write summary. Default is True.
        **kwargs : Any
            Additional settings forwarded to the configured engine's write
            method.

        Returns
        -------
        None
        -----------------------------------------------------------------------
        通过引擎写入方法将 DataFrame 写入配置的数据库表.
        建表及类型处理方式取决于配置的引擎.

        参数
        ----
        table : str
            数据库中的目标表名.
        if_exists : Literal['fail', 'replace', 'append']
            如果表已存在时的处理方式. 默认为 'append'.
        index : bool
            是否将 DataFrame 索引作为一列写入. 默认为 False.
        log : bool
            是否打印写入摘要. 默认为 True.
        **kwargs : Any
            传给配置引擎写入方法的附加设置.

        返回
        ----
        None
        -----------------------------------------------------------------------
        """
        db().__write__(self._obj, table=table, if_exists=if_exists, index=index, log=log, **kwargs)
        
    def write_parquet(
        self,
        path: str,
        file_name: Optional[str] = None,
        log: bool = True
    ) -> None:
        """
        =======================================================================
        Writes the DataFrame with pandas.to_parquet. The destination directory
        is created if needed and a missing .parquet suffix is appended to
        file_name.

        Parameters
        ----------
        path : str
            Destination directory; created if missing.
        file_name : str, optional
            File name; defaults to 'data_0' when None.
        log : bool
            Whether to print the write summary. Default is True.

        Returns
        -------
        None
        -----------------------------------------------------------------------
        使用 pandas.to_parquet 写入 DataFrame. 输出目录不存在时自动创建,
        file_name 缺少 .parquet 后缀时自动补全.

        参数
        ----
        path : str
            目标目录; 不存在时创建.
        file_name : str, optional
            文件名; 为 None 时默认 'data_0', 缺少后缀时自动补全.
        log : bool
            是否打印写入摘要. 默认 True.

        返回
        ----
        None
        -----------------------------------------------------------------------
        """
        db().__write_parquet__(self._obj, path=path, file_name=file_name, log=log)
