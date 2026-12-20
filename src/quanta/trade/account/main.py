# -*- coding: utf-8 -*-
"""
Created on Thu Mar 19 16:42:22 2026

@author: Porco Rosso
"""

import pandas as pd
from typing import Any, List, Optional
from pathlib import Path

from quanta import flow
from quanta.trade import pipeline
from quanta.config import settings

#char = settings('trade').strategy_001.BJ_13611823855
config = settings('data').public_keys.recommend_settings

__all__ = ['main']

class main:
    """
    ===========================================================================
    Main class for trading account management, handling order paths,
    settlement processing, and pipeline integration.
    ---------------------------------------------------------------------------
    交易账户管理的主类, 处理订单路径, 结算处理和流水线集成.
    ---------------------------------------------------------------------------
    """
    system = settings('trade').system

    def __init__(self, **kwargs: Any) -> None:
        """Stores keyword settings as _key attributes and creates order/settle directories.
        Requires strategy and name; pipeline, broker and init_assets are used by
        later properties and settlement fallback.
        | 将关键字设置保存为 _key 属性并创建订单/结算目录. 需要 strategy 与 name;
        pipeline, broker 和 init_assets 供后续属性及结算回退使用.
        """
        [setattr(self, f"_{i}", j) for i,j in kwargs.items()]
        self.__env_init__()

    @property
    def pipeline(self) -> Any:
        """Builds a new pipeline instance from _pipeline and _broker | 根据 _pipeline 和 _broker 构建新的流水线实例"""
        name = getattr(self, '_pipeline', None)
        x = getattr(pipeline, name)
        x = x(broker=self._broker)
        return x

    @property
    def portfolio_type(self) -> str:
        """Returns _portfolio_type or the astock prefix from data settings | 返回 _portfolio_type 或数据配置中的 astock 前缀"""
        x = getattr(self, '_portfolio_type', config.key.astock_code.split('_')[0])
        return x

    @property
    def __order_path__(self) -> Path:
        """Constructs the path for order files | 构建订单文件路径"""
        x = Path(self.system.path) / self._strategy / self._name / self.system.order
        return x

    @property
    def __settle_path__(self) -> Path:
        """Constructs the path for settlement files | 构建结算文件路径"""
        x = Path(self.system.path) / self._strategy / self._name / self.system.settle
        return x

    def __env_init__(self) -> None:
        """Creates necessary directory structures | 创建必要的目录结构"""
        self.__order_path__.mkdir(parents=True, exist_ok=True)
        self.__settle_path__.mkdir(parents=True, exist_ok=True)

    def __get_files_name__(self, path: Path) -> List[str]:
        """Retrieves file names in a directory | 获取目录中的文件名"""
        files = [f.name for f in path.iterdir() if f.is_file()]
        return files

    def settle(self, file_name_by_date: Optional[str] = None) -> pd.Series:
        """
        =======================================================================
        Reads the newest settlement file and returns standardized positions.

        Parameters
        ----------
        file_name_by_date : Optional[str]
            Reserved date selector. It does not choose the file: when the settle
            directory contains any file, the lexicographically largest filename is
            used. With an empty directory, None returns an empty fallback while a
            provided value reaches max() on an empty list and raises ValueError.

        Returns
        -------
        pd.Series
            Flow Series of standardized positions. Without files the fallback is an
            empty Series for the latest trade day before today with cash _init_assets.

        Notes
        -----
        The selected filename base is parsed as a date, shifted by time_bias and used
        as the Series name. The first file column becomes the index and the next column
        supplies positions. Null standardized codes are dropped, and the selected file
        is read through self.pipeline.
        -----------------------------------------------------------------------
        读取最新结算文件并返回标准化持仓.

        参数
        ----
        file_name_by_date : Optional[str]
            预留的日期选择参数. 它不决定文件: 只要结算目录中存在文件, 就使用字典序
            最大的文件名. 空目录且参数为 None 时返回空回退; 空目录且传入参数时会对
            空列表调用 max() 并抛出 ValueError.

        返回
        ----
        pd.Series
            标准化持仓的流程 Series. 没有文件时, 回退为今日之前最近交易日,
            cash 为 _init_assets 的空 Series.

        说明
        ----
        所选文件名去掉扩展名后解析为日期, 加上 time_bias 后作为 Series 名称.
        文件的第一个列作为索引, 下一个列作为持仓. 标准化后为空的代码会被删除;
        所选文件通过 self.pipeline 读取.
        -----------------------------------------------------------------------
        """
        if file_name_by_date is None:
            file_name_by_date = self.__get_files_name__(self.__settle_path__)
        else:
            file_name_by_date = [file_name_by_date]
        if len(file_name_by_date):
            # The supplied argument does not select the file here.
            # 此处未使用传入参数选择文件.
            file_name_by_date = max(self.__get_files_name__(self.__settle_path__)).split('.')[0]
            x = self.pipeline.read(str(self.__settle_path__ / file_name_by_date))
            x = x.set_index(x.columns[0])
            x = x.iloc[:, 0]
            x.index = getattr(flow, self.portfolio_type).code_standard(x.index)
            x.name = pd.to_datetime(file_name_by_date) + pd.Timedelta(config.key.time_bias)
            x = pd.f.Series(x, unit='share', state = 'settle', is_adj=False)
            x = x[x.index.notnull()].astype('float64')
        else:
            name = flow.trade_days[flow.trade_days < pd.Timestamp.today()][-1]
            x = pd.f.Series(unit='share', state='settle', is_adj=False, name=name, cash=self._init_assets)
            x.index.name = self.portfolio_type + '_code'
        return x
