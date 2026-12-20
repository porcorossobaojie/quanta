# -*- coding: utf-8 -*-
"""
Created on Thu Mar 19 15:17:07 2026

@author: Porco Rosso
"""

import pandas as pd

from quanta.config import settings
config = settings('trade').pipeline.tonghua

class main():
    """
    ===========================================================================
    Tonghua (同花顺) pipeline adapter for reading and writing trade files
    in broker-specific formats.
    ---------------------------------------------------------------------------
    同花顺管道适配器, 用于以券商特定格式读写交易文件.
    ---------------------------------------------------------------------------
    """

    def __init__(self, broker: str) -> None:
        """Loads broker-specific settings and stores the broker name | 加载券商特定设置并保存券商名称"""
        [setattr(self, i,j) for i,j in getattr(config, broker).items()]
        self.broker = broker

    def read(self, path: str) -> pd.DataFrame:
        """
        =======================================================================
        Reads configured settlement columns from xls, xlsx or csv.

        Parameters
        ----------
        path : str
            File path with or without the configured settle suffix.

        Returns
        -------
        pd.DataFrame
            The configured self.settle columns in config order.

        Notes
        -----
        xls is parsed as a GBK tab-separated CSV; xlsx uses read_excel and csv uses
        read_csv. The configured dtype is appended when the path's last dotted part
        does not equal it. Unsupported dtypes raise ValueError.
        -----------------------------------------------------------------------
        从 xls, xlsx 或 csv 读取配置的结算列.

        参数
        ----
        path : str
            可带或不带配置 settle 后缀的文件路径.

        返回
        ----
        pd.DataFrame
            按配置顺序返回 self.settle 的列.

        说明
        ----
        xls 按 GBK 制表符分隔 CSV 解析; xlsx 使用 read_excel, csv 使用 read_csv.
        路径最后一段点号后的内容不等于配置 dtype 时追加该扩展名.
        不支持的 dtype 抛出 ValueError.
        -----------------------------------------------------------------------
        """
        data_mapping = {
            'xls': [pd.read_csv, {'encoding': 'gbk', 'sep': '\t'}],
            'xlsx': [pd.read_excel, {}],
            'csv': [pd.read_csv, {}]
            }

        func = data_mapping.get(self.settle.dtype, None)
        if func is None:
            raise ValueError('Undefined date type...')
        else:
            if path.split('.')[-1] != self.settle.dtype:
                path = '.'.join([path, self.settle.dtype])
            x = func[0](path, **func[1])[list(self.settle.columns.values())]
            return x

    def write(self, df: pd.DataFrame, path: str) -> None:
        """
        =======================================================================
        Writes an order DataFrame when the path lacks the configured order suffix.

        Parameters
        ----------
        df : pd.DataFrame
            Order DataFrame to write.
        path : str
            Output path with or without the configured order suffix.

        Notes
        -----
        If the path's last dotted part already equals self.order.dtype, this method
        returns without writing. Otherwise it appends the dtype suffix, assigns the
        configured order columns to df in place and writes xls/xlsx with to_excel or
        csv with to_csv using GBK encoding. Unsupported dtypes raise ValueError.
        -----------------------------------------------------------------------
        当路径缺少配置订单后缀时写入订单 DataFrame.

        参数
        ----
        df : pd.DataFrame
            要写入的订单 DataFrame.
        path : str
            可带或不带配置订单后缀的输出路径.

        说明
        ----
        如果路径最后一段点号后的内容已经等于 self.order.dtype, 本方法直接返回而不写入.
        否则追加 dtype 后缀, 将配置的订单列原地赋给 df, 再用 to_excel 写入 xls/xlsx,
        或用 to_csv 以 GBK 编码写入 csv. 不支持的 dtype 抛出 ValueError.
        -----------------------------------------------------------------------
        """
        data_mapping = {
            'xls': ['to_excel', {}],
            'xlsx': ['to_excel', {}],
            'csv': ['to_csv', {'encoding': 'gbk'}]
            }
        func = data_mapping.get(self.order.dtype, None)
        if func is None:
            raise ValueError('Undefined date type...')
        else:
            if path.split('.')[-1] != self.order.dtype:
                path = '.'.join([path, self.order.dtype])
                # Column mapping and writing are inside the suffix check.
                # 列名映射与写入位于后缀判断内部.
                df.columns = list(self.order.columns.values())
                getattr(df, func[0])(path, **func[1])
