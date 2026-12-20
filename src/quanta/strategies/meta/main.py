# -*- coding: utf-8 -*-
"""
Created on Fri Mar 20 11:36:01 2026

@author: Porco Rosso
"""

import numpy as np
import pandas as pd
from typing import Optional, List
from quanta.libs.utils import lru_cache

from quanta import faclib, flow
#char = settings('trade').strategy_001.BJ_13611823855
from quanta.trade import account

class main:
    """
    ===========================================================================
    Base strategy class providing the standard factor-based trading workflow:
    pool construction, ranking, sell/hold/buy decisions, rebalancing, and
    order writing.
    ---------------------------------------------------------------------------
    基础策略类, 提供基于因子的标准交易流程: 股票池构建, 排序, 卖出/持有/买入
    决策, 再平衡及下单写入.
    ---------------------------------------------------------------------------
    """

    @classmethod
    def _internal_data(cls) -> None:
        """Internal data placeholder | 内部数据占位"""
        pass

    @classmethod
    def factor(cls) -> pd.DataFrame:
        """Defines the base factor for the strategy | 定义策略的基础因子"""
        return faclib.barra.us4.bm()

    def __init__(self, account_obj: 'account') -> None:
        """Initializes the strategy with a trade account | 用交易账户初始化策略"""
        self.account = account_obj

    @lru_cache(maxsize=4)
    def pool(self, index_members: Optional[str] = None) -> pd.Series:
        """Builds the tradable pool from the factor with filters | 基于过滤条件从因子构建可交易股票池.

        Takes the last row of factor().f.filtered(), optionally restricts it to
        index_members first, drops NaN values and sorts by code. Cached by
        quanta.libs.utils.lru_cache(maxsize=4); state changes do not invalidate
        the cache.
        | 取 factor().f.filtered() 的最后一行, 此前可按 index_members 限制,
        删除 NaN 并按代码排序. 由 quanta.libs.utils.lru_cache(maxsize=4) 缓存;
        状态变化不会使缓存失效.
        """
        x = self.factor().f.filtered()
        if index_members is not None:
            x = x.f.index_members(index_members)
        x = x.iloc[-1].dropna().sort_index()
        x = pd.f.Series(x)
        return x

    def ranker(self, lst: Optional[List[str]] = None, index_members: Optional[str] = None) -> pd.Series:
        """Ranks the tradable pool, optionally restricted to a given list | 对可交易股票池排序, 可选限制在给定列表内"""
        x = self.pool(index_members).rank(ascending=False)
        if lst is not None:
            lst = [i for i in lst if i in x.index]
            x = x.loc[lst]
        return x

    def settle(self) -> pd.Series:
        """Returns the current positive share positions | 返回当前正持仓份额"""
        x = self.account.settle()
        x = x[x > 0]
        return x

    def ensell(self, high_limit: bool = True) -> pd.Series:
        """
        =======================================================================
        Finds held positions to sell.

        Only positive holdings present in the ranked pool are considered. A holding
        is selected when its full-pool rank is strictly greater than
        _portfolio_count + _portfolio_range. With high_limit=True, the position must
        also have falsy tradestatus and close below high_limit.

        Parameters
        ----------
        high_limit : bool
            Apply the tradestatus and high_limit price filter. Default is True.

        Returns
        -------
        pd.Series
            Positive holdings selected for sale.
        -----------------------------------------------------------------------
        查找需要卖出的持仓.

        只考虑在排名池中的正持仓. 当其全池排名严格大于
        _portfolio_count + _portfolio_range 时选中. high_limit=True 时还要求
        tradestatus 为假且 close 低于 high_limit.

        参数
        ----
        high_limit : bool
            是否应用 tradestatus 与 high_limit 价格过滤. 默认为 True.

        返回
        ----
        pd.Series
            被选中的正持仓.
        -----------------------------------------------------------------------
        """
        x = self.settle()
        lst = x[x.index.isin(self.ranker().index)]
        sells = lst[self.ranker(lst = lst.index) > (self.account._portfolio_count + self.account._portfolio_range)]
        if high_limit:
            sells = sells[
                ~sells.f.info(flow.config.tradestatus).astype('bool')
                & (sells.f.info(flow.config.close) < sells.f.info(flow.config.high_limit))
            ]
        return sells

    def hold(self) -> pd.Series:
        """Returns the positions to keep after selling | 返回卖出后继续持有的仓位"""
        x = self.settle()
        x = x[x.index.difference(self.ensell().index)]
        return x

    def enbuy(
        self,
        high_limit: bool = True,
        low_limit: bool = True,
        index_member: Optional[str] = None
    ) -> pd.Series:
        """
        =======================================================================
        Finds buy candidates outside current holdings.

        The ranked pool is sorted from best rank upward. With high_limit=True or
        low_limit=True, candidates must have falsy tradestatus and close below
        high_limit or above low_limit respectively. At most
        _portfolio_count - held count non-held names are returned. index_member is
        accepted for interface compatibility but is not used.

        Parameters
        ----------
        high_limit : bool
            Apply the high-limit filter. Default is True.
        low_limit : bool
            Apply the low-limit filter. Default is True.
        index_member : str, optional
            Accepted but unused by the current implementation.

        Returns
        -------
        pd.Series
            Selected rank values for buy candidates.
        -----------------------------------------------------------------------
        查找当前持仓之外的买入候选.

        排名池按排名从优到劣排序. high_limit=True 或 low_limit=True 时, 候选还须
        满足 tradestatus 为假, 且 close 分别低于 high_limit 或高于 low_limit.
        最多返回 _portfolio_count - 当前持有数 个未持有标的. index_member 仅为接口
        兼容保留, 当前实现未使用.

        参数
        ----
        high_limit : bool
            是否应用涨停过滤. 默认为 True.
        low_limit : bool
            是否应用跌停过滤. 默认为 True.
        index_member : str, 可选
            当前实现未使用, 仅为接口兼容保留.

        返回
        ----
        pd.Series
            买入候选的排名值.
        -----------------------------------------------------------------------
        """
        rank = self.ranker().sort_values()
        if high_limit:
            rank = rank[
                ~rank.f.info(flow.config.tradestatus).astype('bool')
                & (rank.f.info(flow.config.close) < rank.f.info(flow.config.high_limit))
            ]
        if low_limit:
            rank = rank[
                ~rank.f.info(flow.config.tradestatus).astype('bool')
                & (rank.f.info(flow.config.close) > rank.f.info(flow.config.low_limit))
            ]
        rank = rank[rank.index.difference(self.hold().index)].nsmallest(self.account._portfolio_count - self.hold().shape[0])
        return rank

    @lru_cache(maxsize=4)
    def rebalance(
        self,
        hold: Optional[pd.Series] = None,
        ensell: Optional[pd.Series] = None,
        enbuy: Optional[pd.Series] = None,
        min_change: float = 0.5,
        extra_cash: float = 0,
        weight: Optional[pd.Series] = None
    ) -> pd.DataFrame:
        """
        =======================================================================
        Computes target shares and generates trade signals.

        Parameters
        ----------
        hold : Optional[pd.Series]
            Positions to keep. Default is None (from self.hold()).
        ensell : Optional[pd.Series]
            Accepted for interface compatibility and not used by this method.
            Default is None.
        enbuy : Optional[pd.Series]
            Positions to buy. Default is None (from self.enbuy()).
        min_change : float
            Threshold on abs(signal / settle.fillna(1)). For a new buy, the
            denominator is 1 share, so the threshold is an absolute share
            amount. Default is 0.5.
        extra_cash : float
            Extra cash added to the portfolio. Default is 0.
        weight : Optional[pd.Series]
            Target weights aligned to hold.index.union(enbuy.index). Missing
            weights raise ValueError; extra weights are ignored. Default is None
            (equal membership weights).

        Returns
        -------
        pd.DataFrame
            Rebalance result with columns settle, hope, signal, filter and
            ranker. filter contains NaN below the threshold; ranker is NaN for
            codes outside the ranked pool.

        Notes
        -----
        Cached by quanta.libs.utils.lru_cache(maxsize=4). Arguments must be
        hashable; passing a Series for hold, ensell, enbuy or weight raises
        TypeError. Cache entries are not invalidated by account/factor changes.
        -----------------------------------------------------------------------
        计算目标持股数量并生成交易信号.

        参数
        ----
        hold : Optional[pd.Series]
            保留的仓位. 默认为 None (来自 self.hold()).
        ensell : Optional[pd.Series]
            仅为接口兼容保留, 本方法不使用. 默认为 None.
        enbuy : Optional[pd.Series]
            买入的仓位. 默认为 None (来自 self.enbuy()).
        min_change : float
            判断 abs(signal / settle.fillna(1)) 的阈值. 新买入的分母为 1 股,
            因此该阈值是绝对股数门槛. 默认为 0.5.
        extra_cash : float
            添加到投资组合的额外现金. 默认为 0.
        weight : Optional[pd.Series]
            目标权重, 对齐到 hold.index.union(enbuy.index). 权重缺失时抛出
            ValueError; 多余权重会被忽略. 默认为 None (等权).

        返回
        ----
        pd.DataFrame
            包含 settle, hope, signal, filter 和 ranker 的再平衡结果.
            低于阈值的 filter 为 NaN; 不在排名池中的 ranker 为 NaN.

        说明
        ----
        由 quanta.libs.utils.lru_cache(maxsize=4) 缓存. 参数必须可哈希;
        为 hold, ensell, enbuy 或 weight 传入 Series 会抛出 TypeError.
        账户或因子变化不会使缓存失效.
        -----------------------------------------------------------------------
        """
        hold = self.hold() if hold is None else hold
        enbuy = self.enbuy() if enbuy is None else enbuy
        portfolio_index = hold.index.union(enbuy.index)
        if weight is None:
            portfolio = pd.f.Series(1.0, pd.CategoricalIndex(portfolio_index), name=hold.name, state='settle')
        else:
            weight = weight.reindex(portfolio_index)
            if weight.isna().any():
                raise ValueError(
                    f'<WARNING>: {int(weight.isna().sum())} code(s) have no target weight: '
                    f'{list(weight.index[weight.isna()])[:10]}'
                )
            portfolio = pd.f.Series(weight, state='settle')
        portfolio = portfolio.share(self.settle().total_assets() + extra_cash).unadj().round(-2)
        df = pd.concat({'settle':self.settle(), 'hope': portfolio}, axis=1)
        df['signal'] = df['hope'].fillna(0) - df['settle'].fillna(0)
        df['filter'] = df['signal'][(df['signal'] / df['settle'].fillna(1)).abs() > min_change]
        df['ranker'] = self.ranker(df.index)
        return df

    def signal(self) -> pd.Series:
        """Extracts the trade signal from the rebalance result | 从再平衡结果中提取交易信号"""
        x = self.rebalance()['filter']
        x = pd.f.Series(x, name=self.settle().name, unit='share', is_adj=False)
        return x

    def write(self) -> None:
        """Writes the trade signal to the account pipeline | 将交易信号写入账户管道"""
        df = self.signal()
        df.index = [i.split('.')[0] for i in df.index]
        self.account.pipeline.write(
            df = df.to_frame().reset_index(),
            path = str(self.account.__order_path__/str(df.name.date()))
        )
