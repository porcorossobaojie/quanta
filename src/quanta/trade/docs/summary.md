# Summary: Trading & Execution (trade)

`trade` provides the account manager and broker pipeline adapters. The account
creates strategy-specific order and settlement directories, reads broker
settlement files into standardized flow Series and builds a broker adapter for
reading and writing trade files.

Public aliases:
- `quanta.trade.account` is the account class (`account.main.main`).
- `quanta.trade.pipeline.tonghua` is the Tonghua adapter class.

Design points:
- Account keyword arguments become private `_key` attributes. `system`, strategy
  and account names determine directory paths; `pipeline` and `broker` determine
  the adapter; `init_assets` is used by the empty-settlement fallback.
- The account requires a project `trade` configuration with a `system` section
  (`path`, `order`, `settle`) and a configured broker under
  `pipeline.tonghua`.
- `settle()` selects the lexicographically largest file in the settlement
  directory and ignores `file_name_by_date` for selection.
- Tonghua read/write operations are configured by broker-specific `dtype` and
  `columns`; some path-suffix cases skip work.
- The module contains no Numba kernels.

---

# 概要: 交易与执行 (trade)

`trade` 提供交易账户管理器与券商流水线适配器. 账户创建策略专用的订单和结算目录,
将券商结算文件读取为标准化 flow Series, 并构建用于读写交易文件的券商适配器.

公共别名:
- `quanta.trade.account` 是账户类 (`account.main.main`).
- `quanta.trade.pipeline.tonghua` 是同花顺适配器类.

设计要点:
- 账户的关键字参数存为 `_key` 私有属性. `system`, 策略名和账户名决定目录路径;
  `pipeline` 和 `broker` 决定适配器; `init_assets` 用于空结算回退.
- 账户需要项目 `trade` 配置中的 `system` 段 (`path`, `order`, `settle`) 以及
  `pipeline.tonghua` 下配置的券商.
- `settle()` 选择结算目录中字典序最大的文件, 文件选择忽略
  `file_name_by_date`.
- 同花顺读写由券商特定的 `dtype` 与 `columns` 配置; 某些后缀情形会跳过工作.
- 模块不包含 Numba 内核.
