# -*- coding: utf-8 -*-
"""
Created on Tue Jan 13 17:56:33 2026

@author: Porco Rosso
"""
import os
import subprocess
from pathlib import Path

from quanta.libs.db.main import main as DuckDB


def launch_ui() -> None:
    """
    ===========================================================================
    Launches the DuckDB UI for the configured local database.

    Reads path and database from quanta.libs.db.main.main class attributes
    (database defaults to Locals), requires duckdb.exe and <database>.duckdb under
    path, and runs `duckdb.exe <database>.duckdb -ui` with a copy of the environment.
    Missing path or files print a message and return. The call blocks until the UI
    exits and does not check the process exit code. The -readonly switch is
    commented out in the command.

    Returns
    -------
    None
        Always returns None.
    ---------------------------------------------------------------------------
    为配置的本地数据库启动 DuckDB UI.

    从 quanta.libs.db.main.main 类属性读取 path 和 database (database 默认
    Locals), 要求 path 下存在 duckdb.exe 与 <database>.duckdb, 并使用环境变量
    副本运行 `duckdb.exe <database>.duckdb -ui`. path 或文件缺失时打印消息并返回.
    调用会阻塞直到 UI 退出, 不检查进程退出码. 命令中的 -readonly 开关被注释掉.

    返回
    ----
    None
        始终返回 None.
    ---------------------------------------------------------------------------
    """
    path = getattr(DuckDB, 'path', None)
    if not path:
        print("[quanta] DuckDB path is not configured; set it in <libs.yaml>.")
        return

    database = getattr(DuckDB, 'database', 'Locals')
    duckdb_exe = Path(path) / 'duckdb.exe'
    db_file = Path(path) / f"{database}.duckdb"

    if not duckdb_exe.is_file():
        print(f"[quanta] duckdb.exe not found at <{duckdb_exe}>.")
        return
    if not db_file.is_file():
        print(f"[quanta] database file not found at <{db_file}>.")
        return

    cmd = [
        str(duckdb_exe),
        str(db_file),
        # "-readonly",
        "-ui"
    ]

    # Start the UI; this blocks until exit. | 启动 UI; 阻塞直到退出.
    subprocess.run(cmd, env={**os.environ})


if __name__ == "__main__":
    launch_ui()
