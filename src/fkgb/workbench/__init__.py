"""潜在客户挖掘工作台（本地单页服务）。

只依赖 Python 标准库 + pandas / numpy / scikit-learn。数据只在 127.0.0.1 的本进程与
系统临时目录里处理，不访问任何外部网络。

启动
----
    python -m fkgb.workbench          # 或 python experiments/potential_customer/workbench.py
浏览器打开终端打印的地址（默认 http://127.0.0.1:8765）。

静态资源与 demo 数据按以下顺序查找：包目录 → 当前目录 → ``experiments/potential_customer``；
也可用环境变量 ``FKGB_DEMO_ROOT`` 指定 demo 数据目录。
"""

from .app import main

__all__ = ["main"]
