"""潜在客户挖掘工作台（本地单页服务）。

只依赖 Python 标准库 + pandas / numpy / scikit-learn。数据只在 127.0.0.1 的本进程与
系统临时目录里处理，不访问任何外部网络。

启动
----
    python -m fkgb.workbench          # 或 python experiments/potential_customer/workbench.py
浏览器打开终端打印的地址（默认 http://127.0.0.1:7861）。

静态页面固定在包目录；演示数据默认取
``experiments/potential_customer/data/demo/bank30k``（30,000 人），可用环境变量
``FKGB_DEMO_DIR`` 覆盖（只对 30,000 人档生效；4,000 人档固定用 ``bank4k`` 做快速自检）。
"""

from .app import main

__all__ = ["main"]
