"""fkgb —— 纵向联邦知识图谱实验系统。

模块划分
--------
``fkgb.data``      数据集下载、ID 映射与联邦切分生成
``fkgb.kge``       TransE 与 FedE 式联邦聚合（纵向关系切分）
``fkgb.graph``     关系图、多跳路径枚举与解释渲染
``fkgb.features``  客户特征矩阵与打分模型
``fkgb.mining``    潜在客户挖掘管线（打分 → 名单 → 解释 → 诊断）
``fkgb.eval``      Lift / AUROC、时间切分、零对照、前段选后段验
``fkgb.synth``     合成图谱与合成客户数据生成
``fkgb.workbench`` 本地工作台 HTTP 服务

子模块按需导入，``import fkgb`` 不拉起重依赖（torch / sklearn 均延迟加载）。
"""

__version__ = "0.2.0"

__all__ = ["__version__"]
