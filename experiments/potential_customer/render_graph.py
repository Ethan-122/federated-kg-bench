"""兼容入口：把 explanations.json 渲染成离线解释图（实现见 ``fkgb.graph.render``）。"""

from fkgb.graph.render import main, render

__all__ = ["main", "render"]

if __name__ == "__main__":
    main()
