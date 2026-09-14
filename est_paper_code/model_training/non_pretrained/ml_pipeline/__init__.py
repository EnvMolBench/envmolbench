# mypackage/__init__.py

# 将关键模块和函数暴露在包的顶层，方便调用
from . import main_runner
from . import utils
from . import clean_data

# 版本信息
__version__ = "1.0.0"

print("Custom ML Package for QSAR/QSPR workflow initialized.")