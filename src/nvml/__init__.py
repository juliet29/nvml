from nvml.constants import DataNames as dn
from nvml.df_names import dfc
from nvml.utils import das


def hello() -> str:
    return "Hello from nvml!"


__all__ = ["dn", "dfc", "das"]
