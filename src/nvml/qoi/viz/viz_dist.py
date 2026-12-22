import seaborn as sns
import xarray as xr

from nvml import dn


def plot_qoi_dist(ds: xr.Dataset):
    data = ds.median(dn.wind_sector).to_pandas()
    f = sns.displot(data)
