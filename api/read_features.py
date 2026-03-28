import xarray as xr
import glob
import numpy as np


def get_features(lat, lon):

    # Find Copernicus NetCDF files
    phy_file = glob.glob("api/data/*phy*.nc")[0]
    wave_file = glob.glob("api/data/*wav*.nc")[0]

    # Open datasets
    ds_phy = xr.open_dataset(phy_file)
    ds_wave = xr.open_dataset(wave_file)

    # -------- Extract API Variables --------

    # Ocean currents
    uo = ds_phy["uo"].sel(latitude=lat, longitude=lon, method="nearest").values[0][0]
    vo = ds_phy["vo"].sel(latitude=lat, longitude=lon, method="nearest").values[0][0]

    # Temperature
    thetao = ds_phy["thetao"].sel(latitude=lat, longitude=lon, method="nearest").values[0][0]

    # Wave parameters
    VTPK = ds_wave["VTPK"].sel(latitude=lat, longitude=lon, method="nearest").values[0]
    VMDR = ds_wave["VMDR"].sel(latitude=lat, longitude=lon, method="nearest").values[0]

    # -------- Mapping to Model Features --------

    # Model expects these variables
    u10 = uo              # map ocean current → wind east-west
    v10 = vo              # map ocean current → wind north-south
    sst = thetao          # sea surface temperature
    mwp = VTPK            # mean wave period
    mwd = VMDR            # wave direction

    # Compute wind speed
    wind_speed = np.sqrt(u10**2 + v10**2)

    # Return features in same order as training dataset
    return u10, v10, sst, mwp, mwd, wind_speed