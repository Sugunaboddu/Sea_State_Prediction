from datetime import datetime, timedelta
import copernicusmarine

# Get current UTC time
now = datetime.utcnow()

# Start and End time
start_time = now.strftime("%Y-%m-%dT%H:%M:%S")
end_time = (now + timedelta(hours=5)).strftime("%Y-%m-%dT%H:%M:%S")

# Bay of Bengal region
min_lon = 80
max_lon = 100
min_lat = 5
max_lat = 23


# 1️⃣ Fetch ocean physics variables
copernicusmarine.subset(
    dataset_id="cmems_mod_glo_phy_anfc_0.083deg_PT1H-m",
    variables=["uo", "vo", "thetao", "so"],
    minimum_longitude=min_lon,
    maximum_longitude=max_lon,
    minimum_latitude=min_lat,
    maximum_latitude=max_lat,
    start_datetime=start_time,
    end_datetime=end_time,
    output_directory="data"
)


# 2️⃣ Fetch wave variables (UPDATED)
copernicusmarine.subset(
    dataset_id="cmems_mod_glo_wav_anfc_0.083deg_PT3H-i",
    variables=["VHM0", "VTPK", "VMDR"],   # ← Added VHM0
    minimum_longitude=min_lon,
    maximum_longitude=max_lon,
    minimum_latitude=min_lat,
    maximum_latitude=max_lat,
    start_datetime=start_time,
    end_datetime=end_time,
    output_directory="data"
)

print("Ocean data downloaded successfully.")