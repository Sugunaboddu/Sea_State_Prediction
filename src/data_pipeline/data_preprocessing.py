import xarray as xr
import pandas as pd
import os

base_path = "data/ERA5"
output_file = "data/processed/sea_state_5years.csv"

first_file = True

for year in sorted(os.listdir(base_path)):

    year_path = os.path.join(base_path, year)
    if not os.path.isdir(year_path):
        continue

    for month in sorted(os.listdir(year_path)):

        month_path = os.path.join(year_path, month)
        if not os.path.isdir(month_path):
            continue

        oper_file = None
        wave_file = None

        for file in os.listdir(month_path):

            if "oper" in file and file.endswith(".nc"):
                oper_file = os.path.join(month_path, file)

            elif "wave" in file and file.endswith(".nc"):
                wave_file = os.path.join(month_path, file)

        if oper_file and wave_file:

            print("Processing:", oper_file)
            print("Processing:", wave_file)

            try:

                ds_oper = xr.open_dataset(oper_file)
                ds_wave = xr.open_dataset(wave_file)

                df_oper = ds_oper.to_dataframe().reset_index()
                df_wave = ds_wave.to_dataframe().reset_index()

                # atmospheric variables
                df_oper = df_oper[
                    ['valid_time','latitude','longitude','u10','v10','sst','sp']
                ]

                # wave variables
                df_wave = df_wave[
                    ['valid_time','latitude','longitude','swh','mwp','mwd']
                ]

                df = pd.merge(
                    df_oper,
                    df_wave,
                    on=['valid_time','latitude','longitude'],
                    how='inner'
                )

                if first_file:
                    df.to_csv(output_file, index=False)
                    first_file = False
                else:
                    df.to_csv(output_file, mode='a', header=False, index=False)

                ds_oper.close()
                ds_wave.close()

                del df_oper
                del df_wave
                del df

            except Exception as e:
                print("Error:", e)

print("CSV file created successfully")
print("Saved at:", output_file)