import ee
import pandas as pd
import time

ee.Authenticate()
ee.Initialize(project="917336656805")

# Define soil datasets
SOIL_DATASETS = {
    'projects/soilgrids-isric/ocs_mean': {'band': 'ocs_0-30cm_mean', 'name': 'soil_organic_carbon_stock', 'scale': 1},
    'projects/soilgrids-isric/bdod_mean': {'band': 'bdod_0-5cm_mean', 'name': 'soil_bulk_density', 'scale': 1},
    'projects/soilgrids-isric/cec_mean': {'band': 'cec_0-5cm_mean', 'name': 'soil_cation_exchange_capacity', 'scale': 1},
    'projects/soilgrids-isric/cfvo_mean': {'band': 'cfvo_0-5cm_mean', 'name': 'soil_coarse_fragments_volume', 'scale': 1},
    'projects/soilgrids-isric/clay_mean': {'band': 'clay_0-5cm_mean', 'name': 'soil_clay_content', 'scale': 1/10},
    'projects/soilgrids-isric/sand_mean': {'band': 'sand_0-5cm_mean', 'name': 'soil_sand_content', 'scale': 1/10},
    'projects/soilgrids-isric/silt_mean': {'band': 'silt_0-5cm_mean', 'name': 'soil_silt_content', 'scale': 1/10},
    'projects/soilgrids-isric/nitrogen_mean': {'band': 'nitrogen_0-5cm_mean', 'name': 'soil_nitrogen', 'scale': 1/100},
    'projects/soilgrids-isric/phh2o_mean': {'band': 'phh2o_0-5cm_mean', 'name': 'soil_ph', 'scale': 1/10},
    'projects/soilgrids-isric/soc_mean': {'band': 'soc_0-5cm_mean', 'name': 'soil_organic_carbon', 'scale': 1/10},
    'projects/soilgrids-isric/ocd_mean': {'band': 'ocd_0-5cm_mean', 'name': 'soil_organic_carbon_density', 'scale': 1},
}


def get_soil_value(lat, lon, asset_id, band_name, scale_factor):
    """Get a single soil value at a given lat/lon from a SoilGrids asset."""
    point = ee.Geometry.Point(lon, lat)
    image = ee.Image(asset_id).select(band_name)
    value = image.reduceRegion(
        reducer=ee.Reducer.first(),
        geometry=point,
        scale=250
    ).get(band_name)
    result = value.getInfo()
    if result is not None:
        result = result * scale_factor
    return result


def get_all_soil_values(lat, lon):
    """Get all soil values for a given lat/lon."""
    soil_values = {}
    for asset_id, info in SOIL_DATASETS.items():
        try:
            value = get_soil_value(lat, lon, asset_id, info['band'], info['scale'])
            soil_values[info['name']] = value
        except Exception as e:
            print(f"Error getting {info['name']} for ({lat}, {lon}): {e}")
            soil_values[info['name']] = None
    return soil_values


def main():
    df = pd.read_csv('data/transformed_genetic_data_with_soil.csv') #This file is not published. (NDA) 

    lat_col = "Latitude"
    lon_col = "Longitude"
    
    print(f"Using latitude column: '{lat_col}', longitude column: '{lon_col}'")
    print(f"Total samples: {len(df)}")

    # Init new columns
    for info in SOIL_DATASETS.values():
        df[info['name']] = None

    # Process samples
    for idx, row in df.iterrows():
        lat = row[lat_col]
        lon = row[lon_col]

        if pd.isna(lat) or pd.isna(lon):
            print(f"Skipping row {idx}: missing lat/lon")
            continue

        print(f"Processing sample {idx + 1}/{len(df)} at ({lat}, {lon})...")

        soil_values = get_all_soil_values(lat, lon)

        for col_name, value in soil_values.items():
            df.at[idx, col_name] = value

        # delay to avoid rate limits
        time.sleep(0.5)

    # Save results
    output_path = 'transformed_genetic_data_with_soil.csv'
    df.to_csv(output_path, index=False)
    print(f"Saved results to {output_path}")


if __name__ == '__main__':
    main()