import numpy as np
import pandas as pd
import rasterio
import geopandas as gpd
import requests
import tempfile
import sys
from pathlib import Path
import os
import ee
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import multiprocessing as mp
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config import LAT_MAX, LAT_MIN, LON_MAX, LON_MIN, GRID_RESOLUTION
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')


# Define Congo Basin bounding box (approximate)
CONGO_BASIN_BOUNDS = {
    'min_lon': LON_MIN,
    'max_lon': LON_MAX,
    'min_lat': LAT_MIN,
    'max_lat': LAT_MAX
}
def authenticate_and_initialize(project_name):
    ee.Authenticate()
    ee.Initialize(project=project_name)

def create_congo_basin_grid(resolution):
    
    #Create a grid over the Congo Basin with specified resolution (number of cells in lat/lon)
    
    #Parameters:
    #resolution: tuple (n_lat, n_lon) specifying grid shape
    

    n_lat = resolution
    n_lon = resolution
    lons = np.linspace(CONGO_BASIN_BOUNDS['min_lon'], CONGO_BASIN_BOUNDS['max_lon'], n_lon)
    lats = np.linspace(CONGO_BASIN_BOUNDS['min_lat'], CONGO_BASIN_BOUNDS['max_lat'], n_lat)
    
    lon_grid, lat_grid = np.meshgrid(lons, lats)
    
    grid_data = []
    for i in range(lon_grid.shape[0]):
        for j in range(lon_grid.shape[1]):
            grid_data.append({
                'longitude': lon_grid[i, j],
                'latitude': lat_grid[i, j],
                'cell_id': f"{i}_{j}"
            })
    
    return pd.DataFrame(grid_data)

def add_elevation_data(df):
    
    #Add elevation data using Google Earth Engine
    
    #Requires authentication with GEE
      
    # Load GMTED2010 dataset
    dataset = ee.Image('USGS/GMTED2010_FULL')
    elevation = dataset.select('be75')  # Mean elevation
    
    # Create points from grid coordinates
    points = []
    for idx, row in df.iterrows():
        point = ee.Geometry.Point([row['longitude'], row['latitude']])
        points.append(point)
    
    # Sample elevation at each point
    elevations = []
    for point in tqdm(points, desc="Processing elevation data"):
        try:  
            sample = elevation.sample(point, 30).first()  # 30m resolution
            elev_value = sample.get('be75').getInfo()
            elevations.append(elev_value if elev_value is not None else 0)
        except:
            elevations.append(0)  # Default if sampling fails
            
    
    df['elevation'] = elevations
  
    return df



def add_elevation_data_parallel(df, max_workers=None):
    
    #Add elevation data using Google Earth Engine in parallel
    
    dataset = ee.Image('USGS/GMTED2010_FULL')
    elevation = dataset.select('be75')
    
    def get_elevation(row):
        try:
            point = ee.Geometry.Point([row['longitude'], row['latitude']])
            sample = elevation.sample(point, 30).first()
            elev_value = sample.get('be75').getInfo()
            return elev_value if elev_value is not None else 0
        except:
            return 0
    
    # Use ThreadPoolExecutor for I/O bound operations
    with ThreadPoolExecutor(max_workers=max_workers or min(32, len(df))) as executor:
        elevations = list(tqdm(
            executor.map(get_elevation, [row for _, row in df.iterrows()]),
            total=len(df),
            desc="Processing elevation data (parallel)"
        ))
    
    df['elevation'] = elevations
    return df

def add_worldclim_data_parallel(df, max_workers=None):
    
    #Add WorldClim data in parallel
    
    dataset = ee.Image('WORLDCLIM/V1/BIO')
    
    bio_columns = {
        'bio01': 'annual_mean_temperature',
        'bio02': 'mean_diurnal_range',
        'bio03': 'isothermality',
        'bio04': 'temperature_seasonality',
        'bio05': 'max_temp_warmest_month',
        'bio06': 'min_temp_coldest_month',
        'bio07': 'temperature_annual_range',
        'bio08': 'mean_temp_wettest_quarter',
        'bio09': 'mean_temp_driest_quarter',
        'bio10': 'mean_temp_warmest_quarter',
        'bio11': 'mean_temp_coldest_quarter',
        'bio12': 'annual_precipitation',
        'bio13': 'precip_wettest_month',
        'bio14': 'precip_driest_month',
        'bio15': 'precipitation_seasonality',
        'bio16': 'precip_wettest_quarter',
        'bio17': 'precip_driest_quarter',
        'bio18': 'precip_warmest_quarter',
        'bio19': 'precip_coldest_quarter'

    }
    
    def get_climate_data(row):
        point = ee.Geometry.Point([row['longitude'], row['latitude']])
        try:
            sample = dataset.sample(point, 1000).first()
            return {bio_code: sample.get(bio_code).getInfo() for bio_code in bio_columns.keys()}
        except:
            return {bio_code: 0 for bio_code in bio_columns.keys()}
    
    with ThreadPoolExecutor(max_workers=max_workers or min(32, len(df))) as executor:
        variables = list(tqdm(
            executor.map(get_climate_data, [row for _, row in df.iterrows()]),
            total=len(df),
            desc="Processing climate data (parallel)"
        ))
    
    # Add columns to dataframe with both bio codes and descriptive names
    for bio_code, column_name in bio_columns.items():
        df[bio_code] = [var[bio_code] for var in variables]
        #df[column_name] = [var[bio_code] for var in variables]
    
        # Scaling factors based on your specifications
    temp_vars = [
        "bio01", "bio02",  "bio04", "bio05", "bio06", "bio07","bio08", "bio09", "bio10", "bio11"
    ]
    print("grid_df columns before scaling:", grid_df.columns)
    # Temperature seasonality is scaled by 0.01 (Standard deviation * 100)


    # Other temperature variables are scaled by 0.1
    for var in temp_vars:
        if var in grid_df.columns:
            grid_df[var] = grid_df[var] * 0.1

    # Precipitation (bio12-19) is usually in mm (scale 1), so no change needed there
    # Rename temperature variables to remove leading zero (bio01 -> bio1, etc.)
    rename_dict = {col: col.replace('bio0', 'bio') for col in temp_vars + ["bio03"]}
    grid_df.rename(columns=rename_dict, inplace=True)
    
    return df

def add_soilgrid_data_parallel(df, max_workers=None):
    """
    Add and scale SoilGrids 2.0 data (0-5cm depth).
    Scaling:
    - pH, Clay, Sand, Silt, SOC: /10
    - Nitrogen: /100
    """
    soil_mapping = {
        'projects/soilgrids-isric/ocs_mean': {'band': 'ocs_0-30cm_mean', 'name': 'soil_organic_carbon_stock', 'scale': 1},
        'projects/soilgrids-isric/bdod_mean': {'band': 'bdod_0-5cm_mean', 'name': 'soil_bulk_density', 'scale': 1},
        'projects/soilgrids-isric/cec_mean': {'band': 'cec_0-5cm_mean', 'name': 'soil_cation_exchange_capacity', 'scale': 1},
        'projects/soilgrids-isric/cfvo_mean': {'band': 'cfvo_0-5cm_mean', 'name': 'soil_coarse_fragments_volume', 'scale': 1},
        'projects/soilgrids-isric/clay_mean': {'band': 'clay_0-5cm_mean', 'name': 'soil_clay_content', 'scale': 1/10},
        'projects/soilgrids-isric/sand_mean': {'band': 'sand_0-5cm_mean', 'name': 'soil_sand_content', 'scale': 1/10},
        'projects/soilgrids-isric/silt_mean': {'band': 'silt_0-5cm_mean', 'name': 'soil_silt_content', 'scale': 1/10},
        'projects/soilgrids-isric/nitrogen_mean': {'band': 'nitrogen_0-5cm_mean', 'name': 'soil_nitrogen', 'scale': 1/100},
        'projects/soilgrids-isric/phh2o_mean': {'band': 'phh2o_0-5cm_mean', 'name': 'soil_ph', 'scale': 1},
        'projects/soilgrids-isric/soc_mean': {'band': 'soc_0-5cm_mean', 'name': 'soil_organic_carbon', 'scale': 1/10},
        'projects/soilgrids-isric/ocd_mean': {'band': 'ocd_0-5cm_mean', 'name': 'soil_organic_carbon_density', 'scale': 1},
    }

    # Start with the first asset, then add bands from others
    soil_items = list(soil_mapping.items())
    combined_soil = ee.Image(soil_items[0][0]).select(soil_items[0][1]['band']).rename(soil_items[0][1]['name'])
    
    for asset_path, info in soil_items[1:]:
        img = ee.Image(asset_path).select(info['band']).rename(info['name'])
        combined_soil = combined_soil.addBands(img)

    error_count = [0]  # Use list to track errors in closure
    
    def get_soil_data(row):
        point = ee.Geometry.Point([row['longitude'], row['latitude']])

        try:
            sample = combined_soil.sample(point, 250).first()
            results = sample.toDictionary().getInfo()
        except Exception:
            # Silently return NaN for locations without data
            error_count[0] += 1
            scaled_results = {}
            for info in soil_mapping.values():
                scaled_results[info['name']] = np.nan
            return scaled_results
        
        scaled_results = {}
        for info in soil_mapping.values():
            val = results.get(info['name'])
            # Apply scaling if value exists, else return NaN
            scaled_results[info['name']] = (val * info['scale']) if val is not None else np.nan
        return scaled_results
    
    with ThreadPoolExecutor(max_workers=max_workers or min(32, len(df))) as executor:
        soil_results = list(tqdm(executor.map(get_soil_data, [row for _, row in df.iterrows()]),
                                total=len(df), desc="Processing SoilGrids data"))

    if error_count[0] > 0:
        print(f"⚠️  Warning: {error_count[0]}/{len(df)} locations had no SoilGrids data (filled with NaN)")


    soil_df = pd.DataFrame(soil_results)
    for col in soil_df.columns:
        df[col] = soil_df[col].values
    
    return df
    

def calculate_distance_from_sea(df, coastline_file=None):
 
    from shapely.geometry import Point
    from shapely.ops import nearest_points
    from math import radians, cos, sin, asin, sqrt
    
    def haversine_distance(lon1, lat1, lon2, lat2):
        lon1, lat1, lon2, lat2 = map(radians, [lon1, lat1, lon2, lat2])
        dlon = lon2 - lon1
        dlat = lat2 - lat1
        a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
        c = 2 * asin(sqrt(a))
        r = 6371  # Radius of Earth in kilometers
        return c * r
    
    # Load coastlines
    if coastline_file is None:
        try:
            print("Downloading Natural Earth 10m coastlines...")
            import zipfile
            # Download high-resolution coastlines - most accurate
            url = "https://naciscdn.org/naturalearth/10m/physical/ne_10m_coastline.zip"
            with tempfile.TemporaryDirectory() as tmpdir:
                zip_path = os.path.join(tmpdir, "coastline.zip")
                response = requests.get(url, timeout=30)
                with open(zip_path, 'wb') as f:
                    f.write(response.content)
                
                with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                    zip_ref.extractall(tmpdir)
                
                shp_file = os.path.join(tmpdir, "ne_10m_coastline.shp")
                if os.path.exists(shp_file):
                    coastlines = gpd.read_file(shp_file)
                    print(f"Loaded {len(coastlines)} coastline features")
                else:
                    raise Exception("Coastline shapefile not found")
                    
        except Exception as e:
            print(f"Download failed ({e}). Using Natural Earth boundaries...")
            try:
                world = gpd.read_file(gpd.datasets.get_path('naturalearth_lowres'))
                coastlines = gpd.GeoDataFrame(
                    geometry=world.geometry,
                    crs='EPSG:4326'
                )
            except:
                raise Exception("Could not load any coastline data")
    else:
        coastlines = gpd.read_file(coastline_file)
    
    print(f"Processing {len(df)} grid points...")
    
    def distance_to_coastline(lon, lat):
        point = Point(lon, lat)
        min_distance = float('inf')
        
        for idx, geom in enumerate(coastlines.geometry):
            try:
                if geom is None or geom.is_empty:
                    continue
                    
                # Use nearest_points for accurate closest point on geometry
                nearest_point_on_geom = nearest_points(point, geom)[1]
                
                # Calculate haversine distance to this closest point
                hav_dist = haversine_distance(
                    lon, lat, 
                    nearest_point_on_geom.x, nearest_point_on_geom.y
                )
                
                if hav_dist < min_distance:
                    min_distance = hav_dist
                    
                    # Early exit if we find something very close
                    if min_distance < 1:  # Less than 10 km away
                        break
                        
            except Exception as e:
                continue
        
        return min_distance if min_distance != float('inf') else 0
    
    # Calculate distance for all points
    df['sea_dist_km'] = df.apply(
        lambda row: distance_to_coastline(row['longitude'], row['latitude']),
        axis=1
    )
    
    print(f"Distance from sea - Min: {df['sea_dist_km'].min():.2f} km, "
          f"Max: {df['sea_dist_km'].max():.2f} km, "
          f"Mean: {df['sea_dist_km'].mean():.2f} km")
    
    return df


# Parallel execution example
print("Creating Congo Basin grid...")
grid_df = create_congo_basin_grid(GRID_RESOLUTION)

authenticate_and_initialize(project_name='917336656805')



print("Adding elevation data (parallel)...")
grid_df = add_elevation_data_parallel(grid_df, max_workers=16)

print("Adding temperature data (parallel)...")
grid_df = add_worldclim_data_parallel(grid_df, max_workers=16)

print("Calculating distance from sea...")
grid_df = calculate_distance_from_sea(grid_df)

print("Adding soil data (parallel)...")
grid_df = add_soilgrid_data_parallel(grid_df, max_workers=16)

# Example unit correction for pH (similar to your WorldClim temperature correction)
if 'soil_ph' in grid_df.columns:
    grid_df['soil_ph'] = grid_df['soil_ph'] / 10.0


print("\nSample of grid data:")
print(grid_df.head())

grid_df.to_csv(f'congo_basin_grid_parallel_soil_{GRID_RESOLUTION}.csv', index=False)
print(f"\nGrid saved with parallel processing: {len(grid_df)} cells")

grid_df = pd.read_csv(f'C:\\Users\\imaan\\OneDrive\\Documenten\\HIEC\\new_clean\\data\\congo_basin_grid_parallel_soil_{GRID_RESOLUTION}.csv')
# After adding WorldClim data, divide temperature variables by 10



# Set style for better visualizations
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

class ProvenanceDataChecker:

    def __init__(self, X_train_env, X_grid_env, y_train=None, env_names=None):
        
        # Convert to numpy arrays and ensure numeric types
        self.X_train = self._ensure_numeric(np.array(X_train_env))
        self.X_grid = self._ensure_numeric(np.array(X_grid_env))
        self.y_train = np.array(y_train) if y_train is not None else None
        
        self.env_names = env_names
            
        self.scaler = None
        self.X_train_scaled = None
        self.X_grid_scaled = None
        
    def _ensure_numeric(self, data):
        if data.dtype == object:
            # Convert object arrays to float, coercing errors to NaN
            data = pd.DataFrame(data).apply(pd.to_numeric, errors='coerce').values
        return data.astype(float)  # Ensure float type
    
    def _safe_statistics(self, data):
        if len(data) == 0 or np.all(np.isnan(data)):
            return {
                'mean': np.nan,
                'std': np.nan,
                'min': np.nan,
                'max': np.nan,
                'skew': np.nan,
                'kurtosis': np.nan,
                'nan_count': len(data)
            }
        
        # Remove NaN for calculations
        clean_data = data[~np.isnan(data)]
        nan_count = np.sum(np.isnan(data))
        
        if len(clean_data) == 0:
            return {
                'mean': np.nan,
                'std': np.nan,
                'min': np.nan,
                'max': np.nan,
                'skew': np.nan,
                'kurtosis': np.nan,
                'nan_count': nan_count
            }
        
        try:
            mean = np.nanmean(clean_data)
            std = np.nanstd(clean_data)
            min_val = np.nanmin(clean_data)
            max_val = np.nanmax(clean_data)
            
            # Calculate skew and kurtosis only if we have enough data
            if len(clean_data) > 2:
                skew = stats.skew(clean_data, nan_policy='omit')
                kurtosis = stats.kurtosis(clean_data, nan_policy='omit')
            else:
                skew = np.nan
                kurtosis = np.nan
                
        except Exception as e:
            print(f"Warning: Error calculating statistics: {e}")
            mean = std = min_val = max_val = skew = kurtosis = np.nan
            
        return {
            'mean': mean,
            'std': std,
            'min': min_val,
            'max': max_val,
            'skew': skew,
            'kurtosis': kurtosis,
            'nan_count': nan_count
        }
    
    
    def visualize_distributions(self, save_path=None):
      
        n_features = len(self.env_names)
        n_cols = min(4, n_features)
        n_rows = int(np.ceil(n_features / n_cols))
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(5*n_cols, 5*n_rows))
        plt.subplots_adjust(hspace=0.6)
        axes = axes.flatten() if n_features > 1 else [axes]
           
        bio_columns = {
            'bio1': 'annual mean temperature',
            'bio2': 'mean diurnal_range',
            'bio3': 'isothermality',                                                             
            'bio4': 'temperature_seasonality',
            'bio5': 'max temp warmest_month',
            'bio6': 'min temp coldest_month',
            'bio7': 'temperature annual_range',
            'bio8': 'mean temp wettest quarter',
            'bio9': 'mean temp driest quarter',
            'bio10': 'mean temp warmest quarter',
            'bio11': 'mean temp coldest quarter',
            'bio12': 'annual precipitation',
            'bio13': 'precip wettest month',
            'bio14': 'precip driest month',
            'bio15': 'precipitation seasonality',
            'bio16': 'precip wettest quarter',
            'bio17': 'precip driest quarter',
            'bio18': 'precip warmest quarter',
            'bio19': 'precip coldest quarter', 
            'soil_organic_carbon_stock': 'soil organic carbon stock',
            'soil_bulk_density': 'soil bulk density',
            'soil_cation_exchange_capacity': 'soil cation exchange capacity',
            'soil_coarse_fragments_volume': 'soil coarse fragments volume',
            'soil_clay_content': 'soil clay content',
            'soil_sand_content': 'soil sand content',
            'soil_silt_content': 'soil silt content',
            'soil_nitrogen': 'soil nitrogen',
            'soil_ph': 'soil ph',
            'soil_organic_carbon': 'soil organic carbon',
            'soil_organic_carbon_density': 'soil organic carbon density',
            'distance_from_sea_km': 'distance from sea (km)'}
        
        for i, (name, ax) in enumerate(zip(self.env_names, axes)):
            train_data = self.X_train[:, i]
            grid_data = self.X_grid[:, i]
            
            # Remove NaN for plotting
            train_clean = train_data[~np.isnan(train_data)]
            grid_clean = grid_data[~np.isnan(grid_data)]
            
         
            # Plot histograms
            if len(train_clean) > 0:
                ax.hist(train_clean, bins=50, alpha=0.6, density=True, label='Training', color='blue')
            if len(grid_clean) > 0:
                ax.hist(grid_clean, bins=50, alpha=0.6, density=True, label='Grid', color='red')
            
            # Add KDE 
            sns.kdeplot(train_clean, ax=ax, color='blue', linewidth=2)
            sns.kdeplot(grid_clean, ax=ax, color='red', linewidth=2)
        
            # Add vertical lines for means
            ax.axvline(np.mean(train_clean), color='blue', linestyle='--', alpha=0.8, linewidth=1.5)
            ax.axvline(np.mean(grid_clean), color='red', linestyle='--', alpha=0.8, linewidth=1.5)
        
            # Set title with stats
            title = bio_columns.get(name, name)
            if len(train_clean) > 0:
                title += f'\nTrain: μ={np.mean(train_clean):.2f} σ={np.std(train_clean):.2f}'
            if len(grid_clean) > 0:
                title += f'\nGrid: μ={np.mean(grid_clean):.2f} σ={np.std(grid_clean):.2f}'
           
            ax.set_title(title, fontsize=20)
            ax.set_xlabel('Value', fontsize=20)
            ax.set_ylabel('Density', fontsize=20)
            ax.tick_params(axis='x', labelsize=15)
            ax.tick_params(axis='y', labelsize=15)

            if len(train_clean) > 0 or len(grid_clean) > 0:
                ax.legend(fontsize=12)
            ax.grid(True, alpha=0.3)
            
        # Hide empty subplots
        for j in range(i+1, len(axes)):
            axes[j].set_visible(False)
        plt.suptitle('Soil and Geographic Variable Distributions in training data and on grid', fontsize=25)
        #plt.tight_layout()
        plt.savefig(f"C:\\Users\\imaan\\OneDrive\\Documenten\\HIEC\\new_clean\\figures\\distributions_soil_{GRID_RESOLUTION}.png", dpi=300, bbox_inches='tight')
        plt.close()
    
    
    
    def run_full_analysis(self, save_prefix=None):
        dist_path = f"distributions_{GRID_RESOLUTION}.png"
        self.visualize_distributions(dist_path)
        
       
   

X_train = pd.read_csv('C:\\Users\\imaan\\OneDrive\\Documenten\\HIEC\\new_clean\\data\\transformed_genetic_data_with_soil.csv')
X_grid = pd.read_csv(f'C:\\Users\\imaan\\OneDrive\\Documenten\\HIEC\\new_clean\\data\\congo_basin_grid_parallel_soil_{GRID_RESOLUTION}.csv')
env_names = [  
    'soil_organic_carbon_stock',
    'soil_bulk_density',
    'soil_cation_exchange_capacity',
    'soil_coarse_fragments_volume',
    'soil_clay_content',
    'soil_sand_content',
    'soil_silt_content',
    'soil_nitrogen',
    'soil_ph',
    'soil_organic_carbon',
    'soil_organic_carbon_density',
    'sea_dist_km' ,
    'bio1',
    'bio2',
    'bio3',
    'bio4',
    'bio5',
    'bio6',
    'bio7',
    'bio8',
    'bio9',
    'bio10',
    'bio11',
    'bio12',
    'bio13',
    'bio14',
    'bio15',
    'bio16',
    'bio17',
    'bio18',
    'bio19'
        ]


# Strip spaces from all column names
X_train.columns = X_train.columns.str.strip()
X_grid.columns = X_grid.columns.str.strip()
# Print column names for both datasets

# Turn all "na" entries into NaN
X_train = X_train.replace("NA", np.nan)
X_grid = X_grid.replace("NA", np.nan)


# Keep only environmental variables columns
X_train = X_train[env_names]
X_grid = X_grid[env_names]

# Also strip spaces from env_names list if needed
env_names = [name.strip() for name in env_names]
# Initialize and run analysis
checker = ProvenanceDataChecker(X_train, X_grid, env_names=env_names)
recommendations = checker.run_full_analysis()
