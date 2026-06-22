### MAIN PARAMETERS ### 
import numpy as np
MAIN_METHOD = "GPR"  # "GPR", "kriging", "RF_GPR"
USE_ENV_VAR = True
PLOT_ISOSCAPES = False
VERBOSE = False
REGRESSION = False 
FEATURE_TYPES = ["genetic", "chemical", "isotope"] #  ,"genetic", "chemical"] # , "genetic",  'chemical'] # 
TEST_METHOD = 'KF_GRD'  # TEST_OPTIONS = ['random', 'KF_RND', 'KF_GRD', 'KF_GCN', 'KF_GCE', 'KF_GCS', 'KF_GCW']
DROP_CORRELATION = True



# ============================================================================
# GRID SETTINGS
# ============================================================================
LAT_MIN = -2
LAT_MAX = 3.44847788
LON_MIN = 9.215381293
LON_MAX = 18.18534969
GRID_RESOLUTION = 250
GRID_PATH = f'data/congo_basin_grid_parallel_soil_{GRID_RESOLUTION}.csv'




# ============================================================================
# TRAINING SETTINGS
# ============================================================================
DATA_PATH = 'data/transformed_genetic_data_with_soil.csv'
SAVE_FLAG = True
PLOT_HPD = False

ENV_VARS = [
    'elevation', 'bio1', 'bio2', 'bio3', 'bio4', 'bio5', 'bio6', 'bio7',
    'bio8', 'bio9', 'bio10', 'bio11', 'bio12', 'bio13', 'bio14', 'bio15',
    'bio16', 'bio17', 'bio18', 'bio19', 'sea_dist_km',
    'soil_organic_carbon_stock', 'soil_bulk_density', 'soil_cation_exchange_capacity',
    'soil_coarse_fragments_volume', 'soil_clay_content', 'soil_sand_content',
    'soil_silt_content', 'soil_nitrogen', 'soil_ph', 'soil_organic_carbon',
    'soil_organic_carbon_density'
]

PRIOR_TYPE = 'flat'
SPEARMAN_THRESHOLD = 0.1
PCA_ENABLED = True
N_COMPONENTS = 0.99




KDE_DISTR = False  ##possible culprit, worse if true?? 

# ============================================================================
# GPR SETTINGS
# ============================================================================
GPR_N_ITERS = 101
GPR_LR = 0.009388
GPR_MEAN = 'constant'
GPR_KERNEL = "matern"
GPR_NOISE_INIT =  .07319624991123194
GPR_MATERN_NU = 2.5

# ============================================================================
# KRIGING SETTINGS
# ============================================================================
KRIGING_METHOD = "EBKRP"
VARIOGRAM_MODEL = 'spherical'
ANISOTROPY_SCALING = 2.0
ANISOTROPY_ANGLE = 30.0
ENABLE_VARIOGRAM_PLOTS = False

# ============================================================================
# FEATURE SETTINGS
# ============================================================================
np.random.seed(42)
FEATURES_DICT = {
     'genetic': [f"P{i}" for i in range(1,239)],
     'chemical': ["K", "Li", "Na", "Mg", "Al", "Si", "P", "Ca", "Ti", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "As", "Rb", "Sr", "Y", "Zr", "Mo", "Cd", "Sn", "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Sm", "Eu", "Gd", "Tb", "Dy", "Er", "Yb", "W", "Pb", "Bi"],
     'isotope': ["D2H", "X18O","X13C","dS"]
}
"""

FEATURES_DICT = {
     'genetic': ["P5"],
     'chemical': ["K"] , 
      'isotope': ["D2H"] 
}
"""




ISO_TYPE_MAP = {'P0': 'genetic', 'P1': 'genetic', 'P2': 'genetic', 'P3': 'genetic', 'P4': 'genetic', 'P5': 'genetic', 'P6': 'genetic', 'P7': 'genetic', 'P8': 'genetic', 'P9': 'genetic', 'P10': 'genetic', 'P11': 'genetic', 'P12': 'genetic', 'P13': 'genetic', 'P14': 'genetic', 'P15': 'genetic', 'P16': 'genetic', 'P17': 'genetic', 'P18': 'genetic', 'P19': 'genetic', 'P20': 'genetic', 'P21': 'genetic', 'P22': 'genetic', 'P23': 'genetic', 'P24': 'genetic', 'P25': 'genetic', 'P26': 'genetic', 'P27': 'genetic', 'P28': 'genetic', 'P29': 'genetic', 'P30': 'genetic', 'P31': 'genetic', 'P32': 'genetic', 'P33': 'genetic', 'P34': 'genetic', 'P35': 'genetic', 'P36': 'genetic', 'P37': 'genetic', 'P38': 'genetic', 'P39': 'genetic', 'P40': 'genetic', 'P41': 'genetic', 'P42': 'genetic', 'P43': 'genetic', 'P44': 'genetic', 'P45': 'genetic', 'P46': 'genetic', 'P47': 'genetic', 'P48': 'genetic', 'P49': 'genetic', 'P50': 'genetic', 'P51': 'genetic', 'P52': 'genetic', 'P53': 'genetic', 'P54': 'genetic', 'P55': 'genetic', 'P56': 'genetic', 'P57': 'genetic', 'P58': 'genetic', 'P59': 'genetic', 'P60': 'genetic', 'P61': 'genetic', 'P62': 'genetic', 'P63': 'genetic', 'P64': 'genetic', 'P65': 'genetic', 'P66': 'genetic', 'P67': 'genetic', 'P68': 'genetic', 'P69': 'genetic', 'P70': 'genetic', 'P71': 'genetic', 'P72': 'genetic', 'P73': 'genetic', 'P74': 'genetic', 'P75': 'genetic', 'P76': 'genetic', 'P77': 'genetic', 'P78': 'genetic', 'P79': 'genetic', 'P80': 'genetic', 'P81': 'genetic', 'P82': 'genetic', 'P83': 'genetic', 'P84': 'genetic', 'P85': 'genetic', 'P86': 'genetic', 'P87': 'genetic', 'P88': 'genetic', 'P89': 'genetic', 'P90': 'genetic', 'P91': 'genetic', 'P92': 'genetic', 'P93': 'genetic', 'P94': 'genetic', 'P95': 'genetic', 'P96': 'genetic', 'P97': 'genetic', 'P98': 'genetic', 'P99': 'genetic', 'P100': 'genetic', 'P101': 'genetic', 'P102': 'genetic', 'P103': 'genetic', 'P104': 'genetic', 'P105': 'genetic', 'P106': 'genetic', 'P107': 'genetic', 'P108': 'genetic', 'P109': 'genetic', 'P110': 'genetic', 'P111': 'genetic', 'P112': 'genetic', 'P113': 'genetic', 'P114': 'genetic', 'P115': 'genetic', 'P116': 'genetic', 'P117': 'genetic', 'P118': 'genetic', 'P119': 'genetic', 'P120': 'genetic', 'P121': 'genetic', 'P122': 'genetic', 'P123': 'genetic', 'P124': 'genetic', 'P125': 'genetic', 'P126': 'genetic', 'P127': 'genetic', 'P128': 'genetic', 'P129': 'genetic', 'P130': 'genetic', 'P131': 'genetic', 'P132': 'genetic', 'P133': 'genetic', 'P134': 'genetic', 'P135': 'genetic', 'P136': 'genetic', 'P137': 'genetic', 'P138': 'genetic', 'P139': 'genetic', 'P140': 'genetic', 'P141': 'genetic', 'P142': 'genetic', 'P143': 'genetic', 'P144': 'genetic', 'P145': 'genetic', 'P146': 'genetic', 'P147': 'genetic', 'P148': 'genetic', 'P149': 'genetic', 'P150': 'genetic', 'P151': 'genetic', 'P152': 'genetic', 'P153': 'genetic', 'P154': 'genetic', 'P155': 'genetic', 'P156': 'genetic', 'P157': 'genetic', 'P158': 'genetic', 'P159': 'genetic', 'P160': 'genetic', 'P161': 'genetic', 'P162': 'genetic', 'P163': 'genetic', 'P164': 'genetic', 'P165': 'genetic', 'P166': 'genetic', 'P167': 'genetic', 'P168': 'genetic', 'P169': 'genetic', 'P170': 'genetic', 'P171': 'genetic', 'P172': 'genetic', 'P173': 'genetic', 'P174': 'genetic', 'P175': 'genetic', 'P176': 'genetic', 'P177': 'genetic', 'P178': 'genetic', 'P179': 'genetic', 'P180': 'genetic', 'P181': 'genetic', 'P182': 'genetic', 'P183': 'genetic', 'P184': 'genetic', 'P185': 'genetic', 'P186': 'genetic', 'P187': 'genetic', 'P188': 'genetic', 'P189': 'genetic', 'P190': 'genetic', 'P191': 'genetic', 'P192': 'genetic', 'P193': 'genetic', 'P194': 'genetic', 'P195': 'genetic', 'P196': 'genetic', 'P197': 'genetic', 'P198': 'genetic', 'P199': 'genetic', 'P200': 'genetic', 'P201': 'genetic', 'P202': 'genetic', 'P203': 'genetic', 'P204': 'genetic', 'P205': 'genetic', 'P206': 'genetic', 'P207': 'genetic', 'P208': 'genetic', 'P209': 'genetic', 'P210': 'genetic', 'P211': 'genetic', 'P212': 'genetic', 'P213': 'genetic', 'P214': 'genetic', 'P215': 'genetic', 'P216': 'genetic', 'P217': 'genetic', 'P218': 'genetic', 'P219': 'genetic', 'P220': 'genetic', 'P221': 'genetic', 'P222': 'genetic', 'P223': 'genetic', 'P224': 'genetic', 'P225': 'genetic', 'P226': 'genetic', 'P227': 'genetic', 'P228': 'genetic', 'P229': 'genetic', 'P230': 'genetic', 'P231': 'genetic', 'P232': 'genetic', 'P233': 'genetic', 'P234': 'genetic', 'P235': 'genetic', 'P236': 'genetic', 'P237': 'genetic', 'P238': 'genetic', 'D2H': 'isotope', 'dS': 'isotope', 'X13C': 'isotope', 'X18O': 'isotope', 'Yb': 'chemical', 'W': 'chemical', 'Rb': 'chemical', 'Sr': 'chemical', 'Li': 'chemical', 'Na': 'chemical', 'Mg': 'chemical', 'Al': 'chemical', 'Si': 'chemical', 'P': 'chemical', 'K': 'chemical', 'Ca': 'chemical', 'Ti': 'chemical', 'Cr': 'chemical', 'Mn': 'chemical', 'Fe': 'chemical', 'Co': 'chemical', 'Ni': 'chemical', 'Cu': 'chemical', 'Zn': 'chemical', 'Ga': 'chemical', 'As': 'chemical', 'Y': 'chemical', 'Zr': 'chemical', 'Mo': 'chemical', 'Cd': 'chemical', 'Sn': 'chemical', 'Cs': 'chemical', 'Ba': 'chemical', 'La': 'chemical', 'Ce': 'chemical', 'Pr': 'chemical', 'Nd': 'chemical', 'Sm': 'chemical', 'Eu': 'chemical', 'Gd': 'chemical', 'Tb': 'chemical', 'Dy': 'chemical', 'Er': 'chemical', 'Pb': 'chemical', 'Bi': 'chemical'}



PER_TYPE_PARAMS =  { "isotope": {
                    "best_value_km": 523.6056557233977,
                    "lr": 0.001059371448287902,
                    "n_iters": 100,
                    "matern_nu": 2.5,
                    "noise_init": 0.007010694462522815,
                    "spearman_threshold": 0.2,
                    "correlation_threshold": 0.96
                    },
                    "genetic": {
                    "best_value_km": 268.7201981425887,
                    "lr": 0.008749102341789947,
                    "n_iters": 100,
                    "matern_nu": 2.5,
                    "noise_init": 0.010732941225614771,
                    "spearman_threshold": 0.15000000000000002,
                    "correlation_threshold": 0.92
                    }, 
                    "chemical": {
                    "best_value_km": 250.104600510522,
                    "lr": 0.017052744223573918,
                    "n_iters": 70,
                    "matern_nu": 2.5,
                    "noise_init": 0.0006823417639115617,
                    "spearman_threshold": 0.2,
                    "correlation_threshold": 0.9
                    }} if TEST_METHOD == 'KF_GRD' else {"isotope": {  "lr": 0.001180527290588347,  "n_iters": 30,
                         "matern_nu": 1.5,
                         "noise_init": 0.9184955209982172,
                         "spearman_threshold": 0.25,
                         "correlation_threshold": 0.93
                         }, "chemical": {  "lr": 0.4970110715287148,
                         "n_iters": 30,
                         "matern_nu": 1.5,
                         "noise_init": 0.0023522901983660323,
                         "spearman_threshold": 0.35000000000000003,
                         "correlation_threshold": 0.9
                         }, "genetic": { 
                         "best_value_km": 415.18151891841967,
                         "cv_method": "geographic",
                         "lr": 0.00011939188757832866,
                         "n_iters": 30,
                         "matern_nu": 2.5,
                         "noise_init": 0.048507688593111116,
                         "spearman_threshold": 0.25,
                         "correlation_threshold": 0.98
                         }}









"""if MAIN_METHOD == "GPR" else {
                    "isotope": {
                    "best_value_km": 526.163496994209,
                    "lr": 0.0025550476658699837,
                    "n_iters": 20,
                    "noise_init": 0.00025262536480999897,
                    "matern_nu": 2.5,
                    "rf_n_estimators": 50,
                    "rf_min_samples_leaf": 4,
                    "rf_max_features": 0.8,
                    "spearman_threshold": 0.30000000000000004,
                    "correlation_threshold": 0.8500000000000001
                    }, 
                    "chemical":  {
                    "best_value_km": 250.104600510522,
                    "lr": 0.017052744223573918,
                    "n_iters": 70,
                    "matern_nu": 2.5,
                    "noise_init": 0.0006823417639115617,
                    "spearman_threshold": 0.35,
                    "correlation_threshold": 0.9
                    }, 
                    "genetic": {
                    "best_value_km": 268.7201981425887,
                    "lr": 0.008749102341789947,
                    "n_iters": 100,
                    "matern_nu": 2.5,
                    "noise_init": 0.010732941225614771,
                    "spearman_threshold": 0.15000000000000002,
                    "correlation_threshold": 0.92
                    }}"""

### for backward plot: X180, 
# ============================================================================
# TEST SETTINGS
# ============================================================================
GEOGRAPHIC_TEST = False
OUTPUT_FILE = f"output//{MAIN_METHOD}"

COMPLETENESS_REQUIRED = 0.75

CORRELATION_THRESHOLD = .997


# ============================================================================
# GEOGRAPHIC DICTIONARY (Site Distribution)
# ============================================================================
GEO_DICT = {
    1: ['01LO01', '01LO02', '01LO04', '01LO06', '01LO09', '01LO10', '01LO11', '01LO15',
        '01LO18', '01LO19', '01LO21', '01LO23', '01LO25', '01LO26', '01LO27', '01LO51',
        '01LO52', '01LO53', '01LO54', '01LO55', '01LO03', '01LO05', '01LO07', '01LO08',
        '01LO12', '01LO13', '01LO14', '01LO16', '01LO17', '01LO20', '01LO22', '01LO24'],
    2: ['02LO78', '02LO51', '02LO56', '02LO57', '02LO58', '02LO61', '02LO62', '02LO65',
        '02LO66', '02LO67', '02LO68', '02LO69', '02LO70', '02LO72', '02LO73', '02LO74',
        '02LO75', '02LO76', '02LO77', '02LO79', '02LO02', '02LO52', '02LO54', '02LO55',
        '02LO59', '02LO63', '02LO71'],
    3: ['03LO75', '03LO53', '03LO54', '03LO56', '03LO57', '03LO58', '03LO59', '03LO65',
        '03LO66', '03LO67', '03LO69', '03LO71', '03LO72', '03LO73', '03LO74', '03LO78',
        '03LO79', '03LO80', '03LO81', '03LO82', '03LO51', '03LO52', '03LO60', '03LO61',
        '03LO62', '03LO63', '03LO68', '03LO70', '03LO77'],
    4: ['04LO01', '04LO02', '04LO03', '04LO04', '04LO05', '04LO06', '04LO07', '04LO09',
        '04LO10', '04LO12', '04LO13', '04LO18', '04LO19', '04LO23', '04LO24', '04LO25',
        '04LO27', '04LO28', '04LO29', '04LO32', '04LO08', '04LO16', '04LO17', '04LO20',
        '04LO21', '04LO22', '04LO26', '04LO31'],
    5: ['05LO01', '05LO02', '05LO03', '05LO04', '05LO05', '05LO06', '05LO08', '05LO09',
        '05LO12', '05LO13', '05LO14', '05LO16', '05LO17', '05LO18', '05LO19', '05LO20',
        '05LO23', '05LO27', '05LO28', '05LO30', '05LO11', '05LO15', '05LO21', '05LO22',
        '05LO24', '05LO25', '05LO29'],
    9: ['09LO02', '09LO03', '09LO04', '09LO06', '09LO10', '09LO12', '09LO13', '09LO14',
        '09LO15', '09LO16', '09LO18', '09LO19', '09LO20', '09LO21', '09LO26', '09LO28',
        '09LO30', '09LO34', '09LO05', '09LO07', '09LO09', '09LO11', '09LO22', '09LO23',
        '09LO24', '09LO31', '09LO33', '09LO35'],
    10: ['10LO01', '10LO02', '10LO03', '10LO07', '10LO08', '10LO11', '10LO12', '10LO13',
         '10LO14', '10LO15', '10LO16', '10LO18', '10LO19', '10LO20', '10LO21', '10LO22',
         '10LO23', '10LO24', '10LO28', '10LO32', '10LO10', '10LO25', '10LO05', '10LO06',
         '10LO26', '10LO27', '10LO30', '10LO31', '10LO34'],
    11: ['11LO01', '11LO03', '11LO05', '11LO06', '11LO07', '11LO10', '11LO11', '11LO14',
         '11LO16', '11LO17', '11LO19', '11LO20', '11LO21', '11LO23', '11LO25', '11LO26',
         '11LO28', '11LO30', '11LO32', '11LO34', '11LO35', '11LO13', '11LO18', '11LO24',
         '11LO29', '11LO31'],
    12: ['12LO03', '12LO04', '12LO05', '12LO07', '12LO09', '12LO10', '12LO11', '12LO12',
         '12LO13', '12LO17', '12LO19', '12LO20', '12LO21', '12LO23', '12LO25', '12LO27',
         '12LO28', '12LO29', '12LO31', '12LO32'],
    13: ['13LO04', '13LO05', '13LO07', '13LO08', '13LO09', '13LO11', '13LO12', '13LO13',
         '13LO15', '13LO17', '13LO19', '13LO21', '13LO22', '13LO23', '13LO24', '13LO26',
         '13LO29', '13LO31', '13LO33', '13LO34', '13LO01', '13LO02', '13LO20', '13LO25',
         '13LO27'],
    14: ['14LO01', '14LO02', '14LO04', '14LO06', '14LO11', '14LO13', '14LO14', '14LO19',
         '14LO21', '14LO22', '14LO24', '14LO25', '14LO27', '14LO29', '14LO31', '14LO32',
         '14LO33', '14LO34', '14LO38', '14LO40', '14LO23'],
    15: ['15LO03', '15LO04', '15LO05', '15LO09', '15LO12', '15LO13', '15LO15', '15LO17',
         '15LO19', '15LO20', '15LO23', '15LO25', '15LO26', '15LO27', '15LO28', '15LO30',
         '15LO34', '15LO37', '15LO39', '15LO40', '15LO07', '15LO10', '15LO11', '15LO18',
         '15LO24', '15LO32'],
    17: ['17LO01', '17LO05', '17LO06', '17LO07', '17LO09', '17LO13', '17LO16', '17LO19',
         '17LO22', '17LO24', '17LO25', '17LO26', '17LO28', '17LO29', '17LO30', '17LO32',
         '17LO34', '17LO35', '17LO37'],
    18: ['18LO01', '18LO03', '18LO04', '18LO05', '18LO06', '18LO07', '18LO09', '18LO10',
         '18LO12', '18LO15', '18LO16', '18LO18', '18LO19', '18LO20', '18LO22', '18LO24',
         '18LO27', '18LO28', '18LO30', '18LO32', '18LO08', '18LO14', '18LO21', '18LO23',
         '18LO26', '18LO29'],
    31: ['31LO01', '31LO02', '31LO03', '31LO04', '31LO05', '31LO06', '31LO07', '31LO08',
         '31LO09', '31LO10', '31LO11', '31LO12', '31LO13', '31LO14', '31LO15', '31LO16',
         '31LO17', '31LO18', '31LO19', '31LO20'],
    32: ['32LO03', '32LO04', '32LO05', '32LO06', '32LO07', '32LO09', '32LO10', '32LO11',
         '32LO12', '32LO13', '32LO15', '32LO20', '32LO21', '32LO23', '32LO24', '32LO25',
         '32LO26', '32LO28', '32LO30', '32LO53', '32LO16', '32LO08', '32LO17', '32LO19',
         '32LO52'],
    34: ['34LO01', '34LO03', '34LO04', '34LO05', '34LO06', '34LO08', '34LO10', '34LO11',
         '34LO12', '34LO13', '34LO15', '34LO16', '34LO17', '34LO19', '34LO20', '34LO21',
         '34LO22', '34LO25', '34LO32', '34LO33'],
    35: ['35LO01', '35LO02', '35LO04', '35LO08', '35LO10', '35LO12', '35LO13', '35LO15',
         '35LO16', '35LO17', '35LO22', '35LO23', '35LO25', '35LO26', '35LO27', '35LO28',
         '35LO29', '35LO31', '35LO32', '35LO33', '35LO06', '35LO07', '35LO14', '35LO19',
         '35LO21', '35LO30'],
    36: ['36LO01', '36LO02', '36LO03', '36LO04', '36LO05', '36LO06', '36LO08', '36LO09',
         '36LO10', '36LO11', '36LO14', '36LO15', '36LO20', '36LO22', '36LO23', '36LO24',
         '36LO26', '36LO27', '36LO28', '36LO31'],
    37: ['37LO01', '37LO03', '37LO05', '37LO07', '37LO09', '37LO12', '37LO13', '37LO15',
         '37LO18', '37LO19', '37LO20', '37LO21', '37LO22', '37LO23', '37LO24', '37LO25',
         '37LO26', '37LO27', '37LO28', '37LO29', '37LO04', '37LO06', '37LO08', '37LO10',
         '37LO11', '37LO14', '37LO17', '37LO30']
}

# ============================================================================
# CARDINAL SITE CLUSTERS
# ============================================================================
CARDINAL_SITE_CLUSTERS = {
    'northern': [10, 15, 3, 9, 17, 1],
    'southern': [37, 32, 18, 35, 31, 34],
    'eastern': [15, 17, 13, 14, 4, 5],
    'western': [31, 37, 3, 2, 34, 1]
}

CENTRAL_PERIPHERAL_SITES = {
    'central': [11, 9, 12, 10, 36, 18],
    'peripheral': [37, 15, 31, 17, 3, 13]
}

# ============================================================================
# EXPERIMENT SETTINGS
# ============================================================================
EXPERIMENT_VARIABLE = "feature_types"
EXPERIMENT_OPTIONS = [1, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 120, 150, 200]


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================
def get_site_name(matchname):
    """Find site number from a tree ID using GEO_DICT."""
    for site_num, trees in GEO_DICT.items():
        if matchname in trees:
            return site_num
    return None




