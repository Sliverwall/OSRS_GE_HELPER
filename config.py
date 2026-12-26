'''
Config file used to store constants
'''

OSRS_GE_DB = "data/ge.db"

DATA_DIR = "data/"

HEADERS = {
    'User-Agent': 'Machine Learning Practice',
    'From': 'sliverwall (discord ID)'  # discord ID
}

API_REQUEST_INTERVAL_SECONDS = 1.0

TAX_LIMIT = 5000000
TAX_RATE = 0.02
TAX_MINIMUM = 1

SHOCK_MAX_BULK_CACHE_AGE_MINUTES = 120
SHOCK_MAX_TRADE_AGE_MINUTES = 15
SHOCK_PRICE_CONFIRMATION_MULTIPLIER = 1.02
SHOCK_MIN_ESTIMATED_PROFIT_GP = 100_000

'''
Default weight configs
'''
general_profit_weight = 0.94
general_sold_weight = 0.03
general_roi_weight = 0.01
general_vol_weight = 0.02
