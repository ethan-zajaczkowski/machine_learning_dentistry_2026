## File for keeping track of certain constants

## For almost all raw datasets, these are the columns used to identify a unique exam
EXAM_COLUMNS = ["ResearchID", "CHART DATE", "CHART ID"]
EXAM_COLUMNS_WITH_CHART_TITLE = ["ResearchID", "CHART DATE", "CHART TITLE", "CHART ID"]

## For bleeding and suppuration, we grouped unique teeth by these keys
BLEEDING_SUPPURATION_GROUP_KEYS = ["TOOTH NBR", "AREA", "TOOTH SURFACE"]

## In the interim dataset and beyond, each unique exam will be defined be these variables
EXAM_IDENTIFIERS = ['research_id', 'exam_date', 'exam_type', 'exam_id']
EXAM_IDENTIFIERS_WITHOUT_EXAM_TYPE = ['research_id', 'exam_date', 'exam_id']

# Demographic Columns
ADDRESS_COLUMNS = ['city', 'postal_code', 'state', 'country']
BINARY_COLUMNS = ['gender', 'active', 'tobacco_user', 'past_periodontal_treatment']

DEMOGRAPHIC_COLUMNS = ['gender', 'date_of_birth'] + ADDRESS_COLUMNS + ['education_level', 'occupation'] + BINARY_COLUMNS[1:] + ['periodontal_disease_risk']

# Teeth Specific
WISDOM_TEETH = [18, 28, 48, 38]

# All Variables Possible
TOOTH_VARIABLES = ["furcation", "mag", "mobility", "plaque"]
SITE_VARIABLES = ["bleeding", "pocket", "recession", "suppuration"]

## APIs
MAPBOX_API_KEY = "pk.eyJ1IjoiZXRoYW56YWphY3oiLCJhIjoiY2xxaGRic2ZyMHZ1ajJrbW0wbWZzc3pqMCJ9.ipJ5CLufycN3XPlOvEzGLw"