import math
import re
import pandas as pd


## Tooth ordering is done according to the FDI World Dental Federation notation

def generate_teeth_order():
    """
    Generates teeth order and categorizes teeth into Q1 (upper-right), Q2 (upper-left), Q3 (lower-right), and Q4 (lower-left).
    Returns a dictionary containing teeth categories and the combined teeth order.
    """

    upper_right_teeth = list(range(11, 19))[::-1]   # Q1: 18, 17, ..., 12, 11
    upper_left_teeth = list(range(21, 29))          # Q2: 21, 22, ..., 27, 28
    lower_left_teeth = list(range(31, 39))          # Q3: 38, 37, ..., 32, 31
    lower_right_teeth = list(range(41, 49))[::-1]   # Q4: 41, 42, ..., 47, 48

    teeth_order_dict = {
        "upper_right": upper_right_teeth,
        "upper_left": upper_left_teeth,
        "lower_right": lower_right_teeth,
        "lower_left": lower_left_teeth,
        "maxillary": upper_right_teeth + upper_left_teeth,
        "mandibular": lower_right_teeth + lower_left_teeth,
        "complete": upper_right_teeth + upper_left_teeth + lower_right_teeth + lower_left_teeth
    }
    return teeth_order_dict

def generate_site_order():
    """
    Generate the site order of each tooth.

    - Index 0 - 2 = Front || Index 3 - 5 = Back
    - All sites ordered from outward to inward
    """

    upper_right_sites = ["db", "dp", "b", "p", "mb", "mp"]   # Q1
    upper_left_sites = ["mb", "mp", "b", "p", "db", "dp"]    # Q2
    lower_left_sites = ["mb", "ml", "b", "l", "db", "dl"]    # Q3
    lower_right_sites = ["db", "dl", "b", "l", "mb", "ml"]   # Q4

    site_order_dict = {
        "upper_right": upper_right_sites,
        "upper_left": upper_left_sites,
        "lower_right": lower_right_sites,
        "lower_left": lower_left_sites
    }
    return site_order_dict

def generate_surface_order():
    """
    Generate the surface order for each tooth by quadrant and tooth type.
    Returns a dictionary mapping quadrants to surface orders for occlusal and incisal teeth.

    Surface order follows dental anatomy:

    - D (Distal), B (Buccal), P/L (Palatal/Lingual), O/I (Occlusal/Incisal), M (Mesial)
    - Ordered from posterior to anterior around tooth circumference
    """

    # Upper Right Quadrant (Q1)
    q1_occlusal = ['D', 'B', 'P', 'O', 'M']  # Premolars and molars (14-18)
    q1_incisal = ['D', 'B', 'P', 'I', 'M']   # Incisors and canines (11-13)

    # Upper Left Quadrant (Q2)
    q2_occlusal = ['M', 'B', 'P', 'O', 'D']  # Premolars and molars (24-28)
    q2_incisal = ['M', 'B', 'P', 'I', 'D']   # Incisors and canines (21-23)

    # Lower Left Quadrant (Q3)
    q3_occlusal = ['M', 'B', 'L', 'O', 'D']  # Premolars and molars (34-38)
    q3_incisal = ['M', 'B', 'L', 'I', 'D']   # Incisors and canines (31-33)

    # Lower Right Quadrant (Q4)
    q4_occlusal = ['D', 'B', 'L', 'O', 'M']  # Premolars and molars (44-48)
    q4_incisal = ['D', 'B', 'L', 'I', 'M']   # Incisors and canines (41-43)

    surface_order_dict = {
        "upper_right": {"q1_occlusal": q1_occlusal, "q1_incisal": q1_incisal},
        "upper_left": {"q2_occlusal": q2_occlusal, "q2_incisal": q2_incisal},
        "lower_left": {"q3_occlusal": q3_occlusal, "q3_incisal": q3_incisal},
        "lower_right": {"q4_occlusal": q4_occlusal, "q4_incisal": q4_incisal}
    }

    return surface_order_dict


def generate_tooth_site_surface_column_names(mode):
    """
    Generates a list of all tooth-site column names with site labels differing for upper and lower teeth

    - If mode = 'tooth_level', then the format will be ['t18', 't17', ..., 't38']
    - If mode = 'site_level', then the format will be ['t18_db', 't18_b', ..., 't38_ml']
    - If mode = 'surface_level', then the format will be ['t18_D', 't18_B', ..., 't38_D']
    """

    column_names = []
    teeth_order = generate_teeth_order()
    teeth_order_all = teeth_order["complete"]

    if mode == 'tooth_level':
        for tooth in teeth_order_all:
            column_names.append(format_tooth_column_name(tooth))

    elif mode == 'site_level':
        site_order = generate_site_order()
        for tooth in teeth_order_all:
            if tooth in teeth_order["upper_right"]:
                site_labels = site_order["upper_right"]
            elif tooth in teeth_order["upper_left"]:
                site_labels = site_order["upper_left"]
            elif tooth in teeth_order["lower_right"]:
                site_labels = site_order["lower_right"]
            elif tooth in teeth_order["lower_left"]:
                site_labels = site_order["lower_left"]

            for site in site_labels:
                column_names.append(format_tooth_site_or_surface_column_name(tooth, site))

    elif mode == 'surface_level':
        surface_order = generate_surface_order()
        incisal_and_occlusal_teeth = get_incisal_and_occlusal_teeth()

        for tooth in teeth_order_all:
            # Determine which quadrant and surface type
            if tooth in teeth_order["upper_right"]:
                if tooth in incisal_and_occlusal_teeth["Q1"]["incisal"]:
                    surface_labels = surface_order["upper_right"]["q1_incisal"]
                else:
                    surface_labels = surface_order["upper_right"]["q1_occlusal"]
            elif tooth in teeth_order["upper_left"]:
                if tooth in incisal_and_occlusal_teeth["Q2"]["incisal"]:
                    surface_labels = surface_order["upper_left"]["q2_incisal"]
                else:
                    surface_labels = surface_order["upper_left"]["q2_occlusal"]
            elif tooth in teeth_order["lower_left"]:
                if tooth in incisal_and_occlusal_teeth["Q3"]["incisal"]:
                    surface_labels = surface_order["lower_left"]["q3_incisal"]
                else:
                    surface_labels = surface_order["lower_left"]["q3_occlusal"]
            elif tooth in teeth_order["lower_right"]:
                if tooth in incisal_and_occlusal_teeth["Q4"]["incisal"]:
                    surface_labels = surface_order["lower_right"]["q4_incisal"]
                else:
                    surface_labels = surface_order["lower_right"]["q4_occlusal"]

            for surface in surface_labels:
                column_names.append(format_tooth_site_or_surface_column_name(tooth, surface))

    return column_names


### ----- Formating And Names ----- ###

def format_tooth_column_name(tooth: int):
    """
    This is the name of each tooth's column.
    - i.e. "t16" for tooth 16
    """
    return f"t{tooth}"

def format_tooth_site_or_surface_column_name(tooth, site_or_surface):
    """
    This is the name of each tooth and site or surface column.
    - i.e. "t16_db" for tooth 16 site db.
    """
    return f"t{tooth}_{site_or_surface}"

def get_tooth_name(tooth_number):
    """
    Returns the anatomical name of a tooth given its FDI number (1-48).
    """

    tooth_info = {
        # Maxillary Right Quadrant (Q1)
        11: "Maxillary Central Incisor",
        12: "Maxillary Lateral Incisor",
        13: "Maxillary Canine",
        14: "Maxillary First Premolar",
        15: "Maxillary Second Premolar",
        16: "Maxillary First Molar",
        17: "Maxillary Second Molar",
        18: "Maxillary Third Molar",

        # Maxillary Left Quadrant (Q2)
        21: "Maxillary Central Incisor",
        22: "Maxillary Lateral Incisor",
        23: "Maxillary Canine",
        24: "Maxillary First Premolar",
        25: "Maxillary Second Premolar",
        26: "Maxillary First Molar",
        27: "Maxillary Second Molar",
        28: "Maxillary Third Molar",

        # Mandibular Left Quadrant (Q3)
        31: "Mandibular Central Incisor",
        32: "Mandibular Lateral Incisor",
        33: "Mandibular Canine",
        34: "Mandibular First Premolar",
        35: "Mandibular Second Premolar",
        36: "Mandibular First Molar",
        37: "Mandibular Second Molar",
        38: "Mandibular Third Molar",

        # Mandibular Right Quadrant (Q4)
        41: "Mandibular Central Incisor",
        42: "Mandibular Lateral Incisor",
        43: "Mandibular Canine",
        44: "Mandibular First Premolar",
        45: "Mandibular Second Premolar",
        46: "Mandibular First Molar",
        47: "Mandibular Second Molar",
        48: "Mandibular Third Molar"
    }

    return tooth_info.get(tooth_number, "Unknown tooth number")


def get_incisal_and_occlusal_teeth():
    """
    Categorizes teeth by surface type (incisal vs occlusal) organized by FDI quadrants.

    Returns a dictionary with teeth grouped by quadrant and surface type.
    """

    tooth_surface_dict = {
        "Q1": {
            "incisal": [11, 12, 13],  # Upper right incisors/canines
            "occlusal": [14, 15, 16, 17, 18]  # Upper right premolars/molars
        },
        "Q2": {
            "incisal": [21, 22, 23],  # Upper left incisors/canines
            "occlusal": [24, 25, 26, 27, 28]  # Upper left premolars/molars
        },
        "Q3": {
            "incisal": [31, 32, 33],  # Lower left incisors/canines
            "occlusal": [34, 35, 36, 37, 38]  # Lower left premolars/molars
        },
        "Q4": {
            "incisal": [41, 42, 43],  # Lower right incisors/canines
            "occlusal": [44, 45, 46, 47, 48]  # Lower right premolars/molars
        },
        "complete": {
            "all_incisal": [11, 12, 13, 21, 22, 23, 31, 32, 33, 41, 42, 43],
            "all_occlusal": [14, 15, 16, 17, 18, 24, 25, 26, 27, 28, 34, 35, 36, 37, 38, 44, 45, 46, 47, 48]
        }
    }

    return tooth_surface_dict


## ----- Match Quadrant And Surface ----- ##

def match_quadrant(tooth: int):
    """
    Function that takes in a tooth, and determines a quadrant.
    """
    if 11 <= tooth <= 18:
        return "Q1"
    elif 21 <= tooth <= 28:
        return "Q2"
    elif 31 <= tooth <= 38:
        return "Q3"
    elif 41 <= tooth <= 48:
        return "Q4"

def match_surface(tooth_number):
    """
    Function that takes in a tooth, and determines if this is an incisal or occlusal tooth.
    """
    # Define incisal teeth (incisors and canines)
    incisal_teeth = {13, 12, 11, 21, 22, 23, 43, 42, 41, 31, 32, 33}

    # Define occlusal teeth (premolars and molars)
    occlusal_teeth = {18, 17, 16, 15, 14, 24, 25, 26, 27, 28, 48, 47, 46, 45, 44, 34, 35, 36, 37, 38}

    if tooth_number in incisal_teeth:
        return "incisal"
    elif tooth_number in occlusal_teeth:
        return "occlusal"
    else:
        return "unknown"

### ----- Variable Specific Functions ----- ###

def extract_surface_type_from_string(cell):
    """
    Extracts 'Buccal', 'Palatal' or 'Lingual' from the given cell string using regex.

    Returns: Extracted surface type (i.e. "Buccal" or "Palatal")

    Notes: Mainly for "bleeding" and "suppuration" variables
    """

    match = re.search(r"(Buccal|Palatal|Lingual)", cell)
    return match.group(1)

def bleeding_suppuration_column_determination(tooth_id, tooth_side, tooth_site, variable):
    """
    Function to determine which exact site on tooth_id the observed bleeding or suppuration belongs to.
    """
    quadrant = match_quadrant(tooth_id)
    remainder = tooth_site % 3

    # Define site mappings for each quadrant and surface
    site_mappings = {
        "Q1": {
            "Buccal": {1: "db", 2: "b", 0: "mb"},
            "Palatal": {1: "dp", 2: "p", 0: "mp"}
        },
        "Q2": {
            "Buccal": {1: "mb", 2: "b", 0: "db"},
            "Palatal": {1: "mp", 2: "p", 0: "dp"}
        },
        "Q3": {
            "Buccal": {1: "mb", 2: "b", 0: "db"},
            "Lingual": {1: "ml", 2: "l", 0: "dl"}
        },
        "Q4": {
            "Buccal": {1: "db", 2: "b", 0: "mb"},
            "Lingual": {1: "dl", 2: "l", 0: "ml"}
        }
    }

    # Look up the site character
    site = site_mappings.get(quadrant, {}).get(tooth_side, {}).get(remainder, "")

    return f"t{tooth_id}_{site}_{variable}"


def pockets_recession_column_determination(tooth_id, buccal_values, backside_values):
    """
    Function to determine which exact site on tooth_id the observed pocket or recession belongs to.
    """
    quadrant = match_quadrant(tooth_id)

    if quadrant == "Q1":
        return {'db': buccal_values[0], 'b': buccal_values[1], 'mb': buccal_values[2],
                'dp': backside_values[0], 'p':backside_values[1], 'mp': backside_values[2]}
    elif quadrant == "Q2":
        return {'mb': buccal_values[0], 'b': buccal_values[1], 'db': buccal_values[2],
                'mp': backside_values[0], 'p': backside_values[1], 'dp': backside_values[2]}
    elif quadrant == "Q3":
        return {'mb': buccal_values[0], 'b': buccal_values[1], 'db': buccal_values[2],
                'ml': backside_values[0], 'l': backside_values[1], 'dl': backside_values[2]}
    elif quadrant == "Q4":
        return {'db': buccal_values[0], 'b': buccal_values[1], 'mb': buccal_values[2],
                'dl': backside_values[0], 'l':backside_values[1], 'ml': backside_values[2]}

def get_teeth_by_furcation():
    """
    Return a dict with furcation and non_furcation teeth.
    """

    furcation_teeth = [18, 17, 16, 14, 24, 26, 27, 28, 48, 47, 46, 36, 37, 38]

    all_teeth = generate_teeth_order()["complete"]
    non_furcation_teeth = [tooth for tooth in all_teeth if tooth not in furcation_teeth]

    return {
        "furcation": furcation_teeth,
        "non_furcation": non_furcation_teeth
    }


def get_furcation_value(cell_value):
    """
    Given a string such as "1-B, 1-DP, 2-MP", return the largest integer found before the dash in each comma-separated item.
    If no integers are found, return 1 by default.
    """

    # If it's not a string, or it's empty after stripping, return 0.
    if not isinstance(cell_value, str):
        return 0
    cell_value = cell_value.strip()
    if cell_value == "":
        return 0

    max_num = None
    for part in cell_value.split(","):
        part = part.strip()
        if not part:
            continue
        # Get the part before the dash.
        left_side = part.split("-")[0].strip()
        try:
            num = int(left_side)
            if max_num is None or num > max_num:
                max_num = num
        except ValueError:
            # If left_side isn't a valid integer, ignore it.
            continue

    # If no valid integer was found, default to 1 (since the cell had some content)
    return max_num if max_num is not None else 1


def process_mag_value(cell):
    """
    Process the mag value of a cell.
    """

    if pd.isna(cell):
        return 0
    elif cell == "X":
        return 1
    else:
        return 0


def process_mobility_value(cell):
   """
   Process mobility values of any type. Returns string values.
   """

   if pd.isna(cell):
       return 0

   if isinstance(cell, str):
       cell = cell.strip()
       if cell == "+":
           return 0.5
       elif cell in {"1", "1,1"}:
           return 1
       elif cell == "+1":
           return 1.5
       elif cell == "2":
           return 2
       elif cell == "+2":
           return 2.5
       elif cell == "3":
           return 3

def process_plaque_value(cell):
    """
    Process plaque values of any type, returning a string value.
    """
    return cell

### ----- Universal Number System and FDI World Dental Organization ----- ###

def universal_to_fdi(universal_number: int):
    """
    Convert Universal numbering system to FDI system for permanent teeth.

    Args:
        universal_number (int): Tooth number in Universal system (1-32)

    Returns:
        int: Tooth number in FDI system (11-48) or None if invalid
    """

    # Mapping dictionary for Universal to FDI
    universal_to_fdi_map = {
        # Upper right quadrant (1)
        1: 18,  # Third molar (wisdom tooth)
        2: 17,  # Second molar
        3: 16,  # First molar
        4: 15,  # Second premolar
        5: 14,  # First premolar
        6: 13,  # Canine
        7: 12,  # Lateral incisor
        8: 11,  # Central incisor

        # Upper left quadrant (2)
        9: 21,  # Central incisor
        10: 22,  # Lateral incisor
        11: 23,  # Canine
        12: 24,  # First premolar
        13: 25,  # Second premolar
        14: 26,  # First molar
        15: 27,  # Second molar
        16: 28,  # Third molar (wisdom tooth)

        # Lower left quadrant (3)
        17: 38,  # Third molar (wisdom tooth)
        18: 37,  # Second molar
        19: 36,  # First molar
        20: 35,  # Second premolar
        21: 34,  # First premolar
        22: 33,  # Canine
        23: 32,  # Lateral incisor
        24: 31,  # Central incisor

        # Lower right quadrant (4)
        25: 41,  # Central incisor
        26: 42,  # Lateral incisor
        27: 43,  # Canine
        28: 44,  # First premolar
        29: 45,  # Second premolar
        30: 46,  # First molar
        31: 47,  # Second molar
        32: 48  # Third molar (wisdom tooth)
    }

    return universal_to_fdi_map.get(universal_number)

def round_to_n_sig_figs(x, n):
    if x == 0:
        return 0
    return round(x, -int(math.floor(math.log10(abs(x)))) + (n - 1))