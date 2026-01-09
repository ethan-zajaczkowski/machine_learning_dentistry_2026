import time
import requests
import numpy as np
import pandas as pd

from urllib.parse import quote
from utils.constants import ADDRESS_COLUMNS
from utils.file_functions import load_csv_dataset, save_csv_dataset
from utils.paths import addresses_as_lat_and_long_csv


class AddressProcessor:
    """
    A class to handle demographic columns of city, postal_code, state and country. 
    Turn this into latitudinal and longitudinal coordinates using the MapBox API.
    """

    def __init__(self, df, mode='load_from_csv', api_key='', job=None):
        """
        Initialize the address transformer.

        Args:
            df (pd df): Contains the df of exploratory_data_analysis.
            mode (str): Default is 'load_from_csv', which loads addresses from csv file. 
                        Can also be 'fetch_from_api' to fetch from MapBox API.
                        If False, then class will just remove the postal code columns and note add longitudnal and latitude columns.
            api_key (str): Default is None. MapBox API key (required if mode='fetch_from_api')
            job (str): Default is None. Can either be "brand_new" which will fetch all lat/long data
                       from scratch, or "update" which will load the existing csv, and simply add new long_lats.
        """

        ## ----- Mode Checking ----- ##
        if mode not in [False, 'load_from_csv', 'fetch_from_api']:
            raise ValueError("Mode must be either False, 'load_from_csv' or 'fetch_from_api'.")
        if job not in [None, 'brand_new', "update"]:
            raise ValueError("Mode must be either 'load_from_csv' or 'fetch_from_api'.")
        if api_key is not None and job is None:
            raise ValueError("Job must be either 'brand_new' or 'update'")

        ## ----- Settings ----- ##
        self.mode = mode
        self.address_as_lat_and_long_path = addresses_as_lat_and_long_csv
        self.api_key = api_key
        self.job = job

        ## ----- Dataframes ----- ##
        self.df = df
        self.address_csv = self.load_lat_and_long_csv()
        self.all_unique_research_id_df = self.get_all_unique_research_ids_df()
        self.new_unique_research_id_df = self.get_new_unique_research_ids_df()

    def get_all_unique_research_ids_df(self):
        """
        From self.df, return a df with only unique research_ids, along with each person's ADDRESS_COLUMNS.
        """
        return self.df[['research_id'] + ADDRESS_COLUMNS].drop_duplicates(subset=['research_id'])

    def get_new_unique_research_ids_df(self):
        """
        From self.df, return a df with only unique research_ids that are in self.all_unique_research_id_df
        but not in self.address_csv (i.e., new research_ids that need geocoding).
        """
        existing_research_ids = set(self.address_csv['research_id'].unique())

        # Filter to only include research_ids that are NOT in the existing CSV
        new_research_ids_df = self.all_unique_research_id_df[
            ~self.all_unique_research_id_df['research_id'].isin(existing_research_ids)
        ]

        if len(new_research_ids_df) > 0:
            if self.api_key == '':
                raise ValueError("Please insert a MapBox API key in text_processing/constants.py.")

        return new_research_ids_df

    def load_lat_and_long_csv(self):
        """
        Load pre-compiled latitudinal and longitudinal addresses from self.address_as_lat_and_long_path.
        """
        return load_csv_dataset(self.address_as_lat_and_long_path)

    ### ----- For mode == "load_from_csv", this will return the file ###

    def get_pre_compiled_lat_and_long(self):
        """
        Return self.address_as_lat_and_long_path.
        """
        return self.address_csv

    ### ----- For mode == "fetch_from_api", get brand new MapBox latitudes and longitudes ----- ###

    def get_coordinates_from_api(self):
        """
        Function to get latitude and longitude for each research_id.
        """
        # Part 1: Check mode
        if self.mode == "load_from_csv":
            ValueError("Wrong mode. Your current mode is load_from_csv.")

        # Part 2: Initialize settings
        if self.job == "brand_new":
            df = self.all_unique_research_id_df.copy()
        elif self.job == "update":
            df = self.new_unique_research_id_df.copy()

        # Settings for fetching
        delay = 0.1
        batch_size = 50

        # Part 2: Generate new latitude and longitude columns
        df['latitude'] = np.nan
        df['longitude'] = np.nan

        # Part 3: For each research_id, find their latitude and longitudes
        for idx, row in df.iterrows():
            print(f"\n--- Processing row {idx} (research_id: {row.get('research_id', 'N/A')}) ---")

            lat, lng = self.geocode_with_mapbox(row, delay)

            df.at[idx, 'latitude'] = lat
            df.at[idx, 'longitude'] = lng

            # Save every batch_size rows - overwrite the same file with updated data
            if (idx + 1) % batch_size == 0:
                if self.job == "brand_new":
                    save_csv_dataset(self.address_as_lat_and_long_path, df)
                    self.address_csv = self.load_lat_and_long_csv()
                elif self.job == "update":
                    self.update_batch_to_csv(df.iloc[:idx+1])
                print(f"💾 Updated file with {idx + 1} rows")

            print(f"\n--- Progress: {idx + 1}/{len(df)} rows processed ---")

        # Part 4: Final save after loop completes
        if self.job == "brand_new":
            save_csv_dataset(self.address_as_lat_and_long_path, df)
        elif self.job == "update":
            self.update_batch_to_csv(df)

        # Reload the address CSV to reflect updates
        self.address_csv = self.load_lat_and_long_csv()
        return self.address_csv

    def geocode_with_mapbox(self, row, delay):
        """
        Geocode using MapBox API.
        """
        time.sleep(delay)

        # Part 1: Possible combinations of address variants, in case one type doesn't work
        address_variants = self.build_address_variants(row)

        # Part 2: Using MapBox api, get the latitude and longitude
        for address in address_variants:
            result = self.mapbox_geocode(address, delay)
            if result:
                print(f" Geocode found: {result['lat']}, {result['lng']} using '{address}'")
                return result['lat'], result['lng']
            print(f" Geocode failed for: '{address}'")

        return None, None

    @staticmethod
    def build_address_variants(row):
        """
        Build address variants optimized for addresses. Used as a failsafe in case the postal code doesn't work.
        """

        variants = []

        city = row.get('city', '').strip() if pd.notna(row.get('city', '')) else ''
        postal_code = row.get('postal_code', '').strip() if pd.notna(row.get('postal_code', '')) else ''
        state = row.get('state', '').strip() if pd.notna(row.get('state', '')) else ''
        country = row.get('country', '').strip() if pd.notna(row.get('country', '')) else ''

        # For Canadian addresses, try these specific formats
        if postal_code and city and state:
            variants.append(f"{postal_code}, {city}, {state}, {country}") # Format: "T8N 5P9, St Albert, AB, Canada"
            variants.append(f"{city}, {state} {postal_code}") # Format: "St Albert, Alberta T8N 5P9"
            variants.append(f"{postal_code}, {state}, {country}") # Format: "T8N 5P9, Alberta, Canada"

        if postal_code:
            variants.append(f"{postal_code}, {country}")
            variants.append(postal_code)

        if city and state:
            variants.append(f"{city}, {state}, {country}")

        # Remove duplicates
        return list(dict.fromkeys([v for v in variants if v]))


    def mapbox_geocode(self, address, delay):
        """
        Geocode using MapBox API (best for addresses).
        """

        try:
            time.sleep(delay)  # Rate limiting

            url = f"https://api.mapbox.com/geocoding/v5/mapbox.places/{quote(address)}.json"
            params = {
                'access_token': self.api_key,
                'limit': 1,
                'types': 'postcode,address,place'
            }

            response = requests.get(url, params=params)
            response.raise_for_status()

            data = response.json()

            if not data.get('features'):
                return None

            # MapBox returns [lng, lat] - need to flip
            coords = data['features'][0]['center']
            return {
                'lat': coords[1],
                'lng': coords[0],  # longitude
                'display_name': data['features'][0]['place_name']
            }

        except Exception as e:
            print(f"MapBox geocoding error: {e}")
            return None

    def update_batch_to_csv(self, batch_df):
        """
        Update new batches to self.address_as_lat_and_long_path by appending new geocoded addresses.
        """

        if len(batch_df) == 0:
            print("No new addresses to add to CSV")
            return self.address_csv

        updated_df = pd.concat([self.address_csv, batch_df], ignore_index=True)
        updated_df = updated_df.drop_duplicates(subset=['research_id'], keep='last')
        updated_df = updated_df.sort_values('research_id').reset_index(drop=True)

        save_csv_dataset(self.address_as_lat_and_long_path, updated_df)

        print(f"Added {len(batch_df)} new addresses to CSV")

        return updated_df