import os
import pandas as pd

def save_csv_dataset(destination, dataframe, new_filename=None, index=False):
    """
    Saves dataframe to a CSV file.
    """
    try:
        if os.path.isdir(destination):
            destination = os.path.join(destination, new_filename)
            dir_path = os.path.dirname(destination)
            destination = os.path.join(dir_path, new_filename)
        dataframe.to_csv(destination, index=index)
        print(f"Data successfully saved to {destination}")
    except Exception as e:
        print(f"An error occurred while saving the file: {e}")


def load_csv_dataset(file_path, extension=None):
    """
    Loads dataframe from the given file path. Return None if error occurs.
    """

    if extension is not None:
        file_path = os.path.join(file_path, extension)

    try:
        dataset = pd.read_csv(file_path)
        print(f"Dataset loaded successfully from {file_path}.")
        return dataset
    except FileNotFoundError:
        print(f"Error: The file at {file_path} was not found.")
    except pd.errors.ParserError:
        print(f"Error: The file at {file_path} could not be parsed. Ensure it is a valid CSV file.")
    except Exception as e:
        print(f"An unexpected error occurred while loading the dataset: {e}")
    return None