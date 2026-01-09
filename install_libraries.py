import sys
import subprocess

libraries = {
    "pandas": "pandas",
    "pathlib": "pathlib",
    "openpyxl": "openpyxl",
    "numpy": "numpy == 2.2.3",
    "pytest": "pytest",
    "pytest-mock": "pytest-mock",
    "xlsxwriter": "xlsxwriter",
    "calamine": "calamine"
}


def install_libraries():
    """
    Function to check and install all required packages for this project.
    """

    for library_name, install_spec in libraries.items():
        try:
            subprocess.check_call([sys.executable, '-m', 'pip', 'install', install_spec])
            print(f"Successfully installed {library_name}")

        except subprocess.CalledProcessError:
            print(f"Failed to install {library_name}")


install_libraries()