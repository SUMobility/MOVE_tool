#  Mobility Opportunity & Vulnerability Explorer Tool
This repository contains a library and Jupyter notebooks for the SUMC Mobility Opportunity & Vulnerability Explorer (MOVE) tool.

### Setting Up
First, add files to the `./rawData` folder as follows:
- EPA SmartLocation database
  - The Geodatabase labeled "ESRI Geodatabase" from the [SLT page](https://www.epa.gov/smartgrowth/smart-location-mapping#Trans45)
- FTA National Transit Database Facility Inventory
  - Download the Facility Inventory sheet linked [here](https://www.transit.dot.gov/ntd/data-product/2023-annual-database-facility-inventory). For different years, change the year in the URL
- USDOT Fatality Analysis Reporting System (FARS) - Accidents
  - Download the desired years of data from the linked site [here](https://geodata.bts.gov/datasets/usdot::fatality-analysis-reporting-system-fars-2024-accidents/about). For different years, change the year in the URL. 
- Highway Performance Monitoring System
  - Download the geodatabase file [here](https://geodata.bts.gov/datasets/5e6a977c2d7c4ec1bdc82e684d3384f2/about). 

You'll also need some API credentials:
- National Laboratory of the Rockies Alternative Fuels Data Center (NLR AFDC)
  - This data is provided through an API, but a key is required. Please [register for a key on NLR's developer site](https://developer.nlr.gov/) and save it to a file in `./rawData/secrets` folder
- TransitLand GTFS Feeds API
  - Obtain a free Interline API key from [their website](https://www.interline.io/transitland/plans-pricing/). You will need to register an account, but the free plan is more than sufficient for this application. Save the key in a file in `./rawData/secrets`.
- Census API
  - Obtain a free Census API Key from [their website](https://api.census.gov/data/key_signup.html). Save this key in a file in `./rawData/secrets`.
- Carto API
  - Obtain a free Carto API key from [their website](https://carto.com/basemaps/apikey/). Save this key in a file in `./rawData/secrets`.
- Load Area
  - Obtain a spatial data file containing a single Polygon or Multipolygon corresponding to the area you wish to load, and place it in the `./rawData` folder. The file must have EPSG:4326 as the CRS.

Next, setup your Python environment. This project was developed with Python 3.13, so using that version is recommended, on some systems this can be done by replacing `python` with `python3.13`. From the command line, create and use a virtual environment as follows:

Mac/*nix:
```bash
python -m venv env
source env/bin/activate
pip install -r requirements.txt
python -m playwright install firefox
```

Windows:
```bash
python -m venv env
./env/Scripts/activate
pip install -r requirements.txt
python -m playwright install firefox
```

Then, open `MOVE.ipynb`, either using an editor like VS Code or DataSpell, or by typing `jupyter notebook` on a command line in the virtual environment. A Jupyter Notebook will open in your web browser, where you can interact with the local files; just select `MOVE.ipynb` from the file list in your browser. Fill out the values in the `CONFIG` dictionary in the second cell with the names of your files and api keys as necessary. Instructions are present for each entry in the notebook. You may not need to change all entries. Finally, run all cells of the notebook to obtain all data (which might take a while), and view the maps. You can view definitions, schemas, and configuration files by referring to readmes in `./SEDataObjects` and `./SEDataObjects/transitWrappers`.

Much more detailed instructions, including a data dictionary, are provided in the [User Guide](https://github.com/SUMobility/MOVE_tool/blob/main/Mobility%20Opportunity%20and%20Vulnerability%20Explorer%20User%20Guide.md) in this repository.

### Contact
Please email [Colin](mailto:colin@sharedusemobilitycenter.org) if you need any help!
