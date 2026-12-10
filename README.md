
# REVUB (Renewable Electricity Variability, Upscaling and Balancing) 

# <img src="./envs/header_logo.png" align="right" />

Authors: Sebastian Sterl


Contact author: sebastian.sterl@vub.be

# 1. Introduction
The main objective of REVUB is to model how the operation and dispatch of hydropower plants can be hybridised with variable solar and wind power (VRE) plants, allowing the combination of hydro with VRE to operate "as a single unit" to provide reliable electricity supply and load-following services.

This model has been used for several peer-reviewed publications related to regional power system interconnection, solar/wind integration, and drought resilience, as well as in due diligence processes for power plant financing.

A detailed description of all involved principles and equations can be found in the dedicated [Manual](https://github.com/VUB-HYDR/REVUB/blob/master/3_Manual/REVUB_manual.pdf).

The REVUB code simulates dedicated hydropower plant operation to provide an effective capacity credit to VRE under technical, hydrological, and environmental constraints, and allows to derive:

* Suitable mixes of hydro, solar and wind power to maximise load-following under user-defined constraints;
* Operating rules for hydropower reservoirs to enable this load-following across wet- and dry-year conditions;
* Hourly to decadally resolved hydro, solar and wind power generation and dispatch.

# 2. Installation
The most recent version of the REVUB model was written for Python 3.13.

The [envs](https://github.com/VUB-HYDR/REVUB/tree/master/envs) folder contains a .yaml configuration file to install the needed packages to run the latest REVUB release.

To install the environment, carry out the following steps:
* Download the .yaml configuration file into a local folder.
* Navigate to that folder in an Anaconda Prompt or terminal:
``` bash
cd [path to the folder containing environment.yaml]
```
* Install the environment:
``` bash
conda env create -f environment.yaml
```

# 3. Running REVUB

A [training dataset](https://github.com/VUB-HYDR/REVUB/tree/master/4_Training), allowing the user to set up a REVUB simulation from scratch, learn how to set up input data, and become acquainted with simulation control, is available in English (EN) and Spanish (ES).

Any REVUB run is controlled by a "control file" in Excel (*control_file.xlsx*) where the user controls overall modelling parameters, and reads in several Excel files with tabulated time series and other data (*data_xxx.xlsx*) from the [inputs](https://github.com/VUB-HYDR/REVUB/tree/master/inputs) folder. 

Assuming the required data input has been duly collected into the required spreadsheets (see the training dataset), REVUB is run as follows:

* Make sure to have a local clone/copy of this repository.
* Navitage to the repository folder in an Anaconda Prompt or terminal, and activate the environment:
``` bash
cd [path to the repository folder]
conda activate revub
```
* Run REVUB with the following command (and follow the instructions):
``` bash
python revub.py
```
* Once the model has finished, the user can extract results and visualisations (according to preferences set in the control file) using the following command:
``` bash
python revub_visualise.py
```

# 4. Code structure

The REVUB code is divided into four scripts [located here](https://github.com/VUB-HYDR/REVUB/tree/master/1_REVUB_code): one for initialisation (A), one containing the core code (B), and two for plotting (C). 
For a detailed explanation of the purpose of each file and the equations solved by the core code, the user is referred to the Manual.
The commands shown in the section above activate these scripts: first scripts A-B to produce all results, and thereafter script C to extract principal outputs and visualisations. 

### Scripts

#### **A_REVUB_initialise**

This script initialises the data needed for a simulation to run.

#### **B_REVUB_main_code**

This script runs the actual REVUB model simulation and optimisation.

At the end of this script, a new folder is created for the run in question in the [outputs](https://github.com/VUB-HYDR/REVUB/tree/master/outputs) directory. All principal model output is saved into a separate subfolder named "intermediate". 
 
#### **C_REVUB_plotting_individual**

This script produces figure and table outputs in the run-specific folder in the [outputs](https://github.com/VUB-HYDR/REVUB/tree/master/outputs) directory for the individually simulated plants, chosen by the user from the control file.

The figures include various time series and statistical charts on - among other things - reservoir dynamics (drawdown and refilling) without and with hydro-VRE hybridisation, electricity generation of the hydro-VRE complex from hourly to seasonal and multianual scales, and the corresponding hydropower plant operation (rule curves, turbine activity, mode of operation).

#### **C_REVUB_plotting_multiple**

This script produces figure and table outputs in the run-specific folder in the [outputs](https://github.com/VUB-HYDR/REVUB/tree/master/outputs) folder of the overall power mix of a given region/country/grid. 

For a user-defined ensemble of the simulated plants, which the user can set in the control file, the script aggregates overall hydro-solar-wind power generation from this ensemble at hourly, seasonal and multiannual time scales, and compares it to a user-set overall hourly power demand curve (representing overall demand in the country/region/grid). 

The difference between hydro-VRE and this overall demand is assumed to be covered by other flexible power sources (e.g. thermal power sources or imports). Thus, this script can be used to provide insights on the overall power mix of a country/region/grid upon implementing hydro-VRE complementary operation.

The script also provides statistics on ramping needs of hydropower plants and other flexible sources under the investigated scenarios.


### Auxiliary code

To assist the data preparation phase, an [auxiliary script](https://github.com/VUB-HYDR/REVUB/tree/master/2_Auxiliary_script) is available to convert common non-hourly data formats into (pseudo)-hourly time series required for the *data_xxx.xlsx* files.


## Versions
Version 2.0.1 - in preparation

Version 2.0.0 - November 2026

Version 1.2.1 - August 2026

Version 1.2.0 - July 2026

Version 1.1.1 - January 2026

Version 1.1.0 - May 2025

Version 1.0.4 - April 2024

Version 1.0.3 - November 2023

Version 1.0.2 - October 2023

Version 1.0.1 - September 2023

Version 1.0.0 - August 2023

Version 0.1.0 - January 2020

## License
See also the [LICENSE](./LICENSE.md) file.

## Acknowledgements
The following funding sources are gratefully acknowledged:
* 2025-26: Flemish Inter-University Development Cooperation ([VLIR-UOS](https://www.vliruos.be/)), Global Minds XREI Staff Mobility project "_Ecuador's electricity crisis 2023-24: Drought impacts on hydropower and mitigation through variable renewables_". 
* 2023-24: [The World Bank](https://www.worldbank.org/ext/en/home) (WB), Infrastructure Energy & Extractives Global Knowledge Unit (IEEGK), PO Number 8831242.
* 2022: [International Rivers](https://www.internationalrivers.org/), consulting contract "_Alternatives to new hydropower to meet energy needs in the Republic of Guinea_".
* 2018-21: Project CIREG, part of [ERA4CS](https://jpi-climate.eu/programme/era4cs/), an ERA-NET Co-fund action initiated by JPI Climate, funded by BMBF (DE), FORMAS (SE), BELSPO (BE) and IFD (DK) with co-funding from the EU's Horizon2020 Framework Program, Grant 690462.

## References
The REVUB model has so far been used in, and/or inspired the methods of, the following publications/documents:
* S. Sterl, L.E. Pineda, T. Mast, Y. Rodríguez, P. Muñoz, and W. Thiery. [_Variable renewables fortify Ecuador's power system against recurrences of drought-driven energy crises_](https://doi.org/10.1038/s44221-026-00617-w). Nature Water __4__, 571–585 (2026).
* H. Hoff, M. Ogeya, D. de Condappa, R.J. Brecha, M.A.D. Larsen, K. Halsnæs, S. Salack, S. Sanfo, S. Sterl, and S. Liersch. [_Stakeholder-guided, model-based scenarios for a climate- and water-smart electricity transition in Ghana and Burkina Faso_](https://doi.org/10.1016/j.esr.2023.101149). Energy Strategy Reviews __49__ (2023).
* P. Donk, S. Sterl, W. Thiery, and P. Willems. [_A policy framework for power system planning towards optimized integration of renewables under potential climate change – The Small Island Developing States perspective_](https://doi.org/10.1016/j.enpol.2023.113526). Energy Policy __177__ (2023).
* S. Sterl and W. Thiery. [_La faisabilité du solaire PV pour remplacer la centrale hydroélectrique de Koukoutamba en Guinée: Étude quantitative_](http://dx.doi.org/10.13140/RG.2.2.26548.83848). Vrije Universiteit Brussel, Brussels, Belgium (2022).
* S. Sterl, A. Devillers, C.J. Chawanda, A. van Griensven, W. Thiery, and D. Russo. [_A spatiotemporal atlas of hydropower in Africa for energy modelling purposes_](https://doi.org/10.12688/openreseurope.13392.3). Open Research Europe __1__, 29 (2021).
* S. Sterl, D. Fadly, S. Liersch, H. Koch, and W. Thiery. [_Linking solar and wind power in eastern Africa with operation of the Grand Ethiopian Renaissance Dam_](https://doi.org/10.1038/s41560-021-00799-5). Nature Energy __6__, 407–418 (2021).
* P. Donk, S. Sterl, W. Thiery, and P. Willems. [_REVUB-Light: A parsimonious model to assess power system balancing and flexibility for optimal intermittent renewable energy integration—A study of Suriname_](https://doi.org/10.1016/j.renene.2021.03.117). Renewable Energy __173__, 57–75 (2021).
* S. Sterl, P. Donk, P. Willems, and W. Thiery. [_Turbines of the Caribbean: Decarbonising Suriname’s electricity mix through hydro-supported integration of wind power_](https://doi.org/10.1016/j.rser.2020.110352). Renewable and Sustainable Energy Reviews __134__ (2020) 110352.
* S. Sterl, I. Vanderkelen, C.J. Chawanda, D. Russo, R.J. Brecha, A. van Griensven, N.P.M. van Lipzig, and W. Thiery. [_Smart renewable electricity portfolios in West Africa_](https://doi.org/10.1038/s41893-020-0539-0). Nature Sustainability __3__, 710–719 (2020).