# -*- coding: utf-8 -*-
"""
Created on Thu Dec 10 14:34:31 2026

@author: adm_sesterl
"""

import os
import pickle
import runpy
import numpy as np
import pandas as pd

# [prompt] name of run
name_scenario = input('Enter run name (including date stamp: yyyymmdd_[name]): ')

# [load] control file
filename_parameters = 'control_file.xlsx'

# [load] parameters for plotting
parameters_path = pd.read_excel (filename_parameters, sheet_name = 'Paths', header = None)
parameters_path_list = np.array(parameters_path[0][0:].tolist())
parameters_path_values = np.array(parameters_path[1][0:].tolist())
path_inputs = parameters_path_values[np.where(parameters_path_list == 'path_inputs', True, False)][0].astype(str)
path_outputs = parameters_path_values[np.where(parameters_path_list == 'path_outputs', True, False)][0].astype(str)
parameters_plotting_single = pd.read_excel (filename_parameters, sheet_name = 'Plot power output (single HPP)', header = None)
parameters_plotting_multiple = pd.read_excel (filename_parameters, sheet_name = 'Plot power output (multi HPP)', header = None)
parameters_plotting_multiple_list = np.array(parameters_plotting_multiple[0][0:].tolist())
parameters_plotting_multiple_values = np.array(parameters_plotting_multiple)[0:,1:]

# [function] to re-load workspace
def load_workspace(folder):
    if not os.path.exists(folder):
      print(f"Folder '{folder}' does not exist.")
      return
      
    for filename in os.listdir(folder):
      if filename.endswith(".pkl"):
        # [recover] the original variable name
        var_name = os.path.splitext(filename)[0]
        filepath = os.path.join(folder, filename)
      
        try:
          with open(filepath, "rb") as f:
            globals()[var_name] = pickle.load(f)
        except (pickle.UnpicklingError, EOFError, AttributeError, ImportError):
          continue

    print('successfully loaded variables into workspace')

# [define] path to scenario to visualise
path_intermediate = path_outputs + '\\' + name_scenario + '\\intermediate'
path_results = path_outputs + '\\' + name_scenario

# [load] variables of that run
load_workspace(path_intermediate)

# [run] REVUB
os.chdir('1_REVUB_code')
run_C1 = input('Extract unit-level output: (y/n): ')
run_C2 = input('Extract system-level output: (y/n): ')

if run_C1.lower() == "y":
    code_path_C1 = os.getcwd() + '\\C_REVUB_plotting_individual.py'
    result_namespace = runpy.run_path(str(code_path_C1), init_globals = globals())
    globals().update(result_namespace)
    print('Unit-level results extracted')
if run_C1.lower() == "n":
    print('Skipping unit-level results')
    
if run_C2.lower() == "y":
    code_path_C2 = os.getcwd() + '\\C_REVUB_plotting_multiple.py'
    result_namespace = runpy.run_path(str(code_path_C2), init_globals = globals())
    globals().update(result_namespace)
    print('System-level results extracted')
if run_C2.lower() == "n":
    print('Skipping system-level results')
