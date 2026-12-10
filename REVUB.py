# -*- coding: utf-8 -*-
"""
Created on Thu Dec 10 11:15:23 2026

@author: ssterl
"""

import os
import runpy
import datetime
import numpy as np
import pandas as pd

# [prompt] name of run
run_name = input("Enter name of current run: ")
run_date = str(datetime.datetime.today()).split()[0].replace('-','')
run_identifier = run_date + '_' + run_name

print('')
print('Initialising run named ' + run_identifier + '...')

# [load] control file
filename_parameters = 'control_file.xlsx'

# [load] parameters for plotting
parameters_path = pd.read_excel (filename_parameters, sheet_name = 'Paths', header = None)
parameters_path_list = np.array(parameters_path[0][0:].tolist())
parameters_path_values = np.array(parameters_path[1][0:].tolist())
path_inputs = parameters_path_values[np.where(parameters_path_list == 'path_inputs', True, False)][0].astype(str)
path_outputs = parameters_path_values[np.where(parameters_path_list == 'path_outputs', True, False)][0].astype(str)
parameters_general = pd.read_excel (filename_parameters, sheet_name = 'General parameters', header = None)
parameters_hydropower = pd.read_excel (filename_parameters, sheet_name = 'Hydropower plant parameters', header = None)

# [run] REVUB
os.chdir('1_REVUB_code')
code_path_A = os.getcwd() + '\\A_REVUB_initialise.py'
result_namespace = runpy.run_path(str(code_path_A), init_globals = globals())
globals().update(result_namespace)



