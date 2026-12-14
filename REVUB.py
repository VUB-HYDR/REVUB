# -*- coding: utf-8 -*-
"""
Created on Thu Dec 10 11:15:23 2026

@author: ssterl
"""

##########################
##### REVUB executer #####
##########################

# 2019-present
# Author: Sebastian Sterl, Vrije Universiteit Brussel

import os
import runpy
import datetime
import pandas as pd
from openpyxl import load_workbook


# %% Prepare run setup

# [prompt] name of run
run_name = input('Enter name of current run: ')
run_date = str(datetime.datetime.today()).split()[0].replace('-','')
run_identifier = run_date + '_' + run_name

print('')
print('Initialising run named ' + run_identifier + '...')

# [load] control file
filename_parameters = 'control_file.xlsx'

# [load] parameters for simulation
parameters_path = pd.read_excel (filename_parameters, sheet_name = 'Paths', header = None)
parameters_general = pd.read_excel (filename_parameters, sheet_name = 'General parameters', header = None)
parameters_hydropower = pd.read_excel (filename_parameters, sheet_name = 'Hydropower plant parameters', header = None)

# [load] the original control file for later shelving
wb = load_workbook(filename_parameters)


# %% Execute run

# [run] REVUB
os.chdir('1_REVUB_code')
code_path_A = os.getcwd() + '\\A_REVUB_initialise.py'
result_namespace = runpy.run_path(str(code_path_A), init_globals = globals())
globals().update(result_namespace)

print('Finished run named ' + run_identifier)
