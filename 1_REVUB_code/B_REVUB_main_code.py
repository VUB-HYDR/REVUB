# -*- coding: utf-8 -*-
"""
Created on Thu Jan 16 12:12:57 2020

@author: ssterl
"""

###################################
######### REVUB core code #########
###################################

# 2019-present
# Author: Sebastian Sterl, Vrije Universiteit Brussel
# All equation, section &c. numbers refer to the REVUB manual.

import numpy as np
import warnings
import os
import pickle
import shutil
import types
from pathlib import Path
import time
time_start = time.time()


# %% REVUB.1) Preallocate variables for REVUB simulation


##### RESERVOIR INFLOW PARAMETERS #####


# [preallocate] Part of inflow that can be stored on annual timescales
Q_in_frac_hourly = np.full([int(np.max(positions)), len(simulation_years), HPP_number], np.nan)
Q_in_frac_store = np.full([int(np.max(positions)), len(simulation_years), HPP_number], np.nan)

# [preallocate] Part of inflow that must be released to prevent overflowing (this term is by definition zero for large HPPs)
Q_in_RoR_hourly = np.full([int(np.max(positions)), len(simulation_years), HPP_number], np.nan)
Q_in_RoR_store = np.full([int(np.max(positions)), len(simulation_years), HPP_number], np.nan)

# [preallocate] Parameter to save natural inflow before in-cascade manipulation
Q_in_nat_save = np.full([int(np.max(positions)), len(simulation_years), HPP_number], np.nan)

# [preallocate] monthly average inflow (m^3/s)
Q_in_nat_monthly = np.zeros(shape = (months_yr,len(simulation_years),HPP_number))

# [preallocate] HPP category
HPP_category = ['' for x in range(HPP_number)]


##### HPP OPERATIONAL PARAMETERS #####


# [preallocate] cascade parameters
HPP_index_cascade_upstream = np.full([HPP_number], np.nan)
HPP_index_cascade_downstream = np.full([HPP_number], np.nan)
cascade_bool = np.full([HPP_number], 0)
f_cascade_downstream = np.ones(shape = HPP_number)
force_cascade_inflow = np.zeros(shape = HPP_number)
force_cascade_outflow = np.zeros(shape = HPP_number)

# [preallocate] Parameters tau_fill (eq. S1), phi (eq. S6) and kappa (eq. S5) for each HPP
tau_fill = np.full([HPP_number], np.nan)
phi = np.full([HPP_number], np.nan)
kappa = np.full([HPP_number], np.nan)

# [preallocate] Option for STOR scenario
STOR_break = np.zeros(shape = HPP_number)


##### RESERVOIR OUTFLOW PARAMETERS #####


# [preallocate] Various outflow data arrays (m^3/s) for CONV scenario (Note 2, 3.1 and eq. S2)
Q_CONV_stable_hourly = np.full([int(np.max(positions)), len(simulation_years), HPP_number], np.nan)
Q_CONV_spill_hourly = np.full([int(np.max(positions)), len(simulation_years), HPP_number], np.nan)
Q_CONV_out_hourly = np.full([int(np.max(positions)), len(simulation_years), HPP_number], np.nan)

# [preallocate] Various outflow data arrays (m^3/s) for BAL scenario (Note 2, 3.2 and eq. S2)
Q_BAL_stable_hourly = np.full([int(np.max(positions)), len(simulation_years), HPP_number], np.nan)
Q_BAL_flexible_hourly = np.full([int(np.max(positions)), len(simulation_years), HPP_number], np.nan)
Q_BAL_spill_hourly = np.full([int(np.max(positions)), len(simulation_years), HPP_number], np.nan)
Q_BAL_out_hourly = np.full([int(np.max(positions)), len(simulation_years), HPP_number], np.nan)

# [preallocate] Potential flexible outflow from eq. S17
Q_BAL_pot_turb_flexible = np.full([int(np.max(positions)), len(simulation_years), HPP_number], np.nan)

# [preallocate] Various outflow data arrays (m^3/s) for optional STOR scenario
Q_STOR_stable_hourly = np.full([int(np.max(positions)), len(simulation_years), HPP_number], np.nan)
Q_STOR_flexible_hourly = np.full([int(np.max(positions)), len(simulation_years), HPP_number], np.nan)
Q_STOR_pump_hourly = np.full([int(np.max(positions)), len(simulation_years), HPP_number], np.nan)
Q_STOR_out_hourly = np.full([int(np.max(positions)), len(simulation_years), HPP_number], np.nan)
Q_STOR_spill_hourly_upper = np.full([int(np.max(positions)), len(simulation_years), HPP_number], np.nan)
Q_STOR_spill_hourly_lower = np.full([int(np.max(positions)), len(simulation_years), HPP_number], np.nan)

# [preallocate] Potential flexible outflow from eq. S17
Q_STOR_pot_turb_flexible = np.full([int(np.max(positions)), len(simulation_years), HPP_number], np.nan)

# [preallocate] Potential pumped flow from eq. S38
Q_STOR_pot_pump_hourly = np.full([int(np.max(positions)), len(simulation_years), HPP_number], np.nan)

# [preallocate] Monthly average outflow (m^3/s)
Q_CONV_out_monthly = np.zeros(shape = (months_yr, len(simulation_years), HPP_number))
Q_BAL_out_monthly = np.zeros(shape = (months_yr, len(simulation_years), HPP_number))
Q_STOR_out_monthly = np.zeros(shape = (months_yr, len(simulation_years), HPP_number))

# [preallocate] Outflow data (yearly mean) aggregated by year (m^3/s)
Q_BAL_out_yearly = np.zeros(shape = (len(simulation_years), HPP_number))
Q_STOR_out_yearly = np.zeros(shape = (len(simulation_years), HPP_number))


##### RESERVOIR VOLUME #####


# [preallocate] Reservoir volume data (in m^3)
V_CONV_hourly = np.full([int(np.max(positions)) + 1, len(simulation_years), HPP_number], np.nan)
V_BAL_hourly = np.full([int(np.max(positions)) + 1, len(simulation_years), HPP_number], np.nan)
V_STOR_hourly_upper = np.full([int(np.max(positions)) + 1, len(simulation_years), HPP_number], np.nan)
V_STOR_hourly_lower = np.full([int(np.max(positions)) + 1, len(simulation_years), HPP_number], np.nan)

# [preallocate] The same data as 1D-array (full time series from start to end, not ordered by year)
V_CONV_series_hourly = np.full([int(sum(hrs_byyear)), HPP_number], np.nan)
V_BAL_series_hourly = np.full([int(sum(hrs_byyear)), HPP_number], np.nan)
V_STOR_series_hourly_upper = np.full([int(sum(hrs_byyear)), HPP_number], np.nan)
V_STOR_series_hourly_lower = np.full([int(sum(hrs_byyear)), HPP_number], np.nan)


##### RESERVOIR LAKE AREA #####


# [preallocate] Lake surface area (in m^2)
A_CONV_hourly = np.full([int(np.max(positions)) + 1, len(simulation_years), HPP_number], np.nan)
A_BAL_hourly = np.full([int(np.max(positions)) + 1, len(simulation_years), HPP_number], np.nan)
A_STOR_hourly_upper = np.full([int(np.max(positions)) + 1, len(simulation_years), HPP_number], np.nan)

# [preallocate] The same data as 1D-array (full time series from start to end, not ordered by year)
A_CONV_series_hourly = np.full([int(sum(hrs_byyear)), HPP_number], np.nan)
A_BAL_series_hourly = np.full([int(sum(hrs_byyear)), HPP_number], np.nan)
A_STOR_series_hourly_upper = np.full([int(sum(hrs_byyear)), HPP_number], np.nan)


##### RESERVOIR WATER LEVEL / HYDRAULIC HEAD #####


# [preallocate] Hydraulic head from water level to turbine (in m)
h_CONV_hourly = np.full([int(np.max(positions)) + 1, len(simulation_years), HPP_number], np.nan)
h_BAL_hourly = np.full([int(np.max(positions)) + 1, len(simulation_years), HPP_number], np.nan)
h_STOR_hourly = np.full([int(np.max(positions)) + 1, len(simulation_years), HPP_number], np.nan)

# [preallocate] The same data as 1D-array (full time series from start to end, not ordered by year)
h_CONV_series_hourly = np.full([int(sum(hrs_byyear)), HPP_number], np.nan)
h_BAL_series_hourly = np.full([int(sum(hrs_byyear)), HPP_number], np.nan)
h_STOR_series_hourly = np.full([int(sum(hrs_byyear)), HPP_number], np.nan)


##### SOLAR AND WIND CAPACITY #####


# [preallocate] Yearly power generation by each MW of solar+wind capacity with solar-wind ratio
# given by c_solar: c_wind (needed to calculate multipliers, below)
E_SW_per_MW_BAL_yearly = np.zeros(shape = (len(simulation_years), HPP_number))
E_SW_per_MW_STOR_yearly = np.zeros(shape = (len(simulation_years), HPP_number))

# [preallocate] Capacity multiplier (MW; the product c_solar_relative*c_multiplier [see later]
# equals the factor c_solar in eq. S9; idem for wind)
c_multiplier_BAL = np.zeros(shape = (len(simulation_years), HPP_number))
c_multiplier_STOR = np.zeros(shape = (len(simulation_years), HPP_number))

# [preallocate] Optimal E_solar + E_wind identified when looping over a range of possible ELCC
# values to identify min(Psi) (eq. S21; in MWh/year)
E_SW_loop_BAL_opt = np.zeros(shape = HPP_number)
E_SW_loop_STOR_opt = np.zeros(shape = HPP_number)


##### POWER GENERATION PARAMETERS: HYDRO #####


# [preallocate] Hydropower generation in CONV scenario (in MW or MWh/h)
P_CONV_hydro_stable_hourly = np.full([int(np.max(positions)), len(simulation_years), HPP_number], np.nan)
P_CONV_hydro_RoR_hourly = np.full([int(np.max(positions)), len(simulation_years), HPP_number], np.nan)

# [preallocate] Hydropower generation in BAL scenario (in MW or MWh/h)
P_BAL_hydro_stable_hourly = np.full([int(np.max(positions)), len(simulation_years), HPP_number], np.nan)
P_BAL_hydro_flexible_hourly = np.full([int(np.max(positions)), len(simulation_years), HPP_number], np.nan)
P_BAL_hydro_RoR_hourly = np.full([int(np.max(positions)), len(simulation_years), HPP_number], np.nan)

# [preallocate] Hydropower generation/storage in optional STOR scenario (in MW or MWh/h)
P_STOR_hydro_stable_hourly = np.full([int(np.max(positions)), len(simulation_years), HPP_number], np.nan)
P_STOR_pump_hourly = np.full([int(np.max(positions)), len(simulation_years), HPP_number], np.nan)
P_STOR_hydro_flexible_hourly = np.full([int(np.max(positions)), len(simulation_years), HPP_number], np.nan)

# [preallocate] Maximum possible power output after accounting for ramp rate restrictions
# (in MW or MWh/h, see eq. S16, S37)
P_BAL_ramp_restr_hourly = np.full([int(np.max(positions)), len(simulation_years), HPP_number], np.nan)
P_STOR_ramp_restr_hourly = np.full([int(np.max(positions)), len(simulation_years), HPP_number], np.nan)
P_STOR_ramp_restr_pump_hourly = np.full([int(np.max(positions)), len(simulation_years), HPP_number], np.nan)

# [preallocate] Turbine utilization rate (fraction; see eq. S28)
k_turb_hourly_BAL = np.full([int(np.max(positions)), len(simulation_years), HPP_number], np.nan)
k_turb_hourly_STOR = np.full([int(np.max(positions)), len(simulation_years), HPP_number], np.nan)

# [preallocate] Monthly average of output energy variables for CONV (GWh/month)
E_hydro_CONV_stable_bymonth = np.zeros(shape = (months_yr,len(simulation_years),HPP_number))
E_hydro_CONV_RoR_bymonth = np.zeros(shape = (months_yr,len(simulation_years),HPP_number))
E_hydro_CONV_total_bymonth = np.zeros(shape = (months_yr,len(simulation_years),HPP_number))

# [preallocate] Monthly average of output energy variables for BAL (GWh/month)
E_hydro_BAL_stable_bymonth = np.zeros(shape = (months_yr,len(simulation_years),HPP_number))
E_hydro_BAL_flexible_bymonth = np.zeros(shape = (months_yr,len(simulation_years),HPP_number))
E_hydro_BAL_RoR_bymonth = np.zeros(shape = (months_yr,len(simulation_years),HPP_number))
E_hydro_BAL_total_bymonth = np.zeros(shape = (months_yr,len(simulation_years),HPP_number))

# [preallocate] Monthly average of output energy variables for STOR (GWh/month)
E_hydro_STOR_stable_bymonth = np.zeros(shape = (months_yr,len(simulation_years),HPP_number))
E_hydro_STOR_flexible_bymonth = np.zeros(shape = (months_yr,len(simulation_years),HPP_number))
E_hydro_STOR_pump_bymonth = np.zeros(shape = (months_yr,len(simulation_years),HPP_number))
E_hydro_STOR_total_bymonth = np.zeros(shape = (months_yr,len(simulation_years),HPP_number))

# [preallocate] Hydropower generation in CONV (MWh/year)
E_hydro_CONV_stable_yearly = np.zeros(shape = (len(simulation_years), HPP_number))
E_hydro_CONV_RoR_yearly = np.zeros(shape = (len(simulation_years), HPP_number))
E_hydro_CONV_yearly = np.zeros(shape = (len(simulation_years), HPP_number))

# [preallocate] Hydropower generation in BAL (MWh/year) (eq. S24, S33)
E_hydro_BAL_stable_yearly = np.zeros(shape = (len(simulation_years), HPP_number))
E_hydro_BAL_flexible_yearly = np.zeros(shape = (len(simulation_years), HPP_number))
E_hydro_BAL_nonRoR_yearly = np.zeros(shape = (len(simulation_years), HPP_number))
E_hydro_BAL_RoR_yearly = np.zeros(shape = (len(simulation_years), HPP_number))
E_hydro_BAL_yearly = np.zeros(shape = (len(simulation_years), HPP_number))

# [preallocate] Hydropower generation in STOR (MWh/year) (eq. S24, S33)
E_hydro_STOR_stable_yearly = np.zeros(shape = (len(simulation_years), HPP_number))
E_hydro_STOR_flexible_yearly = np.zeros(shape = (len(simulation_years), HPP_number))
E_hydro_STOR_yearly = np.zeros(shape = (len(simulation_years), HPP_number))
E_hydro_STOR_pump_yearly = np.zeros(shape = (len(simulation_years), HPP_number))

# [preallocate] Monthly average hydraulic head as proxy for water level (m)
h_CONV_bymonth = np.zeros(shape = (months_yr,len(simulation_years),HPP_number))
h_BAL_bymonth = np.zeros(shape = (months_yr,len(simulation_years),HPP_number))
h_STOR_bymonth = np.zeros(shape = (months_yr,len(simulation_years),HPP_number))

# [preallocate] Monthly average volume (m^3)
V_BAL_bymonth = np.zeros(shape = (months_yr,len(simulation_years),HPP_number))
V_STOR_bymonth_upper = np.zeros(shape = (months_yr,len(simulation_years),HPP_number))

# [preallocate] Binary variable [0 or 1] determining whether hydropower plant is operating (1)
# or shut off in case of extreme drought (0) (see Note 3.1)
hydro_CONV_curtailment_factor_hourly = np.full([int(np.max(positions)), len(simulation_years), HPP_number], np.nan)
hydro_BAL_curtailment_factor_hourly = np.full([int(np.max(positions)), len(simulation_years), HPP_number], np.nan)
hydro_STOR_curtailment_factor_hourly = np.full([int(np.max(positions)), len(simulation_years), HPP_number], np.nan)

# [preallocate] Binary variable indicating hydropower curtailment in given month
hydro_BAL_curtailment_factor_monthly = np.zeros(shape = (months_yr,len(simulation_years),HPP_number))
hydro_STOR_curtailment_factor_monthly = np.zeros(shape = (months_yr,len(simulation_years),HPP_number))

# [preallocate] Yearly average capacity factor of HPP turbines (%)
CF_hydro_CONV_yearly = np.full([len(simulation_years), HPP_number], np.nan)
CF_hydro_BAL_yearly = np.full([len(simulation_years), HPP_number], np.nan)
CF_hydro_STOR_yearly = np.full([len(simulation_years), HPP_number], np.nan)

# [preallocate] Hourly capacity factor for BAL and STOR scenario (%)
CF_hydro_BAL_hourly = np.full([int(np.max(positions)), len(simulation_years), HPP_number], np.nan)
CF_hydro_STOR_hourly = np.full([int(np.max(positions)), len(simulation_years), HPP_number], np.nan)

# [preallocate] Array to determine operational regime (whether hydropower flexibility maxed out or not, &c.)
cat_maxed_out_BAL = np.full([int(np.max(positions)), len(simulation_years), HPP_number], np.nan)
cat_maxed_out_BAL_monthly = np.zeros(shape = (months_yr,len(simulation_years),HPP_number))
cat_maxed_out_STOR = np.full([int(np.max(positions)), len(simulation_years), HPP_number], np.nan)
cat_maxed_out_STOR_monthly = np.zeros(shape = (months_yr,len(simulation_years),HPP_number))  


##### POWER GENERATION PARAMETERS: SOLAR & WIND #####


# [preallocate] Power generation from solar and wind power (MW or MWh/h)
P_BAL_solar_hourly = np.full([int(np.max(positions)), len(simulation_years), HPP_number], np.nan)
P_BAL_wind_hourly = np.full([int(np.max(positions)), len(simulation_years), HPP_number], np.nan)
P_STOR_solar_hourly = np.full([int(np.max(positions)), len(simulation_years), HPP_number], np.nan)
P_STOR_wind_hourly = np.full([int(np.max(positions)), len(simulation_years), HPP_number], np.nan)

# [preallocate] Monthly average of output energy variables (GWh/month)
E_solar_BAL_bymonth = np.zeros(shape = (months_yr,len(simulation_years),HPP_number))
E_wind_BAL_bymonth = np.zeros(shape = (months_yr,len(simulation_years),HPP_number))
E_solar_STOR_bymonth = np.zeros(shape = (months_yr,len(simulation_years),HPP_number))
E_wind_STOR_bymonth = np.zeros(shape = (months_yr,len(simulation_years),HPP_number))

# [preallocate] Solar and wind power generation (MWh/year) (eq. S25)
E_solar_BAL_yearly = np.zeros(shape = (len(simulation_years), HPP_number))
E_wind_BAL_yearly = np.zeros(shape = (len(simulation_years), HPP_number))
E_solar_STOR_yearly = np.zeros(shape = (len(simulation_years), HPP_number))
E_wind_STOR_yearly = np.zeros(shape = (len(simulation_years), HPP_number))


##### POWER GENERATION PARAMETERS: HYDRO-SOLAR-WIND #####


# [preallocate] Load difference (eq. S9; in MW or MWh/h)
P_BAL_difference_hourly = np.full([int(np.max(positions)), len(simulation_years), HPP_number], np.nan)
P_STOR_difference_hourly = np.full([int(np.max(positions)), len(simulation_years), HPP_number], np.nan)

# [preallocate] P_inflexible (stable hydro + solar + wind in eq. S9; in MW or MWh/h)
P_BAL_inflexible_hourly = np.full([int(np.max(positions)), len(simulation_years), HPP_number], np.nan)
P_STOR_inflexible_hourly = np.full([int(np.max(positions)), len(simulation_years), HPP_number], np.nan)

# [preallocate] RLDC = Residual Load Duration Curve; sorted array of L_followed - 
# (P_stable + P_flexible + P_solar + P_wind (- P_pump)) (in MW or MWh/h)
L_res_BAL_hourly = np.full([int(np.max(positions)), len(simulation_years), HPP_number], np.nan)
L_res_STOR_hourly = np.full([int(np.max(positions)), len(simulation_years), HPP_number], np.nan)


##### LOAD PROFILE DATA #####


# [preallocate] Load curve L(t) from eq. S9 (MW or MWh/h)
L_BAL_hourly = np.full([int(np.max(positions)), len(simulation_years), HPP_number], np.nan)
L_STOR_hourly = np.full([int(np.max(positions)), len(simulation_years), HPP_number], np.nan)

# [preallocate] monthly average of load curve (MW or MWh/h)
L_norm_bymonth = np.zeros(shape = (months_yr,len(simulation_years),HPP_number))


##### IDENTIFYING THE ACHIEVED ELCC UNDER OPTIMAL HSW COMBINATION #####


# [preallocate] ELCC (Effective Load Carrying Capability = optimal series L(t) in eq. S10; in MW or MWh/h)
L_followed_BAL_hourly = np.full([int(np.max(positions)), len(simulation_years), HPP_number], np.nan)
L_followed_STOR_hourly = np.full([int(np.max(positions)), len(simulation_years), HPP_number], np.nan)

# [preallocate] Range of ELCCs from which to identify the actual one post-simulation
# (MWh/year). Accuracy is given by the parameter N_ELCC (amount of discrete values).
P_followed_BAL_range = np.zeros(shape = (len(simulation_years), N_ELCC, HPP_number))
P_followed_STOR_range = np.zeros(shape = (len(simulation_years), N_ELCC, HPP_number))

# [preallocate] Index of achieved ELCC in the above range
P_followed_BAL_index = np.zeros(shape = (len(simulation_years), HPP_number))
P_followed_STOR_index = np.zeros(shape = (len(simulation_years), HPP_number))

# [preallocate] Monthly ELCC (MWh/h)
ELCC_BAL_bymonth = np.zeros(shape = (months_yr,len(simulation_years),HPP_number))
ELCC_STOR_bymonth = np.zeros(shape = (months_yr,len(simulation_years),HPP_number))

# [preallocate] Yearly ELCC (MWh/year)
ELCC_BAL_yearly = np.zeros(shape = (len(simulation_years), HPP_number))
ELCC_STOR_yearly = np.zeros(shape = (len(simulation_years), HPP_number))

# [preallocate] Fraction of ELCC unmet by HSW operation. note: as long as the parameter
# 'LOEE_allowed' is set to zero, these arrays will be zero.
# If LOEE_allowed > 0, these arrays will indicate how the allowed unmet fraction of the ELCC
# is distributed over different months.
L_unmet_BAL_frac_bymonth = np.zeros(shape = (months_yr, len(simulation_years), HPP_number))
L_unmet_STOR_frac_bymonth = np.zeros(shape = (months_yr, len(simulation_years), HPP_number))


##### MISCELLANEOUS PARAMETERS #####


# [precallocate] Failure rate (fraction of time) of operation in case of prolonged dry periods
fraction_outage_CONV = np.zeros(shape = HPP_number)
fraction_outage_BAL = np.zeros(shape = HPP_number)
fraction_outage_STOR = np.zeros(shape = HPP_number)

# [precallocate] Overflow rate (fraction of flow) of operation in case of prolonged dry periods
fraction_overflow_CONV = np.zeros(shape = HPP_number)
fraction_overflow_BAL = np.zeros(shape = HPP_number)
fraction_overflow_STOR = np.zeros(shape = HPP_number)

# [preallocate] Mask for non-operational years that are nevertheless chosen as part of calibration period
mask_operation = np.full([int(np.max(positions)), len(simulation_years), HPP_number], np.nan)


##### OPTIMISATION PARAMETERS #####


# [preallocate] optimisation parameters
f_opt_BAL = np.full(HPP_number,np.nan)
f_opt_STOR = np.full(HPP_number,np.nan)


##### FUNCTIONS #####


# [function] to calculate flowrate-dependent efficiency
def turbine_efficiency(Q, flowrate_curve, eta_curve, Nturb, Qmax, minload):
    
    # [remove] NaNs from loaded curve
    flowrate_curve = flowrate_curve[~np.isnan(flowrate_curve)]
    eta_curve = eta_curve[~np.isnan(eta_curve)]
    
    # [check] if efficiency curve not specified, default to unity
    if len(eta_curve) == 0 or len(flowrate_curve) == 0:
        eta_inst = 1
    
    else:
        
        # [check] if input is not nan
        if np.isnan(Q):
            eta_inst = 0
        
        # [calculate] optimal distribution of flow over turbines to maximise efficient operation
        if ~np.isnan(Q):
                
            # [determine] highest turbine flowrate that achieves maximum efficiency (BEP = best efficiency point)
            flowrate_bep = flowrate_curve[np.where(eta_curve == np.max(eta_curve))[0][-1]]
            
            # [determine] corresponding efficiency
            eta_bep = eta_curve[np.where(eta_curve == np.max(eta_curve))[0][-1]]
            
            # [convert] BEP flowrate to equivalent total flow (m^3/s), i.e. the flow allowing all turbines to run at BEP
            Q_tot_bep = flowrate_bep*Qmax
            
            # [calculate] corresponding optimal flow rate per turbine
            Q_turb_bep = Q_tot_bep / Nturb
            
            # [calculate] relative flowrate across active turbines, assuming maximum number is to be run at BEP
            fr_turb_act = Q/Q_turb_bep
            
            # [check] if overall flow rate larger than overall turbine capacity
            if fr_turb_act >= Nturb:
                
                # [distribute] the "excess" (beyond BEP) flow rate equally across turbines
                fr_dist = fr_turb_act/Nturb - 1
                
                # [calculate] the resulting flow rate applied to all turbines
                fr_turb_all = flowrate_bep + fr_dist
                
                # [find] efficiency of all turbines at redistributed flow rate
                eta_inst = np.mean(eta_curve[np.where(abs(fr_turb_all - flowrate_curve) == np.min(abs(fr_turb_all - flowrate_curve)))[0]])
            
            
            # [check] if overall flow rate lower than overall turbine capacity
            if fr_turb_act < Nturb and fr_turb_act > 0:
                    
                # [determine] corresponding number of turbines running
                N_turb_act = np.ceil(fr_turb_act)
                
                # [determine] corresponding number of turbines running at BEP
                N_turb_bep = np.floor(fr_turb_act)
                
                # [determine] corresponding "rest" turbine flowrate of the final turbine not running at BEP
                fr_turb_rest = fr_turb_act - N_turb_bep
                
                # [check] that the "rest" flowrate is higher than the minimum turbine flowrate
                while fr_turb_rest < minload:
                        
                    # [check] if there is still space for redistribution of turbine load
                    if N_turb_bep - 1 >= 0:
                            
                        # [withdraw] one turbine from those running at BEP
                        N_turb_bep = N_turb_bep - 1
                        
                        # [calculate] the new remaining flow rate divided by the number of "rest" turbines
                        fr_turb_rest = (fr_turb_act - N_turb_bep)/(N_turb_act - N_turb_bep)
                    
                    # [check] if there is no space for redistribution of turbine load
                    if N_turb_bep - 1 < 0:
                        
                        break
                
                # [find] efficiency of "rest" turbines at redistributed flow rate
                eta_rest = np.mean(eta_curve[np.where(abs(fr_turb_rest - flowrate_curve) == np.min(abs(fr_turb_rest - flowrate_curve)))[0]])
                
                # [calculate] weighted average efficiency of turbines running at BEP and "rest" turbines, based on input efficiency curve
                eta_inst = (N_turb_bep*eta_bep + (N_turb_act - N_turb_bep)*eta_rest)/N_turb_act
            
            # [check] whether no turbines are active
            if fr_turb_act == 0:
                
                # [declare] efficiency to be unity in case of no-flow to avoid zero division
                eta_inst = 1
        
    return eta_inst


# [write] vectorised version of the efficiency function
turbine_efficiency_vectorised = np.vectorize(turbine_efficiency, excluded = [1, 2, 3, 4, 5])


# [function] to delay hydrograph for downstream plants according to Tatum method
def delay_hydrograph(array):
    
    # [determine] output array length
    no_hours = np.size(array, axis = 0)
    no_years = np.size(array, axis = 1)
    
    # [preallocate]
    array_delayed = np.full([no_hours, no_years], np.nan)
    
    # [loop] over hours and years
    for n in range(no_hours):
        for y in range(no_years):
            
            # [take] 2-hour moving average within one year-column
            if n > 0:
                array_delayed[n,y] = (array[n,y] + array[n-1,y])/2
            
            # [take] 2-hour moving average across two year-columns
            if n == 0 and y > 0:
                
                # [keep] NaNs as NaNs
                if np.isnan(array[n,y]):
                    continue
                # [calculate] moving average across first from column Y & last from column Y-1
                else:
                    last_valid = array[~np.isnan(array[:,y-1]), y-1][-1]
                    array_delayed[n,y] = (array[n,y] + last_valid)/2
                    
            # [set] first hour not delayed (artificially)
            if n == 0 and y == 0:
                array_delayed[n,y] = array[n,y]
           
    return array_delayed


# [function] to save workspace
def save_workspace(folder):
    
    # [clear] old backup
    if os.path.exists(folder):
      shutil.rmtree(folder)
    os.makedirs(folder)
    
    ignored = {"In", "Out", "get_ipython", "exit", "quit", "open", "folder"}
    
    for name, val in globals().copy().items():
      if (
          not name.startswith('_')
          and not name.startswith('temp')
          and not name.startswith('targets')
          and not isinstance(val, (types.ModuleType, types.FunctionType, type))
          and name not in ignored
      ):
        try:
          with open(os.path.join(folder, f"{name}.pkl"), "wb") as f:
            pickle.dump(val, f)
        except (pickle.PicklingError, TypeError, AttributeError):
          continue


# %% REVUB.2) Classify HPPs


# [loop] to classify all HPPs
for HPP in range(HPP_number):
    
    # [check] if cascade calculation including upstream reservoir needed
    if HPP_cascade_upstream[HPP] != 'nan':
        
        # [define] clean boolean for cascade calculation with upstream reservoir
        cascade_bool[HPP] = 1
        
        # [find] index of HPP upstream in cascade
        try:
            HPP_index_cascade_upstream[HPP] = int(np.where(HPP_name == HPP_cascade_upstream[HPP])[0][0])
        except IndexError:
            print('> Error: The upstream cascade plant allocated to ' + HPP_name[HPP] + ' does not exist; check if you defined a plant called ' + HPP_cascade_upstream[HPP])
            raise SystemExit
        try:
            HPP_index_cascade_downstream[HPP] = int(np.where(HPP_name == HPP_cascade_downstream[HPP])[0][0])
        except IndexError:
            print('> Error: The downstream cascade plant allocated to ' + HPP_name[HPP] + ' does not exist; check if you defined a plant called ' + HPP_cascade_downstream[HPP])
            raise SystemExit
        HPP_upstream = int(HPP_index_cascade_upstream[HPP])
        
        # [calculate] fractions representing downstream and upstream storage volume in cascade
        if np.isnan(f_cascade_upstream[HPP]):
            f_cascade_downstream[HPP] = V_max[HPP]/(V_max[HPP] + V_max[HPP_upstream])
            f_cascade_upstream[HPP] = V_max[HPP_upstream]/(V_max[HPP] + V_max[HPP_upstream])
        else:
            f_cascade_downstream[HPP] = 1 - f_cascade_upstream[HPP]
        
        if (year_calibration_start[HPP_upstream] != year_calibration_start[HPP] and (~np.isnan(year_calibration_start[HPP_upstream]) or ~np.isnan(year_calibration_start[HPP]))) or (year_calibration_end[HPP_upstream] != year_calibration_end[HPP] and (~np.isnan(year_calibration_end[HPP_upstream]) or ~np.isnan(year_calibration_end[HPP]))):
            print('> Error: calibration period between reservoirs in same cascade should match')
            raise SystemExit
        
        # [calculate] effective total volume and surface area of cascade reservoirs
        V_max_cumul[HPP] = V_max[HPP] + V_max[HPP_upstream]
        A_max_cumul[HPP] = A_max[HPP] + A_max[HPP_upstream]
        f_stop_cumul[HPP] = np.max([f_stop[HPP], f_stop[HPP_upstream]])
        f_restart_cumul[HPP] = np.max([f_restart[HPP], f_restart[HPP_upstream]])
    
    # [check] if cascade calculation using results from earlier downstream reservoir operation needed
    if HPP_active[HPP] == -1 and HPP_active_save[HPP] == 1:
        if np.size(np.where(HPP_cascade_upstream == HPP_name[HPP])) > 1:
            print('> Unclear instructions: which plant is downstream of', HPP_name[HPP], '?')
        force_cascade_outflow[HPP] = 1
        HPP_downstream = int(np.where(HPP_cascade_upstream == HPP_name[HPP])[0].item())
        # [adapt] f_reg parameter to cascade case
        f_reg[HPP] = f_cascade_upstream[HPP_downstream]*f_reg[HPP_downstream]*np.nanmean(Q_in_nat_hourly[:,:,HPP_downstream])/np.nanmean(Q_in_nat_hourly[:,:,HPP])
    
    # [check] if cascade calculation using results from upstream reservoir outflow needed
    if HPP_active[HPP] == -2 and HPP_active_save[HPP] == 1:
        if np.size(np.where(HPP_cascade_downstream == HPP_name[HPP])) > 1:
            print('> Unclear instructions: which plant is upstream of', HPP_name[HPP], '?')
        force_cascade_inflow[HPP] = 1
    
    # [verify] that calibration year period makes sense
    if np.isnan(year_calibration_start[HPP]):
        year_calibration_start[HPP] = year_start
    if np.isnan(year_calibration_end[HPP]):
        year_calibration_end[HPP] = year_end
    if year_calibration_start[HPP] < year_start:
        print('> Error: {year_calibration_start} cannot be lower than {year_start}, check {year_start} and {years_skip} in control file')
        raise SystemExit
    if year_calibration_end[HPP] > year_end:
        print('> Error: {year_calibration_end} cannot be higher than {year_end}')
        raise SystemExit
    if year_calibration_end[HPP] < year_calibration_start[HPP]:
        print('> Error: {year_calibration_end} must be a later year than {year_calibration_start}')
        raise SystemExit
    
    # [calculate] if needed, default f_reg (eq. S29, S30 - solution for f_reg of t_fill,frac = 1 in eq. S29)
    if np.isnan(f_reg[HPP]):
        f_reg[HPP] = (V_max_cumul[HPP]/(min(np.sum(days_year,0))*hrs_day*secs_hr*T_fill_thres))/np.nanmean(Q_in_nat_hourly[:, year_calibration_start[HPP] - year_start : year_calibration_end[HPP] - year_start + 1, HPP])
    
    # [calculate] if needed, default d_min based on user-provided minimum turbine loading
    if np.isnan(d_min[HPP]):
        if f_reg[HPP] > 0:
            d_min[HPP] = np.max([0,np.min([1,(min_load_turbine[HPP]*Q_max_turb[HPP]/int(no_turbines[HPP]) - (1 - f_reg[HPP])*np.nanmin(Q_in_nat_hourly[:,:,HPP]))/(np.nanmean(Q_in_nat_hourly[:, year_calibration_start[HPP] - year_start : year_calibration_end[HPP] - year_start + 1, HPP])*f_reg[HPP])])])
        else:
            d_min[HPP] = 0
            
    # [warning] if d_min is larger than unity, the plant is not suitable to provide flexibility services
    if d_min[HPP] == 1:
        print('> Warning: minimum required load for', HPP_name[HPP], 'leaves no room for flexibility')
    
    # [calculate] Determine dam category (whether deemed to have more or less than a year of storage) based on f_reg (Note 4)
    # Here 'large' HPPs are designated by 'A', 'small' HPPs by 'B'
    
    if f_reg[HPP] < 1 and f_reg[HPP] > 0:
        # [define] as small HPP
        HPP_category[HPP] = 'B'
        # [calculate] flexibly usable inflow for small HPPs (eq. S30)
        Q_in_frac_hourly[:,:,HPP] = f_reg[HPP]*Q_in_nat_hourly[:,:,HPP]
    elif f_reg[HPP] > 0:
        # [define] as large HPP
        HPP_category[HPP] = 'A'
        # [calculate] all flow can be used flexibly for large HPPs
        Q_in_frac_hourly[:,:,HPP] = Q_in_nat_hourly[:,:,HPP]
    elif f_reg[HPP] == 0 or (force_cascade_inflow[HPP] == 1 and np.isnan(f_reg[HPP])):
        HPP_category[HPP] = 'RoR'
        # [calculate] all flow is RoR for run-of-river plants
        Q_in_frac_hourly[:,:,HPP] = 0*Q_in_nat_hourly[:,:,HPP]
    elif np.isnan(f_reg[HPP]):
        print('> Error: no inflow time series defined')
        raise SystemExit
    
    # [verify] that operation year period makes sense
    if np.isnan(year_operation_start[HPP]) or year_operation_start[HPP] < year_start:
        year_operation_start[HPP] = year_start
    if np.isnan(year_operation_end[HPP]) or year_operation_end[HPP] > year_end:
        year_operation_end[HPP] = year_end
    if year_operation_end[HPP] <= year_operation_start[HPP]:
        print('> Error: {year_operation_end} must be later than {year_operation_start}')
        raise SystemExit
        
    # [calculate] the component Q_RoR for HPPs deemed to have less-than-a-year storage (Note 4)
    Q_in_RoR_hourly[:,:,HPP] = Q_in_nat_hourly[:,:,HPP] - Q_in_frac_hourly[:,:,HPP]
    
    ##### SPECIFY OUTFLOW CURVE (CONV) #####
    
    if HPP_category[HPP] != 'RoR':
        
        # [calculate] tau_fill (eq. S1) for each HPP
        tau_fill[HPP] = (np.nanmean(Q_in_frac_hourly[:, year_calibration_start[HPP] - year_start : year_calibration_end[HPP] - year_start + 1, HPP] * (min(np.sum(days_year,0))*hrs_day*secs_hr)/V_max_cumul[HPP]))**(-1)
        
        # [calculate] phi (eq. S6) for each HPP
        phi[HPP] = alpha[HPP]*np.sqrt(tau_fill[HPP])
        
        # [calculate] kappa (eq. S5) for each HPP
        kappa[HPP] = 1/(f_opt[HPP]**phi[HPP])*((np.exp(1))**(1 - d_min[HPP]) - 1)
    
    # [initialise] store Q_in_frac_hourly and Q_in_RoR_hourly; these may change during the simulations
    # but need to be reinitialised for every iteration step (e.g. every new c_solar, c_wind in eq. S9)
    Q_in_frac_store[:,:,HPP] = Q_in_frac_hourly[:,:,HPP]
    Q_in_RoR_store[:,:,HPP] = Q_in_RoR_hourly[:,:,HPP]
    

# %% REVUB.3) Check for availability of results

# [find] all subfolders in results dump
dir_names = [f.name for f in os.scandir(path_outputs) if f.is_dir()]

# [set] intermediate output folder
export_path = path_outputs + '\\' + run_identifier + '\\' + 'intermediate'

# [preallocate] flag on scenario uniqueness per hydropower plant
unique_flag = np.zeros(shape = HPP_number)

# [set] targets
targets_CONV = [
    ('Q_in_frac_hourly.pkl', Q_in_frac_hourly),
    ('Q_in_frac_store.pkl', Q_in_frac_store),
    ('Q_in_RoR_hourly.pkl', Q_in_RoR_hourly),
    ('Q_in_RoR_store.pkl', Q_in_RoR_store),
    ('STOR_break.pkl', STOR_break),
    ('Q_CONV_stable_hourly.pkl', Q_CONV_stable_hourly),
    ('Q_CONV_spill_hourly.pkl', Q_CONV_spill_hourly),
    ('Q_CONV_out_hourly.pkl', Q_CONV_out_hourly),
    ('V_CONV_hourly.pkl', V_CONV_hourly),
    ('V_CONV_series_hourly.pkl', V_CONV_series_hourly),
    ('A_CONV_hourly.pkl', A_CONV_hourly),
    ('A_CONV_series_hourly.pkl', A_CONV_series_hourly),
    ('h_CONV_hourly.pkl', h_CONV_hourly),
    ('h_CONV_series_hourly.pkl', h_CONV_series_hourly),
    ('P_CONV_hydro_stable_hourly.pkl', P_CONV_hydro_stable_hourly),
    ('P_CONV_hydro_RoR_hourly.pkl', P_CONV_hydro_RoR_hourly),
    ('hydro_CONV_curtailment_factor_hourly.pkl', hydro_CONV_curtailment_factor_hourly),
    ('fraction_outage_CONV.pkl', fraction_outage_CONV),
    ('fraction_overflow_CONV.pkl', fraction_overflow_CONV),
    ('mask_operation.pkl', mask_operation),
]

targets_BAL = [
    ('Q_BAL_stable_hourly.pkl', Q_BAL_stable_hourly),
    ('Q_BAL_flexible_hourly.pkl', Q_BAL_flexible_hourly),
    ('Q_BAL_spill_hourly.pkl', Q_BAL_spill_hourly),
    ('Q_BAL_out_hourly.pkl', Q_BAL_out_hourly),
    ('V_BAL_hourly.pkl', V_BAL_hourly),
    ('V_BAL_series_hourly.pkl', V_BAL_series_hourly),
    ('A_BAL_hourly.pkl', A_BAL_hourly),
    ('A_BAL_series_hourly.pkl', A_BAL_series_hourly),
    ('h_BAL_hourly.pkl', h_BAL_hourly),
    ('h_BAL_series_hourly.pkl', h_BAL_series_hourly),
    ('c_multiplier_BAL.pkl', c_multiplier_BAL),
    ('P_BAL_hydro_stable_hourly.pkl', P_BAL_hydro_stable_hourly),
    ('P_BAL_hydro_flexible_hourly.pkl', P_BAL_hydro_flexible_hourly),
    ('P_BAL_hydro_RoR_hourly.pkl', P_BAL_hydro_RoR_hourly),
    ('P_BAL_ramp_restr_hourly.pkl', P_BAL_ramp_restr_hourly),
    ('k_turb_hourly_BAL.pkl', k_turb_hourly_BAL),
    ('hydro_BAL_curtailment_factor_hourly.pkl', hydro_BAL_curtailment_factor_hourly),
    ('P_BAL_solar_hourly.pkl', P_BAL_solar_hourly),
    ('P_BAL_wind_hourly.pkl', P_BAL_wind_hourly),
    ('P_BAL_difference_hourly.pkl', P_BAL_difference_hourly),
    ('P_BAL_inflexible_hourly.pkl', P_BAL_inflexible_hourly),
    ('L_res_BAL_hourly.pkl', L_res_BAL_hourly),
    ('L_BAL_hourly.pkl', L_BAL_hourly),
    ('L_followed_BAL_hourly.pkl', L_followed_BAL_hourly),
    ('P_followed_BAL_range.pkl', P_followed_BAL_range),
    ('L_unmet_BAL_frac_bymonth.pkl', L_unmet_BAL_frac_bymonth),
    ('fraction_outage_BAL.pkl', fraction_outage_BAL),
    ('fraction_overflow_BAL.pkl', fraction_overflow_BAL),
    ('f_opt_BAL.pkl', f_opt_BAL),
]

targets_STOR = [
    ('Q_STOR_stable_hourly.pkl', Q_STOR_stable_hourly),
    ('Q_STOR_flexible_hourly.pkl', Q_STOR_flexible_hourly),
    ('Q_STOR_pump_hourly.pkl', Q_STOR_pump_hourly),
    ('Q_STOR_out_hourly.pkl', Q_STOR_out_hourly),
    ('Q_STOR_spill_hourly_upper.pkl', Q_STOR_spill_hourly_upper),
    ('Q_STOR_spill_hourly_lower.pkl', Q_STOR_spill_hourly_lower),
    ('Q_STOR_pot_pump_hourly.pkl', Q_STOR_pot_pump_hourly),
    ('V_STOR_hourly_upper.pkl', V_STOR_hourly_upper),
    ('V_STOR_hourly_lower.pkl', V_STOR_hourly_lower),
    ('V_STOR_series_hourly_upper.pkl', V_STOR_series_hourly_upper),
    ('V_STOR_series_hourly_lower.pkl', V_STOR_series_hourly_lower),
    ('A_STOR_hourly_upper.pkl', A_STOR_hourly_upper),
    ('A_STOR_series_hourly_upper.pkl', A_STOR_series_hourly_upper),
    ('h_STOR_hourly.pkl', h_STOR_hourly),
    ('h_STOR_series_hourly.pkl', h_STOR_series_hourly),
    ('c_multiplier_STOR.pkl', c_multiplier_STOR),
    ('P_STOR_hydro_stable_hourly.pkl', P_STOR_hydro_stable_hourly),
    ('P_STOR_pump_hourly.pkl', P_STOR_pump_hourly),
    ('P_STOR_hydro_flexible_hourly.pkl', P_STOR_hydro_flexible_hourly),
    ('P_STOR_ramp_restr_hourly.pkl', P_STOR_ramp_restr_hourly),
    ('P_STOR_ramp_restr_pump_hourly.pkl', P_STOR_ramp_restr_pump_hourly),
    ('k_turb_hourly_STOR.pkl', k_turb_hourly_BAL),
    ('hydro_STOR_curtailment_factor_hourly.pkl', hydro_STOR_curtailment_factor_hourly),
    ('CF_hydro_STOR_hourly.pkl', CF_hydro_STOR_hourly),
    ('P_STOR_solar_hourly.pkl', P_STOR_solar_hourly),
    ('P_STOR_wind_hourly.pkl', P_STOR_wind_hourly),
    ('P_STOR_difference_hourly.pkl', P_STOR_difference_hourly),
    ('P_STOR_inflexible_hourly.pkl', P_STOR_inflexible_hourly),
    ('L_res_STOR_hourly.pkl', L_res_STOR_hourly),
    ('L_STOR_hourly.pkl', L_STOR_hourly),
    ('L_followed_STOR_hourly.pkl', L_followed_STOR_hourly),
    ('P_followed_STOR_range.pkl', P_followed_STOR_range),
    ('L_unmet_STOR_frac_bymonth.pkl', L_unmet_STOR_frac_bymonth),
    ('fraction_outage_STOR.pkl', fraction_outage_STOR),
    ('fraction_overflow_STOR.pkl', fraction_overflow_STOR),
    ('f_opt_STOR.pkl', f_opt_STOR),
]

# [define] parameters and series whose names to search and check
parameters_to_check = [word for word in parameters_hydropower_list if '_' in word]
settings_to_check = [word for word in parameters_general_list if '_' in word]
series_to_check = [
    'HPP_name', 
    'Q_in_nat_hourly', 
    'Q_in_nat_lateral_hourly',
    'precipitation_flux_hourly', 
    'evaporation_flux_hourly', 
    'Q_out_stable_env_irr_hourly',
    'CF_solar_hourly', 
    'CF_wind_hourly', 
    'L_norm'
    ]
curves_to_check = [
    'calibrate_volume',
    'calibrate_area', 
    'calibrate_head',
    'calibrate_flowrate', 
    'calibrate_efficiency'
    ]
other_to_check = ['HPP_active_save']
variables_to_check = parameters_to_check + settings_to_check + series_to_check + curves_to_check + other_to_check

# [preallocate] boolean
true_parameters = np.full([len(variables_to_check), HPP_number], False)

# [loop] over all hydropower plants
for HPP in range(HPP_number):
    
    if HPP_active_save[HPP] == 1:
    
        # [loop] over all identified directories
        for d in range(len(dir_names)):
            
            # [go] to each directory in turn
            os.chdir(path_outputs + '\\' + dir_names[d] + '\\' + 'intermediate')
            
            # [loop] over all parameters that matter - repeat and produce different true_parameters
            for p in range(len(variables_to_check)):
                
                # [set] name of saved variables to search for
                params = variables_to_check[p]
                temp_file_name = params + '.pkl'
                file_path = Path(temp_file_name)
                
                if file_path.is_file() and file_path.name in [p.name for p in file_path.parent.iterdir()]:
                    try:
                        with open(temp_file_name, 'rb') as file:
                            
                            # [define] the arrays to compare
                            loaded_data = pickle.load(file)
                            
                            # [find] corresponding hydropower plant in saved data
                            if params == 'HPP_name':
                                temp_HPP_name = loaded_data
                                
                            # [skip] this directory if it does not contain our hydropower plant
                            if np.size(np.where([HPP_name[HPP] == temp_HPP_name])) == 0:
                                break
                            
                            # [load] names of relevant hydropower plant (including cascade neighbours) once
                            if params == 'HPP_name':
                                
                                # [load] its relative location (column) in that data
                                temp_HPP_loaded = np.where([HPP_name[HPP] == temp_HPP_name])[1][0]
                                
                                # [check] additionally for upstream cascade plants
                                if HPP_cascade_upstream[HPP] != 'nan':
                                    # [find] index of HPP upstream in cascade, seen from leading plant
                                    HPP_upstream = int(np.where(HPP_name == HPP_cascade_upstream[HPP])[0][0])
                                    temp_HPP_loaded_upstream = np.where([HPP_name[HPP_upstream] == temp_HPP_name])[1][0]
                                
                                # [check] additionally for downstream cascade plants
                                if force_cascade_inflow[HPP] == 1:
                                    # [find] index of HPP downstream in cascade, seen from lagging plant
                                    HPP_upstream = int(np.where(HPP_cascade_downstream == HPP_name[HPP])[0].item())
                                    temp_HPP_loaded_upstream = np.where([HPP_name[HPP_upstream] == temp_HPP_name])[1][0]
                            
                                # [determine] for which hydropower plants to load information
                                if HPP_cascade_upstream[HPP] != 'nan' or force_cascade_inflow[HPP] == 1:
                                    array_to_load = [temp_HPP_loaded, temp_HPP_loaded_upstream]
                                    array_to_init = [HPP, HPP_upstream]
                                else:
                                    array_to_load = [temp_HPP_loaded]
                                    array_to_init = [HPP]
                            
                            
                            # [convert] any leftover lists to arrays
                            loaded_data = np.array(loaded_data)
                            
                            # [load] time series
                            if loaded_data.ndim == 3:
                                loaded_data = loaded_data[:,:,array_to_load]
                                init_data = globals()[params]
                                init_data = init_data[:,:,array_to_init]
                                
                            # [load] calibration curves
                            elif loaded_data.ndim == 2:
                                loaded_data = loaded_data[:,array_to_load]
                                init_data = globals()[params]
                                init_data = init_data[:,array_to_init]
                                
                            # [load] single parameters
                            elif loaded_data.ndim == 1:
                                loaded_data = loaded_data[array_to_load]
                                init_data = globals()[params]
                                init_data = init_data[array_to_init]
                            
                            # [load] generic numbers
                            elif loaded_data.ndim == 0:
                                init_data = np.array(globals()[params])
                            
                           
                        # [check] if equal in previous run
                        true_parameters[p, HPP] = np.array_equal(loaded_data[~pd.isna(loaded_data)], init_data[~pd.isna(init_data)])
                        
                    except (FileNotFoundError, EOFError):
                        break
                
            
            # [overwrite] the parameters already run in earlier scenario for this HPP/cascade
            if all(true_parameters[:, HPP]):
                
                if HPP_cascade_upstream[HPP] != 'nan' or force_cascade_inflow[HPP] == 1:
                    print('> Found previous run with equal settings for: ' + HPP_name[HPP] + ' cascaded with ' + HPP_name[HPP_upstream] + ' (upstream): ' + dir_names[d])
                else:
                    print('> Found previous run with equal settings for: ' + HPP_name[HPP] + ': ' + dir_names[d])
                
                # [flag] if the new run is unique or not for this HPP (0 = unique, 1 = repeated)
                unique_flag[HPP] = 1
                
                if calibration_only == 1:
                    print('loading CONV results')
                    for filename, array in targets_CONV:
                        with open(filename, 'rb') as file:
                            loaded = pickle.load(file)
                            if array.ndim == 3:
                                array[:,:,HPP] = loaded[:,:,temp_HPP_loaded]
                            elif array.ndim == 2:
                                array[:,HPP] = loaded[:,temp_HPP_loaded]
                            elif array.ndim == 1:
                                array[HPP] = loaded[temp_HPP_loaded]
                                
                if calibration_only == 0 and option_storage == 0:
                    print('loading BAL results')
                    for filename, array in targets_CONV + targets_BAL:
                        with open(filename, 'rb') as file:
                            loaded = pickle.load(file)
                            if array.ndim == 3:
                                array[:,:,HPP] = loaded[:,:,temp_HPP_loaded]
                            elif array.ndim == 2:
                                array[:,HPP] = loaded[:,temp_HPP_loaded]
                            elif array.ndim == 1:
                                array[HPP] = loaded[temp_HPP_loaded]
                                
                if calibration_only == 0 and option_storage == 1 and STOR_break[HPP] == 0:
                    print('loading STOR results')
                    for filename, array in targets_CONV + targets_BAL + targets_STOR:
                        with open(filename, 'rb') as file:
                            loaded = pickle.load(file)
                            if array.ndim == 3:
                                array[:,:,HPP] = loaded[:,:,temp_HPP_loaded]
                            elif array.ndim == 2:
                                array[:,HPP] = loaded[:,temp_HPP_loaded]
                            elif array.ndim == 1:
                                array[HPP] = loaded[temp_HPP_loaded]
                
                break
            
            else:
                continue
            break
            
        
        # [report] in case no results from previous identical run found per HPP/cascade
        if unique_flag[HPP] == 0:
            
            if HPP_cascade_upstream[HPP] != 'nan' or force_cascade_inflow[HPP] == 1:
                print('> No previous run with equal settings for: ' + HPP_name[HPP] + ' cascaded with ' + HPP_name[HPP_upstream] + ' (upstream)')
            else:
                print('> No previous run with equal settings for: ' + HPP_name[HPP])



# %% REVUB.4) Core REVUB simulation

# This section carries out the actual REVUB optimisation.


# [loop] carry out CONV, BAL and (optionally) STOR simulation for every HPP
for HPP in range(HPP_number):
    
    if unique_flag[HPP] == 0:
        
        # [break] in case of an upstream cascade plant deactivated in input sheet but with activated downstream plants
        if (HPP_active[HPP] == -1 or HPP_active[HPP] == -2) and HPP_active_save[HPP] == 0:
            print('> Not simulating', HPP_name[HPP], ': check settings for cascade plants')
            break
        
        # [display] HPP for which simulation is being performed
        print('')
        print('HPP', HPP + 1, '/', HPP_number_run, ':', HPP_name[HPP])
        print('> Simulating for period', year_operation_start[HPP], '-', year_operation_end[HPP])
        if HPP_category[HPP] != 'RoR': 
            print(' - using calibration period', year_calibration_start[HPP], '-', year_calibration_end[HPP])
        
        
        # [adapt] parameters for upstream cascade reservoir serving downstream plant
        if force_cascade_outflow[HPP] == 1:
            
            print('> Simulating', HPP_name[HPP], 'as upstream cascade plant')
            HPP_downstream = int(np.where(HPP_cascade_upstream == HPP_name[HPP])[0].item())
            
            # [force] upstream plant to provide necessary outflow for operation of downstream plant
            print('> Using reservoir curve of', HPP_name[HPP_downstream], 'for calibration of', HPP_name[HPP])
            print('> Changed f_reg to', np.min([np.around(f_reg[HPP], 2), 1]))
            
            
        # [adapt] parameters for downstream cascade plant receiving upstream outflow
        if force_cascade_inflow[HPP] == 1:
            
            print('> Simulating', HPP_name[HPP], 'as downstream cascade plant')
            HPP_upstream = int(np.where(HPP_cascade_downstream == HPP_name[HPP])[0].item())
            
            # [force] downstream plant to turbine outflow from upstream plant
            print('> Using outflow of', HPP_name[HPP_upstream], 'as inflow of', HPP_name[HPP])
            print('> Producing downstream hydrograph...')
            
            # [check] if calibrating only, simply use uncorrected inflow
            if calibration_only == 1:
                temp_hydrograph = Q_CONV_out_hourly[:,:,HPP_upstream]
                
            # [check] if in dispatch mode, correct hydrograph based on travel time
            if calibration_only == 0:
                if use_STOR_downstream[HPP] == 0:
                    temp_hydrograph = Q_BAL_out_hourly[:,:,HPP_upstream]
                if use_STOR_downstream[HPP] == 1:
                    if STOR_break[HPP_upstream] == 0 and option_storage == 1:
                        temp_hydrograph = Q_STOR_out_hourly[:,:,HPP_upstream]
                    else:
                        print('> Warning: cannot use STOR outflow from upstream - defaulting to BAL. Check use_STOR_downstream parameter.')
                        temp_hydrograph = Q_BAL_out_hourly[:,:,HPP_upstream]
                
                # [calculate] successive averages of input hydrograph, repeated for 2T passes where T is the travel time
                for k in range(2*int(np.round(travel_time_downstream[HPP]))):
                    temp_hydrograph = delay_hydrograph(temp_hydrograph)
            
            Q_in_nat_save[:,:,HPP] = Q_in_nat_hourly[:,:,HPP]
            Q_in_nat_hourly[:,:,HPP] = temp_hydrograph + Q_in_nat_lateral_hourly[:,:,HPP]
            print('> Downstream hydrograph prepared')
            
        
        # [run] simplified solution for run-of-river plants
        if HPP_category[HPP] == 'RoR':
            print('> Simulating', HPP_name[HPP], 'as run-of-river plant')
            
            # [write] outflow
            Q_CONV_out_hourly[:, year_operation_start[HPP] - year_start : year_operation_end[HPP] - year_start + 1,HPP] = Q_in_nat_hourly[:, year_operation_start[HPP] - year_start : year_operation_end[HPP] - year_start + 1,HPP]
            
            # [calculate] flow-dependent efficiency
            efficiency_RoR_hourly = turbine_efficiency_vectorised(np.minimum(Q_in_nat_hourly[:, year_operation_start[HPP] - year_start : year_operation_end[HPP] - year_start + 1,HPP], Q_max_turb[HPP]), calibrate_flowrate[:,HPP], calibrate_efficiency[:,HPP], no_turbines[HPP], Q_max_turb[HPP], min_load_turbine[HPP])
            
            # [write] all power output parameters
            P_CONV_hydro_RoR_hourly[:, year_operation_start[HPP] - year_start : year_operation_end[HPP] - year_start  + 1,HPP] = np.minimum(np.minimum(Q_in_nat_hourly[:, year_operation_start[HPP] - year_start : year_operation_end[HPP] - year_start + 1,HPP], Q_max_turb[HPP])*eta_turb[HPP]*efficiency_RoR_hourly*rho*g*h_max[HPP]/10**6, P_r_turb[HPP])
            P_BAL_hydro_RoR_hourly[:, year_operation_start[HPP] - year_start : year_operation_end[HPP] - year_start + 1,HPP] = np.minimum(np.minimum(Q_in_nat_hourly[:, year_operation_start[HPP] - year_start : year_operation_end[HPP] - year_start + 1,HPP], Q_max_turb[HPP])*eta_turb[HPP]*efficiency_RoR_hourly*rho*g*h_max[HPP]/10**6, P_r_turb[HPP])
            P_CONV_hydro_stable_hourly[:, year_operation_start[HPP] - year_start : year_operation_end[HPP] - year_start + 1,HPP] = 0
            P_BAL_hydro_stable_hourly[:, year_operation_start[HPP] - year_start : year_operation_end[HPP] - year_start + 1,HPP] = 0
            P_BAL_hydro_flexible_hourly[:, year_operation_start[HPP] - year_start : year_operation_end[HPP] - year_start + 1,HPP] = 0
            P_BAL_wind_hourly[:, year_operation_start[HPP] - year_start : year_operation_end[HPP] - year_start + 1,HPP] = 0
            P_BAL_solar_hourly[:, year_operation_start[HPP] - year_start : year_operation_end[HPP] - year_start + 1,HPP] = 0
            mask_operation[:, year_operation_start[HPP] - year_start : year_operation_end[HPP] - year_start + 1,HPP] = 1
            STOR_break[HPP] = 1
            
            # [reset] natural inflow to input data for data importing purposes
            if force_cascade_inflow[HPP] == 1:
                Q_in_nat_hourly[:,:,HPP] = Q_in_nat_save[:,:,HPP]
                
            continue
        
        
        ###############################################################
        ############----------- CONV simulation -----------############
        ###############################################################
        
        # [initialise] ensure Q_in_nat_flex and Q_in_nat_out are written correctly at the beginning of each simulation
        Q_in_frac_hourly[:,:,HPP] = Q_in_frac_store[:,:,HPP]
        Q_in_RoR_hourly[:,:,HPP] = Q_in_RoR_store[:,:,HPP]
        
        # [initialise] average inflow (eq. S4)
        Q_in_nat_av = np.nanmean(Q_in_frac_hourly[:, year_calibration_start[HPP] - year_start : year_calibration_end[HPP] - year_start + 1, HPP])
        
        # [initialise] This variable is equal to unity by default, but set to zero in case of extreme droughts forcing a
        # temporary curtailment on hydropower generation (Note 3.1)
        hydro_CONV_curtailment_factor_hourly[:,:,HPP] = 1
        
        # [display] CONV simulation underway
        print('(i) simulating CONV')
        print('f_reg =', np.min([np.around(f_reg[HPP], 2), 1]))
        
        # [loop] across all simulation years
        for y in range(len(simulation_years)):
            
            # [print] progress in CONV simulation
            print('Progress: ', y + 1, '/', len(simulation_years), ' simulation years')
            
            # [read] vector with hours in each year
            hrs_year = range(int(hrs_byyear[y]))
            
            # [parse] eventual mask for operational years
            if (y >= year_operation_start[HPP] - year_start) and (y < year_operation_end[HPP] - year_start + 1):
                mask_operation[:,y,HPP] = 1
                    
            # [initialise] initial values of volume (m^3), area (m^2) and hydraulic head (m) for each simulation year
            if y == np.min([year_calibration_start[HPP], year_operation_start[HPP]]) - year_start:
                
                # [calculate] overall regulation volume (cumulative in case of cascade)
                V_CONV_hourly[0,y,HPP] = V_max_cumul[HPP]*f_initial_frac[HPP]
                
                # [find] hydraulic head in current HPP (in case of cascade, assuming relative volume change equally divided over reservoirs)
                h_temp = np.where(abs(calibrate_volume[:,HPP] - f_cascade_downstream[HPP]*V_CONV_hourly[0,y,HPP]) == min(abs(calibrate_volume[:,HPP] - f_cascade_downstream[HPP]*V_CONV_hourly[0,y,HPP])))[0][0]
                h_CONV_hourly[0,y,HPP] = calibrate_head[h_temp,HPP]
                
                # [calculate] overall surface area (cumulative in case of cascade)
                if cascade_bool[HPP] == 1:
                    HPP_upstream = int(HPP_index_cascade_upstream[HPP])
                    h_temp_upstream = np.where(abs(calibrate_volume[:,HPP_upstream] - f_cascade_upstream[HPP]*V_CONV_hourly[0,y,HPP]) == min(abs(calibrate_volume[:,HPP_upstream] - f_cascade_upstream[HPP]*V_CONV_hourly[0,y,HPP])))[0][0]
                    A_CONV_hourly[0,y,HPP] = calibrate_area[h_temp,HPP] + calibrate_area[h_temp_upstream,HPP_upstream]
                else:
                    A_CONV_hourly[0,y,HPP] = calibrate_area[h_temp,HPP]
                
            elif y > np.min([year_calibration_start[HPP], year_operation_start[HPP]]) - year_start and y < np.max([year_calibration_end[HPP], year_operation_end[HPP]]) - year_start + 1:
                
                temp = V_CONV_hourly[:,y-1,HPP]
                temp = temp[np.isfinite(temp)]
                V_CONV_hourly[0,y,HPP] = temp[-1]
                
                temp = A_CONV_hourly[:,y-1,HPP]
                temp = temp[np.isfinite(temp)]
                A_CONV_hourly[0,y,HPP] = temp[-1]
                
                temp = h_CONV_hourly[:,y-1,HPP]
                temp = temp[np.isfinite(temp)]
                h_CONV_hourly[0,y,HPP] = temp[-1]
                
            else:
                
                # [parse] unphysical values for years outside calibration and operation period, to be converted to nan later
                V_CONV_hourly[hrs_year,y,HPP] = -1
                A_CONV_hourly[hrs_year,y,HPP] = -1
                h_CONV_hourly[hrs_year,y,HPP] = -1
                print('> year skipped - outside of calibration/operation period')
                continue
                
                
            # [loop] over all time steps in each simulation year to calculate reservoir dynamics and hydropower generation
            for n in hrs_year:
                
                # [calculate] stable outflow Q_stable in m^3/s according to conventional management (eq. S4)
                if V_CONV_hourly[n,y,HPP]/V_max_cumul[HPP] < f_opt[HPP]:
                    
                    Q_CONV_stable_hourly[n,y,HPP] = np.max([(d_min[HPP] + np.log(kappa[HPP]*(V_CONV_hourly[n,y,HPP]/V_max_cumul[HPP])**phi[HPP] + 1))*Q_in_nat_av, Q_out_stable_env_irr_hourly[n,y,HPP]])
                    Q_CONV_spill_hourly[n,y,HPP] = 0
                    
                elif V_CONV_hourly[n,y,HPP]/V_max_cumul[HPP] < f_spill[HPP]:
                    
                    Q_CONV_stable_hourly[n,y,HPP] = np.max([(np.exp(gamma_hydro[HPP]*(V_CONV_hourly[n,y,HPP]/V_max_cumul[HPP] - f_opt[HPP])**2))*Q_in_nat_av, Q_out_stable_env_irr_hourly[n,y,HPP]])
                    Q_CONV_spill_hourly[n,y,HPP] = 0
                    
                else:
                    
                    # [calculate] spilling component (eq. S7)
                    Q_CONV_stable_hourly[n,y,HPP] = np.max([(np.exp(gamma_hydro[HPP]*(V_CONV_hourly[n,y,HPP]/V_max_cumul[HPP] - f_opt[HPP])**2))*Q_in_nat_av, Q_out_stable_env_irr_hourly[n,y,HPP]])
                    Q_CONV_spill_hourly[n,y,HPP] = (Q_in_frac_hourly[n,y,HPP] + (precipitation_flux_hourly[n,y,HPP] - evaporation_flux_hourly[n,y,HPP])*A_CONV_hourly[n,y,HPP]/rho)*(1 + mu[HPP]) - Q_CONV_stable_hourly[n,y,HPP]
                    
                    # [check] spilling component cannot be negative (eq. S7)
                    if Q_CONV_spill_hourly[n,y,HPP] < 0:
                        Q_CONV_spill_hourly[n,y,HPP] = 0
                
                
                # [check] stable outflow is reduced to zero in case of droughts
                Q_CONV_stable_hourly[n,y,HPP] = Q_CONV_stable_hourly[n,y,HPP] * hydro_CONV_curtailment_factor_hourly[n,y,HPP]
                
                # [calculate] total net outflow in m^3/s (eq. S2)
                Q_CONV_out_hourly[n,y,HPP] = Q_CONV_stable_hourly[n,y,HPP] + Q_CONV_spill_hourly[n,y,HPP] + Q_in_RoR_hourly[n,y,HPP]
                
                # [calculate] total turbined outflow for efficiency estimation
                Qtot = Q_CONV_stable_hourly[n,y,HPP] + np.min([Q_in_RoR_hourly[n,y,HPP], np.max([0, Q_max_turb[HPP] - Q_CONV_stable_hourly[n,y,HPP]]) ])
                eta_flow = turbine_efficiency(Qtot, calibrate_flowrate[:,HPP], calibrate_efficiency[:,HPP], no_turbines[HPP], Q_max_turb[HPP], min_load_turbine[HPP])
                
                # [calculate] hydropower generation in MW (eq. S8)
                P_CONV_hydro_stable_hourly[n,y,HPP] = np.min([Q_CONV_stable_hourly[n,y,HPP], Q_max_turb[HPP]])*eta_turb[HPP]*eta_flow*rho*g*h_CONV_hourly[n,y,HPP]/10**6
                
                # [calculate] hydropower generation from RoR flow component in MW (eq. S32)
                P_CONV_hydro_RoR_hourly[n,y,HPP] = np.min([np.min([Q_in_RoR_hourly[n,y,HPP], np.max([0, Q_max_turb[HPP] - Q_CONV_stable_hourly[n,y,HPP]]) ])*eta_turb[HPP]*eta_flow*rho*g*h_CONV_hourly[n,y,HPP]/10**6, P_r_turb[HPP] - P_CONV_hydro_stable_hourly[n,y,HPP]])
                
                # [calculate] reservoir volume in m^3 at next time step (eq. S3, S31)
                V_CONV_hourly[n+1,y,HPP] = V_CONV_hourly[n,y,HPP] + (Q_in_frac_hourly[n,y,HPP] - Q_CONV_stable_hourly[n,y,HPP] - Q_CONV_spill_hourly[n,y,HPP] + (precipitation_flux_hourly[n,y,HPP] - evaporation_flux_hourly[n,y,HPP])*A_CONV_hourly[n,y,HPP]/rho)*secs_hr
                
                # [find] hydraulic head in current HPP (in case of cascade, assuming relative volume change equally divided over reservoirs)
                h_temp = np.where(abs(calibrate_volume[:,HPP] - f_cascade_downstream[HPP]*V_CONV_hourly[n+1,y,HPP]) == min(abs(calibrate_volume[:,HPP] - f_cascade_downstream[HPP]*V_CONV_hourly[n+1,y,HPP])))[0][0]
                h_CONV_hourly[n+1,y,HPP] = calibrate_head[h_temp,HPP]
                
                # [calculate] overall surface area (cumulative in case of cascade)
                if cascade_bool[HPP] == 1:
                    h_temp_upstream = np.where(abs(calibrate_volume[:,HPP_upstream] - f_cascade_upstream[HPP]*V_CONV_hourly[n+1,y,HPP]) == min(abs(calibrate_volume[:,HPP_upstream] - f_cascade_upstream[HPP]*V_CONV_hourly[n+1,y,HPP])))[0][0]
                    A_CONV_hourly[n+1,y,HPP] = calibrate_area[h_temp,HPP] + calibrate_area[h_temp_upstream,HPP_upstream]
                else:
                    A_CONV_hourly[n+1,y,HPP] = calibrate_area[h_temp,HPP]
                
                # [calculate] whether lake levels have dropped so low as to require hydropower curtailment
                # [calculate] for small HPPs: use 'RoR' flow component to fill up reservoir in case water levels have dropped below f_restart*V_max
                # (see explanation below eq. S33)
                if HPP_category[HPP] == 'B':
                    if V_CONV_hourly[n+1,y,HPP] < f_restart_cumul[HPP]*V_max_cumul[HPP]:
                        if n < len(hrs_year) - 1:
                            Q_in_frac_hourly[n+1,y,HPP] = Q_in_frac_hourly[n+1,y,HPP] + Q_in_RoR_hourly[n+1,y,HPP]
                            Q_in_RoR_hourly[n+1,y,HPP] = 0
                        elif n == len(hrs_year) - 1 and y < len(simulation_years) - 1:
                            Q_in_frac_hourly[0,y+1,HPP] = Q_in_frac_hourly[0,y+1,HPP] + Q_in_RoR_hourly[0,y+1,HPP]
                            Q_in_RoR_hourly[0,y+1,HPP] = 0
                            
                # [calculate] for large and small HPPs: curtail hydropower generation in case water levels have dropped below f_stop*V_max
                # (see Note 3.1)
                if V_CONV_hourly[n+1,y,HPP] < f_stop_cumul[HPP]*V_max_cumul[HPP]:
                    if n < len(hrs_year) - 1:
                        hydro_CONV_curtailment_factor_hourly[n+1,y,HPP] = 0
                    elif n == len(hrs_year) - 1 and y < len(simulation_years) - 1:
                        hydro_CONV_curtailment_factor_hourly[0,y+1,HPP] = 0
                
                
                # [calculate] restart hydropower generation if reservoir levels have recovered
                # (see Note 3.1)
                if hydro_CONV_curtailment_factor_hourly[n,y,HPP] == 0 and V_CONV_hourly[n+1,y,HPP] > f_restart_cumul[HPP]*V_max_cumul[HPP]:
                    if n < len(hrs_year) - 1:
                        hydro_CONV_curtailment_factor_hourly[n+1,y,HPP] = 1
                    elif n == len(hrs_year) - 1 and y < len(simulation_years) - 1:
                        hydro_CONV_curtailment_factor_hourly[0,y+1,HPP] = 1
                
                elif hydro_CONV_curtailment_factor_hourly[n,y,HPP] == 0 and V_CONV_hourly[n+1,y,HPP] <= f_restart_cumul[HPP]*V_max_cumul[HPP]:
                    if n < len(hrs_year) - 1:
                        hydro_CONV_curtailment_factor_hourly[n+1,y,HPP] = 0
                    elif n == len(hrs_year) - 1 and y < len(simulation_years) - 1:
                        hydro_CONV_curtailment_factor_hourly[0,y+1,HPP] = 0
                
            # [calculate] total hydropower generation in MWh/year (eq. S24)
            E_hydro_CONV_stable_yearly[y,HPP] = np.sum(P_CONV_hydro_stable_hourly[hrs_year,y,HPP])
            E_hydro_CONV_RoR_yearly[y,HPP] = np.sum(P_CONV_hydro_RoR_hourly[hrs_year,y,HPP])
            E_hydro_CONV_yearly[y,HPP] = E_hydro_CONV_stable_yearly[y,HPP] + E_hydro_CONV_RoR_yearly[y,HPP]
            
        
        # [arrange] complete time series of water volume, area and levels
        for y in range(len(simulation_years)): 
            V_CONV_hourly[int(hrs_byyear[y]),y,HPP] = np.nan
            A_CONV_hourly[int(hrs_byyear[y]),y,HPP] = np.nan
            h_CONV_hourly[int(hrs_byyear[y]),y,HPP] = np.nan
            
        temp_volume_upper_CONV_series = V_CONV_hourly[:,:,HPP]
        temp_volume_upper_CONV_series = (np.transpose(temp_volume_upper_CONV_series)).ravel()
        temp_volume_upper_CONV_series = temp_volume_upper_CONV_series[np.isfinite(temp_volume_upper_CONV_series)]
        temp_volume_upper_CONV_series[temp_volume_upper_CONV_series == -1] = np.nan
        V_CONV_hourly[:,:,HPP][V_CONV_hourly[:,:,HPP] == -1] = np.nan
        V_CONV_series_hourly[:,HPP] = temp_volume_upper_CONV_series
        
        temp_area_CONV_series = A_CONV_hourly[:,:,HPP]
        temp_area_CONV_series = (np.transpose(temp_area_CONV_series)).ravel()
        temp_area_CONV_series = temp_area_CONV_series[np.isfinite(temp_area_CONV_series)]
        temp_area_CONV_series[temp_area_CONV_series == -1] = np.nan
        A_CONV_hourly[:,:,HPP][A_CONV_hourly[:,:,HPP] == -1] = np.nan
        A_CONV_series_hourly[:,HPP] = temp_area_CONV_series
        
        temp_head_CONV_series = h_CONV_hourly[:,:,HPP]
        temp_head_CONV_series = (np.transpose(temp_head_CONV_series)).ravel()
        temp_head_CONV_series = temp_head_CONV_series[np.isfinite(temp_head_CONV_series)]
        temp_head_CONV_series[temp_head_CONV_series == -1] = np.nan
        h_CONV_hourly[:,:,HPP][h_CONV_hourly[:,:,HPP] == -1] = np.nan
        h_CONV_series_hourly[:,HPP] = temp_head_CONV_series
        
        
        # [calculate] percentage of time in which this operation fails
        number_zeros = np.size(hydro_CONV_curtailment_factor_hourly[:,:,HPP]) - np.count_nonzero(hydro_CONV_curtailment_factor_hourly[:,:,HPP])
        fraction_outage_CONV[HPP] = number_zeros/np.sum(~np.isnan(Q_CONV_out_hourly[:,:,HPP]))
    
        # [warning] in case hydropower curtailment occurs, let user know about possibility to resimulate with lower f_reg
        if fraction_outage_CONV[HPP] > 0:
            print('> Warning: CONV operation may fail in dry periods with failure rate =', np.around(100*fraction_outage_CONV[HPP],2), '%. To improve, try reducing f_reg =', np.min([np.around(f_reg[HPP], 2), 1]))
          
        # [calculate] percentage of flow in which this operation leads to spilling
        fraction_overflow_CONV[HPP] = np.nanmean(Q_CONV_spill_hourly[:,:,HPP])/np.nanmean(Q_in_nat_hourly[:,:,HPP])
            
        if fraction_overflow_CONV[HPP] > 0:
            print('> Note: Average spilling in CONV equal to', np.around(100*fraction_overflow_CONV[HPP],2), '% of average inflow.')
            
        
        # [display] once CONV simulation is complete
        print('done')
        
        # [check] if user selected calibration run, script is finished
        if calibration_only == 1:
            print('> Calibration done; check outcomes and re-run with calibration_only = 0 for full run')
        
        # [pre-set] dummy variable to not repeat redundant warnings inside each optimisation loop
        temp_warning_BAL = 0
        temp_warning_STOR = 0
        
        # [check] if user selected full run, script continues simulation
        if calibration_only == 0:
        
            ###############################################################
            ############------------ BAL iterations -----------############
            ###############################################################
            
            # [display] start of iterations to find optimal solution for BAL operation
            print('(ii) finding optimal BAL solution')
            
            # [set] variable to skip optimisation (yes/no)
            temp_skip_optimisation = 0
                  
            # [set by user] array of C_{OR} values (eq. S14). The first value is the default. If the
            # criterium on k_turb (eq. S28) is not met, the simulation is redone with the second value, &c.
            C_OR_range_BAL = list(np.arange(1 - d_min[HPP], 0.05, -0.05))
            C_OR_range_STOR = list(np.arange(1 - d_min[HPP], 0.05, -0.05))
            
            # [loop] with incrementally increased C_OR values, starting at C_OR = 1 - d_min (Note 3.4)
            for q in range(len(C_OR_range_BAL)):
                
                # [calculate] ratio of stable to average total outflow (see eq. S14)
                Q_stable_ratio = 1 - C_OR_range_BAL[q]
        
                # [display] refinement step in BAL simulation
                print('Reservoir operating reserve = ', np.round(100*C_OR_range_BAL[q], decimals = 1), '%')
                
                # [check] if optimality parameter known from previous simulation, skip optimisation
                if ~np.isnan(f_init_BAL_opt[HPP]) and q == 0:
                    temp_skip_optimisation = 1
                    temp_N_refine_BAL = N_refine_BAL[HPP]
                    N_refine_BAL[HPP] = 1
                    print('skipping optimisation - using user-specified optimum directly')
                elif ~np.isnan(f_init_BAL_opt[HPP]) and q != 0:
                    temp_skip_optimisation = 0
                    N_refine_BAL[HPP] = temp_N_refine_BAL
                
                # [loop] across refinement steps to increase accuracy
                for n_refiner_BAL in range(int(N_refine_BAL[HPP])):
                    
                    # [check] if instructed to skip optimisation
                    if temp_skip_optimisation == 1:
                        # [set] aforementioned optimality parameter directly
                        f_demand_opt_BAL = f_init_BAL_opt[HPP]
                        continue
                    
                    # [initialise] range for current refinement step; each step increases accuracy by one digit
                    if np.isnan(f_init_BAL_opt[HPP]):
                        if n_refiner_BAL == 0:
                            f_demand_BAL_start = f_init_BAL_start[HPP]
                            f_demand_BAL_step = f_init_BAL_step[HPP]
                            f_demand_BAL_end = f_init_BAL_end[HPP]
                        elif n_refiner_BAL > 0:
                            f_demand_BAL_start = f_demand_opt_BAL - f_demand_BAL_step
                            f_demand_BAL_end = f_demand_opt_BAL + f_demand_BAL_step
                            f_demand_BAL_step = f_demand_BAL_step/10
    
                    
                    f_demand_BAL = np.arange(f_demand_BAL_start, f_demand_BAL_end + f_demand_BAL_step, f_demand_BAL_step)
        
                    # [preallocate] psi (eq. S21)
                    psi_BAL = np.full([len(f_demand_BAL)], np.nan)
                    
                    # [loop] to find optimal values of E_solar and E_wind (eq. S25) by locating minimum in psi (eq. S22)
                    for f in range(len(f_demand_BAL)):
                        
                        # [display] progress within each refinement step in BAL simulation
                        print('refinement step', n_refiner_BAL + 1, '/', int(N_refine_BAL[HPP]), '> scanning:', np.floor(100*(f + 1)/len(f_demand_BAL)), '%')
        
                        # [initialise] realistic value of total SW power (MWh/year) so that we can loop over realistic values of c_solar and c_wind (eq. S25)
                        E_SW_loop_BAL = np.mean(E_hydro_CONV_stable_yearly[:,HPP])*f_demand_BAL[f]*np.ones(shape = (len(E_hydro_CONV_stable_yearly[:,HPP])))
                        
                        # [preallocate] stable hydropower generation P_stable in MW (see explanation below eq. S19)
                        P_BAL_hydro_stable_hourly[:,:,HPP] = np.nan
                        
                        # [loop] across all simulation years to identify realistic c_solar and c_wind values
                        for y in range(len(simulation_years)):
        
                            # [read] vector with hours in each year
                            hrs_year = range(int(hrs_byyear[y]))
                            
                            # [calculate] determine realistic amount of SW capacity in MW (c_solar, c_wind) corresponding to generation equal to E_SW_loop_BAL
                            E_SW_per_MW_BAL_yearly[y,HPP] = np.sum(c_solar_relative[HPP]*CF_solar_hourly[hrs_year,y,HPP] + c_wind_relative[HPP]*CF_wind_hourly[hrs_year,y,HPP])
                            if c_VRE_corrector[HPP] == 1: c_multiplier_BAL[y,HPP] = E_SW_loop_BAL[y]/E_SW_per_MW_BAL_yearly[y,HPP]
                            
                        # [loop] perform iterations to get converged estimate of P_stable (see explanation below eq. S19)
                        for x in range(X_max):
                                            
                            # [calculate] required stable outflow (eq. S14)
                            temp_Q_out_BAL = Q_in_nat_av*np.ones(shape = (len(Q_CONV_stable_hourly),len(Q_CONV_stable_hourly[0])))
                            temp_Q_out_BAL[np.isnan(Q_CONV_stable_hourly[:,:,HPP])] = np.nan
                            Q_BAL_stable_hourly[:,:,HPP] = np.fmax(Q_stable_ratio*temp_Q_out_BAL, Q_out_stable_env_irr_hourly[:,:,HPP])
                            
                            # [initialise] ensure Q_in_frac_hourly and Q_in_RoR_hourly are written correctly at the beginning of each step in the loop
                            Q_in_frac_hourly[:,:,HPP] = Q_in_frac_store[:,:,HPP]
                            Q_in_RoR_hourly[:,:,HPP] = Q_in_RoR_store[:,:,HPP]
                            
                            # [initialise] This variable is equal to unity by default, but set to zero in case of extreme droughts forcing a
                            # temporary curtailment on hydropower generation (Note 3.1)
                            hydro_BAL_curtailment_factor_hourly[:,:,HPP] = 1
        
                            # [loop] across all simulation years to initialise P_stable (see explanation below eq. S19)
                            for y in range(len(simulation_years)):
                            
                                # [read] vector with hours in each year
                                hrs_year = range(int(hrs_byyear[y]))
        
                                # [initialise] stable hydropower generation P_stable in MW (see explanation below eq. S19)
                                # use estimate P_stable,BAL = (1 - C_OR)*P_stable,CONV as initial guess
                                if x == 0:
                                    P_BAL_inflexible_hourly[hrs_year,y,HPP] = (np.mean(c_multiplier_BAL[:,HPP])*c_solar_relative[HPP]*CF_solar_hourly[hrs_year,y,HPP] + np.mean(c_multiplier_BAL[:,HPP])*c_wind_relative[HPP]*CF_wind_hourly[hrs_year,y,HPP] + Q_stable_ratio*np.nanmean(P_CONV_hydro_stable_hourly[:,:,HPP]))
                                elif x > 0:
                                    # use estimate P_stable,BAL from previous iteration
                                    P_BAL_inflexible_hourly[hrs_year,y,HPP] = (np.mean(c_multiplier_BAL[:,HPP])*c_solar_relative[HPP]*CF_solar_hourly[hrs_year,y,HPP] + np.mean(c_multiplier_BAL[:,HPP])*c_wind_relative[HPP]*CF_wind_hourly[hrs_year,y,HPP] + P_BAL_hydro_stable_hourly[hrs_year,y,HPP])
                                
                            # [calculate] P_load according to constraints on overproduction (eq. S11)
                            if c_VRE_corrector[HPP] == 1:
                                P_load_BAL = np.nanpercentile(P_BAL_inflexible_hourly[:,:,HPP],f_size[HPP])
                            # [set] dummy P_load in case of no-VRE simulations (overproduction does not apply here) (eq. S43)
                            if c_VRE_corrector[HPP] == 0:
                                P_load_BAL = P_r_turb[HPP]*f_demand_BAL[f]*f_reg[HPP]
                            
                            # [loop] across all simulation years to perform optimisation
                            for y in range(len(simulation_years)):
                                
                                # [read] vector with hours in each year
                                hrs_year = range(int(hrs_byyear[y]))
                                
                                # [calculate] hourly load time series in MW (eq. S10)
                                L_BAL_hourly[hrs_year,y,HPP] = P_load_BAL*L_norm[hrs_year,y,HPP]
                                
                                # [calculate] load difference P_d (eq. S9)
                                P_BAL_difference_hourly[hrs_year,y,HPP] = P_BAL_inflexible_hourly[hrs_year,y,HPP] - L_BAL_hourly[hrs_year,y,HPP]
                                
                                # [initialise] initial values of volume (m^3), area (m^2), hydraulic head (m) and ramp restrictions (MW/hr) for each simulation year
                                if y == np.min([year_calibration_start[HPP], year_operation_start[HPP]]) - year_start:
                                    
                                    V_BAL_hourly[0,y,HPP] = V_CONV_hourly[0,y,HPP]
                                    A_BAL_hourly[0,y,HPP] = A_CONV_hourly[0,y,HPP]
                                    h_BAL_hourly[0,y,HPP] = h_CONV_hourly[0,y,HPP]
                                    
                                    # [calculate] ramping constraint (eq. S16)
                                    temp_sgn_turb = 1
                                    P_BAL_ramp_restr_hourly[0,y,HPP] = P_r_turb[HPP]*dP_ramp_turb[HPP]*mins_hr
                                                                
                                elif y > np.min([year_calibration_start[HPP], year_operation_start[HPP]]) - year_start and y < np.max([year_calibration_end[HPP], year_operation_end[HPP]]) - year_start + 1:
                                    
                                    temp = V_BAL_hourly[:,y-1,HPP]
                                    temp = temp[np.isfinite(temp)]
                                    V_BAL_hourly[0,y,HPP] = temp[-1]
                    
                                    temp = A_BAL_hourly[:,y-1,HPP]
                                    temp = temp[np.isfinite(temp)]
                                    A_BAL_hourly[0,y,HPP] = temp[-1]
                    
                                    temp = h_BAL_hourly[:,y-1,HPP]
                                    temp = temp[np.isfinite(temp)]
                                    h_BAL_hourly[0,y,HPP] = temp[-1]
                                    
                                    
                                    # [calculate] ramping constraint (eq. S16)
                                    temp = P_BAL_hydro_flexible_hourly[:,y-1,HPP]
                                    temp = temp[np.isfinite(temp)]
                                    temp_P_difference = P_BAL_difference_hourly[:,y-1,HPP]
                                    temp_P_difference = temp_P_difference[np.isfinite(temp_P_difference)]
                                    # [calculate] whether ramping up (temp_sgn = 1) or down (temp_sgn = -1)
                                    if P_BAL_difference_hourly[0,y,HPP] - temp_P_difference[-1] < 0:
                                        temp_sgn_turb = 1
                                    else:
                                        temp_sgn_turb = -1
                                    P_BAL_ramp_restr_hourly[0,y,HPP] = temp[-1] + temp_sgn_turb*P_r_turb[HPP]*dP_ramp_turb[HPP]*mins_hr
                                    if P_BAL_ramp_restr_hourly[0,y,HPP] < 0:
                                        P_BAL_ramp_restr_hourly[0,y,HPP] = 0
                                
                                else:
                                    continue
                                
                                    
                                # [loop] over all time steps in each simulation year to calculate reservoir dynamics and hydropower generation
                                for n in hrs_year:
                                    
                                    # [check] stable outflow is reduced to zero in case of droughts
                                    Q_BAL_stable_hourly[n,y,HPP] = Q_BAL_stable_hourly[n,y,HPP] * hydro_BAL_curtailment_factor_hourly[n,y,HPP]
                                    
                                    # [initialise] first guess for turbine efficiency
                                    eta_flow = 1
                                    
                                    # [iterate] to make flow-based efficiency explicit
                                    for z in range(Z_max + 1):
                                                                     
                                        # [calculate] stable hydropower generation in MW (eq. S15)
                                        P_BAL_hydro_stable_hourly[n,y,HPP] = np.min([Q_BAL_stable_hourly[n,y,HPP], Q_max_turb[HPP]])*eta_turb[HPP]*eta_flow*rho*g*h_BAL_hourly[n,y,HPP]/10**6
                                        
                                        # [calculate] flexible hydropower generation in MW (eq. S16 & S17)
                                        if P_BAL_difference_hourly[n,y,HPP] < 0:
                                            Q_BAL_pot_turb_flexible[n,y,HPP] = np.max([0, Q_max_turb[HPP] - Q_BAL_stable_hourly[n,y,HPP]]) * hydro_BAL_curtailment_factor_hourly[n,y,HPP]
                                            # [calculate] if ramping up
                                            if temp_sgn_turb == 1:
                                                P_BAL_hydro_flexible_hourly[n,y,HPP] = np.min([Q_BAL_pot_turb_flexible[n,y,HPP]*eta_turb[HPP]*eta_flow*rho*g*h_BAL_hourly[n,y,HPP]/10**6, np.min([np.abs(P_BAL_difference_hourly[n,y,HPP]), P_BAL_ramp_restr_hourly[n,y,HPP]]), P_r_turb[HPP] - P_BAL_hydro_stable_hourly[n,y,HPP] ])
                                            # [calculate] if ramping down
                                            elif temp_sgn_turb == -1:
                                                P_BAL_hydro_flexible_hourly[n,y,HPP] = np.min([Q_BAL_pot_turb_flexible[n,y,HPP]*eta_turb[HPP]*eta_flow*rho*g*h_BAL_hourly[n,y,HPP]/10**6, np.max([np.abs(P_BAL_difference_hourly[n,y,HPP]), P_BAL_ramp_restr_hourly[n,y,HPP]]), P_r_turb[HPP] - P_BAL_hydro_stable_hourly[n,y,HPP] ])
                                            
                                        # [check] flexible hydropower generation is zero when P_d >= 0 (eq. S16)
                                        if P_BAL_difference_hourly[n,y,HPP] >= 0:
                                            P_BAL_hydro_flexible_hourly[n,y,HPP] = 0
                                      
                                        # [calculate] flexible turbined flow in m^3/s (eq. S18)
                                        if h_BAL_hourly[n,y,HPP] > 0:
                                            Q_BAL_flexible_hourly[n,y,HPP] = np.nanmin([Q_BAL_pot_turb_flexible[n,y,HPP], P_BAL_hydro_flexible_hourly[n,y,HPP]/(eta_turb[HPP]*eta_flow*rho*g*h_BAL_hourly[n,y,HPP])*10**6])
                                        else:
                                            # [check] cannot be negative
                                            h_BAL_hourly[n,y,HPP] = 0
                                            Q_BAL_flexible_hourly[n,y,HPP] = 0
                                        
                                        # [calculate] hydropower generation from RoR flow component in MW (eq. S32)
                                        P_BAL_hydro_RoR_hourly[n,y,HPP] = np.max([np.min([np.min([Q_in_RoR_hourly[n,y,HPP], np.max([0, Q_max_turb[HPP] - Q_BAL_stable_hourly[n,y,HPP] - Q_BAL_flexible_hourly[n,y,HPP]]) ])*eta_turb[HPP]*eta_flow*rho*g*h_BAL_hourly[n,y,HPP]/10**6, P_r_turb[HPP] - P_BAL_hydro_stable_hourly[n,y,HPP] - P_BAL_hydro_flexible_hourly[n,y,HPP]]), 0])
                                        
                                        # [set] eta_flow for next loop iteration
                                        if str(HPP_name_data_efficiency[0]) == 'nan':
                                            break
                                        else:
                                            # [calculate] total turbined outflow for efficiency estimation
                                            Qtot = Q_BAL_stable_hourly[n,y,HPP] + Q_BAL_flexible_hourly[n,y,HPP] + np.min([Q_in_RoR_hourly[n,y,HPP], np.max([0, Q_max_turb[HPP] - Q_BAL_stable_hourly[n,y,HPP] - Q_BAL_flexible_hourly[n,y,HPP]]) ])
                                            eta_flow = turbine_efficiency(Qtot, calibrate_flowrate[:,HPP], calibrate_efficiency[:,HPP], no_turbines[HPP], Q_max_turb[HPP], min_load_turbine[HPP])
                                            
                                        
                                    # [calculate] spilling component in m^3/s (eq. S19)
                                    if V_BAL_hourly[n,y,HPP]/V_max_cumul[HPP] < f_spill[HPP]:
                                        Q_BAL_spill_hourly[n,y,HPP] = 0
                                    else:
                                        Q_BAL_spill_hourly[n,y,HPP] = (Q_in_frac_hourly[n,y,HPP] + (precipitation_flux_hourly[n,y,HPP] - evaporation_flux_hourly[n,y,HPP])*A_BAL_hourly[n,y,HPP]/rho)*(1 + mu[HPP]) - Q_BAL_stable_hourly[n,y,HPP] - Q_BAL_flexible_hourly[n,y,HPP]
                                    # [check] spilling component cannot be negative (eq. S7)
                                    if Q_BAL_spill_hourly[n,y,HPP] < 0:
                                        Q_BAL_spill_hourly[n,y,HPP] = 0
                                    
                                    # [calculate] total net outflow in m^3/s (eq. S2)
                                    Q_BAL_out_hourly[n,y,HPP] = Q_BAL_stable_hourly[n,y,HPP] + Q_BAL_flexible_hourly[n,y,HPP] + Q_BAL_spill_hourly[n,y,HPP] + Q_in_RoR_hourly[n,y,HPP]
        
                                    # [calculate] reservoir volume in m^3 at next time step (eq. S3, S31)
                                    V_BAL_hourly[n+1,y,HPP] = V_BAL_hourly[n,y,HPP] + (Q_in_frac_hourly[n,y,HPP] - Q_BAL_stable_hourly[n,y,HPP] - Q_BAL_flexible_hourly[n,y,HPP] - Q_BAL_spill_hourly[n,y,HPP] + (precipitation_flux_hourly[n,y,HPP] - evaporation_flux_hourly[n,y,HPP])*A_BAL_hourly[n,y,HPP]/rho)*secs_hr
                                    
                                    # [check] prevent unreal values when lake levels drop low
                                    if V_BAL_hourly[n+1,y,HPP] < 0:
                                        Q_BAL_stable_hourly[n,y,HPP] = 0
                                        P_BAL_hydro_stable_hourly[n,y,HPP] = 0
                                        Q_BAL_flexible_hourly[n,y,HPP] = 0
                                        P_BAL_hydro_flexible_hourly[n,y,HPP] = 0
                                        Q_BAL_out_hourly[n,y,HPP] = Q_BAL_stable_hourly[n,y,HPP] + Q_BAL_flexible_hourly[n,y,HPP] + Q_BAL_spill_hourly[n,y,HPP] + Q_in_RoR_hourly[n,y,HPP]
                                        A_BAL_hourly[n,y,HPP] = 0
                                        V_BAL_hourly[n+1,y,HPP] = V_BAL_hourly[n,y,HPP] + (Q_in_frac_hourly[n,y,HPP] - Q_BAL_stable_hourly[n,y,HPP] - Q_BAL_flexible_hourly[n,y,HPP] - Q_BAL_spill_hourly[n,y,HPP] + (precipitation_flux_hourly[n,y,HPP] - evaporation_flux_hourly[n,y,HPP])*A_BAL_hourly[n,y,HPP]/rho)*secs_hr
                                        
                                    # [calculate] reservoir lake area in m^2 and hydraulic head in m from bathymetric relationship
                                    h_temp = np.where(abs(calibrate_volume[:,HPP] - f_cascade_downstream[HPP]*V_BAL_hourly[n+1,y,HPP]) == min(abs(calibrate_volume[:,HPP] - f_cascade_downstream[HPP]*V_BAL_hourly[n+1,y,HPP])))[0][0]
                                    h_BAL_hourly[n+1,y,HPP] = calibrate_head[h_temp,HPP]
                                    # [calculate] overall surface area (cumulative in case of cascade)
                                    if cascade_bool[HPP] == 1:
                                        h_temp_upstream = np.where(abs(calibrate_volume[:,HPP_upstream] - f_cascade_upstream[HPP]*V_BAL_hourly[n+1,y,HPP]) == min(abs(calibrate_volume[:,HPP_upstream] - f_cascade_upstream[HPP]*V_BAL_hourly[n+1,y,HPP])))[0][0]
                                        A_BAL_hourly[n+1,y,HPP] = calibrate_area[h_temp,HPP] + calibrate_area[h_temp_upstream,HPP_upstream]
                                    else:
                                        A_BAL_hourly[n+1,y,HPP] = calibrate_area[h_temp,HPP]
                                    
                                    # [calculate] ramp rate restrictions (MW attainable) at next time step (eq. S16)
                                    if n < len(hrs_year) - 1:
                                        if (P_BAL_difference_hourly[n+1,y,HPP] - P_BAL_difference_hourly[n,y,HPP]) < 0:
                                            temp_sgn_turb = 1
                                        else:
                                            temp_sgn_turb = -1
                                        P_BAL_ramp_restr_hourly[n+1,y,HPP] = P_BAL_hydro_flexible_hourly[n,y,HPP] + temp_sgn_turb*P_r_turb[HPP]*dP_ramp_turb[HPP]*mins_hr
                                        if P_BAL_ramp_restr_hourly[n+1,y,HPP] < 0:
                                            P_BAL_ramp_restr_hourly[n+1,y,HPP] = 0
                                        
                                    # [calculate] whether lake levels have dropped so low as to require hydropower curtailment
                                    # [calculate] for small HPPs: use 'RoR' flow component to fill up reservoir in case water levels have dropped below f_restart*V_max
                                    # (see explanation below eq. S33)
                                    if HPP_category[HPP] == 'B':
                                        if V_BAL_hourly[n+1,y,HPP] < f_restart_cumul[HPP]*V_max_cumul[HPP]:
                                            if n < len(hrs_year) - 1:
                                                Q_in_frac_hourly[n+1,y,HPP] = Q_in_frac_hourly[n+1,y,HPP] + Q_in_RoR_hourly[n+1,y,HPP]
                                                Q_in_RoR_hourly[n+1,y,HPP] = 0
                                            elif n == len(hrs_year) - 1 and y < len(simulation_years) - 1:
                                                Q_in_frac_hourly[0,y+1,HPP] = Q_in_frac_hourly[0,y+1,HPP] + Q_in_RoR_hourly[0,y+1,HPP]
                                                Q_in_RoR_hourly[0,y+1,HPP] = 0
                                    
                                    # [calculate] for large and small HPPs: curtail hydropower generation in case water levels have dropped below f_stop*V_max
                                    # (see Note 3.1)
                                    if V_BAL_hourly[n+1,y,HPP] < f_stop_cumul[HPP]*V_max_cumul[HPP]:
                                        if n < len(hrs_year) - 1:
                                            hydro_BAL_curtailment_factor_hourly[n+1,y,HPP] = 0
                                        elif n == len(hrs_year) - 1 and y < len(simulation_years) - 1:
                                            hydro_BAL_curtailment_factor_hourly[0,y+1,HPP] = 0
                                            
                                    # [calculate] restart hydropower generation if reservoir levels have recovered
                                    # (see Note 3.1)
                                    if hydro_BAL_curtailment_factor_hourly[n,y,HPP] == 0 and V_BAL_hourly[n+1,y,HPP] > f_restart_cumul[HPP]*V_max_cumul[HPP]:
                                        if n < len(hrs_year) - 1:
                                            hydro_BAL_curtailment_factor_hourly[n+1,y,HPP] = 1
                                        elif n == len(hrs_year) - 1 and y < len(simulation_years) - 1:
                                            hydro_BAL_curtailment_factor_hourly[0,y+1,HPP] = 1
                                    elif hydro_BAL_curtailment_factor_hourly[n,y,HPP] == 0 and V_BAL_hourly[n+1,y,HPP] <= f_restart_cumul[HPP]*V_max_cumul[HPP]:
                                        if n < len(hrs_year) - 1:
                                            hydro_BAL_curtailment_factor_hourly[n+1,y,HPP] = 0
                                        elif n == len(hrs_year) - 1 and y < len(simulation_years) - 1:
                                            hydro_BAL_curtailment_factor_hourly[0,y+1,HPP] = 0
                                    
                                
                            
                        # [arrange] complete time series of water volume for eq. S20
                        for y in range(len(simulation_years)):
                            V_BAL_hourly[int(hrs_byyear[y]),y,HPP] = np.nan
                        
                        temp_volume_upper_BAL_series = V_BAL_hourly[:, year_calibration_start[HPP] - year_start : year_calibration_end[HPP] - year_start + 1, HPP]
                        temp_volume_upper_BAL_series = (np.transpose(temp_volume_upper_BAL_series)).ravel()
                        temp_volume_upper_BAL_series = temp_volume_upper_BAL_series[np.isfinite(temp_volume_upper_BAL_series)]
                        
                        # [use] calibration series for volume: from CONV as default
                        if force_cascade_outflow[HPP] == 0:
                            temp_volume_upper_CONV_series_calib = V_CONV_hourly[:, year_calibration_start[HPP] - year_start : year_calibration_end[HPP] - year_start + 1, HPP]
                        # [use] calibration series for volume: from downstream BAL/STOR in cascade case
                        if force_cascade_outflow[HPP] == 1:
                            if use_STOR_upstream[HPP] == 0:
                                temp_volume_upper_CONV_series_calib = f_cascade_upstream[HPP_downstream]*V_BAL_hourly[:, year_calibration_start[HPP] - year_start : year_calibration_end[HPP] - year_start + 1, HPP_downstream]
                            if use_STOR_upstream[HPP] == 1:
                                if STOR_break[HPP_upstream] == 0 and option_storage == 1:
                                    temp_volume_upper_CONV_series_calib = f_cascade_upstream[HPP_downstream]*V_STOR_hourly_upper[:, year_calibration_start[HPP] - year_start : year_calibration_end[HPP] - year_start + 1, HPP_downstream]
                                else:
                                    temp_volume_upper_CONV_series_calib = f_cascade_upstream[HPP_downstream]*V_BAL_hourly[:, year_calibration_start[HPP] - year_start : year_calibration_end[HPP] - year_start + 1, HPP_downstream]
                                    if temp_warning_BAL == 0:
                                        print('> Warning: cannot use STOR configuration from downstream - defaulting to BAL. Check use_STOR_upstream parameter.')
                                        temp_warning_BAL = 1
                        
                        temp_volume_upper_CONV_series_calib = (np.transpose(temp_volume_upper_CONV_series_calib)).ravel()
                        temp_volume_upper_CONV_series_calib = temp_volume_upper_CONV_series_calib[np.isfinite(temp_volume_upper_CONV_series_calib)]
                                    
                        # [calculate] deviation between CONV and BAL reservoir dynamics within calibration period (eq. S21)
                        psi_BAL[f] = np.mean(np.abs(temp_volume_upper_BAL_series - temp_volume_upper_CONV_series_calib))/np.mean(temp_volume_upper_CONV_series_calib)
                        
                        # [check] see explanation below eq. S21: if droughts occur in CONV, BAL should have no MORE days of curtailed flow than CONV ...
                        # and curtailed flow should occur in less than 50% of the years in the simulation, so median yearly statistics represent normal operation.
                        if prevent_droughts_increase == 1:
                            if np.nanmin(V_CONV_hourly[:, year_calibration_start[HPP] - year_start : year_calibration_end[HPP] - year_start + 1, HPP]) < f_stop_cumul[HPP]*V_max_cumul[HPP] \
                            and (np.nansum(Q_BAL_out_hourly[:, year_calibration_start[HPP] - year_start : year_calibration_end[HPP] - year_start + 1, HPP] == 0) > np.nansum(Q_CONV_out_hourly[:, year_calibration_start[HPP] - year_start : year_calibration_end[HPP] - year_start + 1, HPP] == 0) \
                            or np.sum(np.sum(Q_BAL_out_hourly[:, year_calibration_start[HPP] - year_start : year_calibration_end[HPP] - year_start + 1, HPP] - Q_in_RoR_hourly[:, year_calibration_start[HPP] - year_start : year_calibration_end[HPP] - year_start + 1, HPP] == 0, axis = 0) > 0) > np.floor((year_calibration_end[HPP] - year_calibration_start[HPP] + 1)/2)):
                                psi_BAL[f] = np.nan
                                # [check] if droughts do not occur in CONV, then neither should they in BAL
                            elif np.nanmin(V_CONV_hourly[:, year_calibration_start[HPP] - year_start : year_calibration_end[HPP] - year_start + 1, HPP]) >= f_stop_cumul[HPP]*V_max_cumul[HPP] and np.nanmin(V_BAL_hourly[:, year_calibration_start[HPP] - year_start : year_calibration_end[HPP] - year_start + 1, HPP]) < f_stop_cumul[HPP]*V_max_cumul[HPP]:
                                psi_BAL[f] = np.nan
                        
                        # [stop] the iteration at the current detail if nan values have been reached at over-withdrawal settings
                        if f == 0:
                            save_minimum_psi_BAL = np.nan
                        if f > 0:
                            if psi_BAL[f] - psi_BAL[f-1] > 0:
                                save_minimum_psi_BAL = psi_BAL[f-1]
                            if psi_BAL[f] > (1 + tolerance_minimum)*save_minimum_psi_BAL:
                                print('f_BAL =', np.around(f_demand_BAL[f], np.max([int(N_refine_BAL[HPP]), 2])), '; obj =', np.around(psi_BAL[f], 3))
                                print('minimum identified...')
                                break
                            if np.isnan(psi_BAL[f]) and ~np.isnan(psi_BAL[f-1]):
                                print('f_BAL =', np.around(f_demand_BAL[f], np.max([int(N_refine_BAL[HPP]), 2])), '; entered infeasible domain')
                                print('minimum identified...')
                                break
                        
                        # [print] objective function
                        print('f_BAL =', np.around(f_demand_BAL[f], np.max([int(N_refine_BAL[HPP]), 2])), '; obj =', np.around(psi_BAL[f], 3))
                    
                    # [identify] minimum in psi (eq. S21)
                    if np.sum(np.isnan(psi_BAL)) == len(psi_BAL) and f_demand_BAL[0] == 0:
                        f_demand_opt_BAL = 0
                        psi_BAL_opt = 0
                        break
                    else:
                        crossing_BAL = np.where(psi_BAL == min(psi_BAL))[0][0]
                        f_demand_opt_BAL = f_demand_BAL[crossing_BAL]
                        psi_BAL_opt = np.abs(psi_BAL[crossing_BAL])
                    
                    # [check] prevent negative results
                    if f_demand_opt_BAL == 0:
                        f_demand_opt_BAL = f_demand_BAL[crossing_BAL + 1]
                        psi_BAL_opt = np.abs(psi_BAL[crossing_BAL + 1])
                        
                    # [check] determine if psi is low enough for this to qualify as optimum solution
                    if psi_BAL_opt < psi_min_threshold:
                        break
                    
                    # [check] if range in which to identify ELCC is adequate
                    if f_demand_opt_BAL == f_demand_BAL[-1] and np.isnan(f_init_BAL_opt[HPP]):
                        print('> Warning: parameter f_init_BAL_end possibly set too low')
                    
                # [initialise] optimal value of total SW power (MWh/year) so that we can calculate optimal c_solar and c_wind (eq. S25)
                E_SW_loop_BAL_opt[HPP] = np.mean(E_hydro_CONV_stable_yearly[:,HPP])*f_demand_opt_BAL
                
                # [reset] N_refine_BAL to its original value
                N_refine_BAL[HPP] = temp_N_refine_BAL
                
                
                ###############################################################
                ############------------ BAL optimised ------------############
                ###############################################################
                
                # [display]
                print('(iii) found optimum BAL solution at f_opt_BAL =', np.around(f_demand_opt_BAL, 2), '- saving all variables')
                f_opt_BAL[HPP] = f_demand_opt_BAL
                
                # [preallocate] to test convergence towards P_stable (see explanation below eq. S19)
                convergence_test_BAL = np.zeros(shape = (X_max))
                
                # [loop] across all simulation years to identify realistic c_solar and c_wind values
                for y in range(len(simulation_years)):
                    
                    # [read] vector with hours in each year
                    hrs_year = range(int(hrs_byyear[y]))
                    
                    # [calculate] determine realistic amount of SW capacity in MW (c_solar, c_wind) corresponding to generation equal to E_SW_loop_BAL
                    E_SW_per_MW_BAL_yearly[y,HPP] = np.sum(c_solar_relative[HPP]*CF_solar_hourly[hrs_year,y,HPP] + c_wind_relative[HPP]*CF_wind_hourly[hrs_year,y,HPP])
                    if c_VRE_corrector[HPP] == 1: c_multiplier_BAL[y,HPP] = E_SW_loop_BAL_opt[HPP]/E_SW_per_MW_BAL_yearly[y,HPP]
                
                # [loop] perform iterations to get converged estimate of P_stable (see explanation below eq. S19)
                for x in range(X_max):
                                            
                    # [calculate] required stable outflow (eq. S14)
                    temp_Q_out_BAL = Q_in_nat_av*np.ones(shape = (len(Q_CONV_stable_hourly),len(Q_CONV_stable_hourly[0])))
                    temp_Q_out_BAL[np.isnan(Q_CONV_stable_hourly[:,:,HPP])] = np.nan
                    Q_BAL_stable_hourly[:,:,HPP] = np.fmax(Q_stable_ratio*temp_Q_out_BAL, Q_out_stable_env_irr_hourly[:,:,HPP])
                    
                    # [initialise] ensure Q_in_frac_hourly and Q_in_RoR_hourly are written correctly at the beginning of each step in the loop
                    Q_in_frac_hourly[:,:,HPP] = Q_in_frac_store[:,:,HPP]
                    Q_in_RoR_hourly[:,:,HPP] = Q_in_RoR_store[:,:,HPP]
                            
                    # [initialise] This variable is equal to unity by default, but set to zero in case of extreme droughts forcing a
                    # temporary curtailment on hydropower generation (Note 3.1)
                    hydro_BAL_curtailment_factor_hourly[:,:,HPP] = 1
                    
                    # [loop] across all simulation years to initialise P_stable (see explanation below eq. S19)
                    for y in range(len(simulation_years)):
                            
                        # [read] vector with hours in each year
                        hrs_year = range(int(hrs_byyear[y]))
        
                        # [initialise] stable hydropower generation P_stable in MW (see explanation below eq. S19)
                        # use estimate P_stable,BAL = (1 - C_OR)*P_stable,CONV as initial guess
                        if x == 0:
                            P_BAL_inflexible_hourly[hrs_year,y,HPP] = (np.mean(c_multiplier_BAL[:,HPP])*c_solar_relative[HPP]*CF_solar_hourly[hrs_year,y,HPP] + np.mean(c_multiplier_BAL[:,HPP])*c_wind_relative[HPP]*CF_wind_hourly[hrs_year,y,HPP] + Q_stable_ratio*np.nanmean(P_CONV_hydro_stable_hourly[:,:,HPP]))
                        elif x > 0:
                            # use estimate P_stable,BAL from previous iteration
                            P_BAL_inflexible_hourly[hrs_year,y,HPP] = (np.mean(c_multiplier_BAL[:,HPP])*c_solar_relative[HPP]*CF_solar_hourly[hrs_year,y,HPP] + np.mean(c_multiplier_BAL[:,HPP])*c_wind_relative[HPP]*CF_wind_hourly[hrs_year,y,HPP] + P_BAL_hydro_stable_hourly[hrs_year,y,HPP])
                        
                        # [calculate] total solar and wind power generation by hour (eq. S12)
                        if y >= year_operation_start[HPP] - year_start and y < year_operation_end[HPP] - year_start + 1:
                            P_BAL_solar_hourly[hrs_year,y,HPP] = np.mean(c_multiplier_BAL[:,HPP])*c_solar_relative[HPP]*CF_solar_hourly[hrs_year,y,HPP]
                            P_BAL_wind_hourly[hrs_year,y,HPP] = np.mean(c_multiplier_BAL[:,HPP])*c_wind_relative[HPP]*CF_wind_hourly[hrs_year,y,HPP]
                        
                    # [calculate] P_load according to constraints on overproduction (eq. S11)
                    if c_VRE_corrector[HPP] == 1:
                        P_load_BAL = np.nanpercentile(P_BAL_inflexible_hourly[:,:,HPP],f_size[HPP])
                    # [set] dummy P_load in case of no-VRE simulations (overproduction does not apply here) (eq. S43)
                    if c_VRE_corrector[HPP] == 0:
                        P_load_BAL = P_r_turb[HPP]*f_demand_opt_BAL*f_reg[HPP]
        
                    # [loop] across all simulation years to perform optimization
                    for y in range(len(simulation_years)):
                        
                        # [read] vector with hours in each year
                        hrs_year = range(int(hrs_byyear[y]))
                        
                        # [calculate] hourly load time series in MW (eq. S10)
                        L_BAL_hourly[hrs_year,y,HPP] = P_load_BAL*L_norm[hrs_year,y,HPP]
                        
                        # [calculate] load difference P_d (eq. S9)
                        P_BAL_difference_hourly[hrs_year,y,HPP] = P_BAL_inflexible_hourly[hrs_year,y,HPP] - L_BAL_hourly[hrs_year,y,HPP]
                        
                        # [initialise] initial values of volume (m^3), area (m^2), hydraulic head (m) and ramp restrictions (MW/hr) for each simulation year
                        if y == np.min([year_calibration_start[HPP], year_operation_start[HPP]]) - year_start:
                            
                            V_BAL_hourly[0,y,HPP] = V_CONV_hourly[0,y,HPP]
                            A_BAL_hourly[0,y,HPP] = A_CONV_hourly[0,y,HPP]
                            h_BAL_hourly[0,y,HPP] = h_CONV_hourly[0,y,HPP]
                            
                            # [calculate] ramping constraint (eq. S16)
                            temp_sgn_turb = 1
                            P_BAL_ramp_restr_hourly[0,y,HPP] = P_r_turb[HPP]*dP_ramp_turb[HPP]*mins_hr
                                                        
                        elif y > np.min([year_calibration_start[HPP], year_operation_start[HPP]]) - year_start and y < np.max([year_calibration_end[HPP], year_operation_end[HPP]]) - year_start + 1:
                            
                            temp = V_BAL_hourly[:,y-1,HPP]
                            temp = temp[np.isfinite(temp)]
                            V_BAL_hourly[0,y,HPP] = temp[-1]
            
                            temp = A_BAL_hourly[:,y-1,HPP]
                            temp = temp[np.isfinite(temp)]
                            A_BAL_hourly[0,y,HPP] = temp[-1]
            
                            temp = h_BAL_hourly[:,y-1,HPP]
                            temp = temp[np.isfinite(temp)]
                            h_BAL_hourly[0,y,HPP] = temp[-1]
                            
                            
                            # [calculate] ramping constraint (eq. S16)
                            temp = P_BAL_hydro_flexible_hourly[:,y-1,HPP]
                            temp = temp[np.isfinite(temp)]
                            temp_P_difference = P_BAL_difference_hourly[:,y-1,HPP]
                            temp_P_difference = temp_P_difference[np.isfinite(temp_P_difference)]
                            # [calculate] whether ramping up (temp_sgn = 1) or down (temp_sgn = -1)
                            if P_BAL_difference_hourly[0,y,HPP] - temp_P_difference[-1] < 0:
                                temp_sgn_turb = 1
                            else:
                                temp_sgn_turb = -1
                            P_BAL_ramp_restr_hourly[0,y,HPP] = temp[-1] + temp_sgn_turb*P_r_turb[HPP]*dP_ramp_turb[HPP]*mins_hr
                            if P_BAL_ramp_restr_hourly[0,y,HPP] < 0:
                                P_BAL_ramp_restr_hourly[0,y,HPP] = 0
                                
                        else:
                            
                            # [parse] unphysical values for years outside calibration and operation period, to be converted to nan later
                            V_BAL_hourly[hrs_year,y,HPP] = -1
                            A_BAL_hourly[hrs_year,y,HPP] = -1
                            h_BAL_hourly[hrs_year,y,HPP] = -1
                            continue
                            
                        # [loop] over all time steps in each simulation year to calculate reservoir dynamics and hydropower generation
                        for n in hrs_year:
                            
                            # [check] stable outflow is reduced to zero in case of droughts
                            Q_BAL_stable_hourly[n,y,HPP] = Q_BAL_stable_hourly[n,y,HPP] * hydro_BAL_curtailment_factor_hourly[n,y,HPP]
                            
                            # [initialise] first guess for turbine efficiency
                            eta_flow = 1
                            
                            # [iterate] to make flow-based efficiency explicit
                            for z in range(Z_max + 1):
                                                             
                                # [calculate] stable hydropower generation in MW (eq. S15)
                                P_BAL_hydro_stable_hourly[n,y,HPP] = np.min([Q_BAL_stable_hourly[n,y,HPP], Q_max_turb[HPP]])*eta_turb[HPP]*eta_flow*rho*g*h_BAL_hourly[n,y,HPP]/10**6
                                
                                # [calculate] flexible hydropower generation in MW (eq. S16 & S17)
                                if P_BAL_difference_hourly[n,y,HPP] < 0:
                                    Q_BAL_pot_turb_flexible[n,y,HPP] = np.max([0, Q_max_turb[HPP] - Q_BAL_stable_hourly[n,y,HPP]]) * hydro_BAL_curtailment_factor_hourly[n,y,HPP]
                                    # [calculate] if ramping up
                                    if temp_sgn_turb == 1:
                                        P_BAL_hydro_flexible_hourly[n,y,HPP] = np.min([Q_BAL_pot_turb_flexible[n,y,HPP]*eta_turb[HPP]*eta_flow*rho*g*h_BAL_hourly[n,y,HPP]/10**6, np.min([np.abs(P_BAL_difference_hourly[n,y,HPP]), P_BAL_ramp_restr_hourly[n,y,HPP]]), P_r_turb[HPP] - P_BAL_hydro_stable_hourly[n,y,HPP] ])
                                    # [calculate] if ramping down
                                    elif temp_sgn_turb == -1:
                                        P_BAL_hydro_flexible_hourly[n,y,HPP] = np.min([Q_BAL_pot_turb_flexible[n,y,HPP]*eta_turb[HPP]*eta_flow*rho*g*h_BAL_hourly[n,y,HPP]/10**6, np.max([np.abs(P_BAL_difference_hourly[n,y,HPP]), P_BAL_ramp_restr_hourly[n,y,HPP]]), P_r_turb[HPP] - P_BAL_hydro_stable_hourly[n,y,HPP] ])
                                    
                                # [check] flexible hydropower generation is zero when P_d >= 0 (eq. S16)
                                if P_BAL_difference_hourly[n,y,HPP] >= 0:
                                    P_BAL_hydro_flexible_hourly[n,y,HPP] = 0
                              
                                # [calculate] flexible turbined flow in m^3/s (eq. S18)
                                if h_BAL_hourly[n,y,HPP] > 0:
                                    Q_BAL_flexible_hourly[n,y,HPP] = np.nanmin([Q_BAL_pot_turb_flexible[n,y,HPP], P_BAL_hydro_flexible_hourly[n,y,HPP]/(eta_turb[HPP]*eta_flow*rho*g*h_BAL_hourly[n,y,HPP])*10**6])
                                else:
                                    # [check] cannot be negative
                                    h_BAL_hourly[n,y,HPP] = 0
                                    Q_BAL_flexible_hourly[n,y,HPP] = 0
                                
                                # [calculate] hydropower generation from RoR flow component in MW (eq. S32)
                                P_BAL_hydro_RoR_hourly[n,y,HPP] = np.max([np.min([np.min([Q_in_RoR_hourly[n,y,HPP], np.max([0, Q_max_turb[HPP] - Q_BAL_stable_hourly[n,y,HPP] - Q_BAL_flexible_hourly[n,y,HPP]]) ])*eta_turb[HPP]*eta_flow*rho*g*h_BAL_hourly[n,y,HPP]/10**6, P_r_turb[HPP] - P_BAL_hydro_stable_hourly[n,y,HPP] - P_BAL_hydro_flexible_hourly[n,y,HPP]]), 0])
                                
                                # [set] eta_flow for next loop iteration
                                if str(HPP_name_data_efficiency[0]) == 'nan':
                                    break
                                else:
                                    # [calculate] total turbined outflow for efficiency estimation
                                    Qtot = Q_BAL_stable_hourly[n,y,HPP] + Q_BAL_flexible_hourly[n,y,HPP] + np.min([Q_in_RoR_hourly[n,y,HPP], np.max([0, Q_max_turb[HPP] - Q_BAL_stable_hourly[n,y,HPP] - Q_BAL_flexible_hourly[n,y,HPP]]) ])
                                    eta_flow = turbine_efficiency(Qtot, calibrate_flowrate[:,HPP], calibrate_efficiency[:,HPP], no_turbines[HPP], Q_max_turb[HPP], min_load_turbine[HPP])
                                    
                            
                            # [calculate] spilling component in m^3/s (eq. S19)
                            if V_BAL_hourly[n,y,HPP]/V_max_cumul[HPP] < f_spill[HPP]:
                                Q_BAL_spill_hourly[n,y,HPP] = 0
                            else:
                                Q_BAL_spill_hourly[n,y,HPP] = (Q_in_frac_hourly[n,y,HPP] + (precipitation_flux_hourly[n,y,HPP] - evaporation_flux_hourly[n,y,HPP])*A_BAL_hourly[n,y,HPP]/rho)*(1 + mu[HPP]) - Q_BAL_stable_hourly[n,y,HPP] - Q_BAL_flexible_hourly[n,y,HPP]
                            # [check] spilling component cannot be negative (eq. S7)
                            if Q_BAL_spill_hourly[n,y,HPP] < 0:
                                Q_BAL_spill_hourly[n,y,HPP] = 0
                            
                            # [calculate] total net outflow in m^3/s (eq. S2)
                            Q_BAL_out_hourly[n,y,HPP] = Q_BAL_stable_hourly[n,y,HPP] + Q_BAL_flexible_hourly[n,y,HPP] + Q_BAL_spill_hourly[n,y,HPP] + Q_in_RoR_hourly[n,y,HPP]
        
                            # [calculate] reservoir volume in m^3 at next time step (eq. S3, S31)
                            V_BAL_hourly[n+1,y,HPP] = V_BAL_hourly[n,y,HPP] + (Q_in_frac_hourly[n,y,HPP] - Q_BAL_stable_hourly[n,y,HPP] - Q_BAL_flexible_hourly[n,y,HPP] - Q_BAL_spill_hourly[n,y,HPP] + (precipitation_flux_hourly[n,y,HPP] - evaporation_flux_hourly[n,y,HPP])*A_BAL_hourly[n,y,HPP]/rho)*secs_hr
                            
                            # [check] prevent unreal values when lake levels drop low
                            if V_BAL_hourly[n+1,y,HPP] < 0:
                                Q_BAL_stable_hourly[n,y,HPP] = 0
                                P_BAL_hydro_stable_hourly[n,y,HPP] = 0
                                Q_BAL_flexible_hourly[n,y,HPP] = 0
                                P_BAL_hydro_flexible_hourly[n,y,HPP] = 0
                                Q_BAL_out_hourly[n,y,HPP] = Q_BAL_stable_hourly[n,y,HPP] + Q_BAL_flexible_hourly[n,y,HPP] + Q_BAL_spill_hourly[n,y,HPP] + Q_in_RoR_hourly[n,y,HPP]
                                A_BAL_hourly[n,y,HPP] = 0
                                V_BAL_hourly[n+1,y,HPP] = V_BAL_hourly[n,y,HPP] + (Q_in_frac_hourly[n,y,HPP] - Q_BAL_stable_hourly[n,y,HPP] - Q_BAL_flexible_hourly[n,y,HPP] - Q_BAL_spill_hourly[n,y,HPP] + (precipitation_flux_hourly[n,y,HPP] - evaporation_flux_hourly[n,y,HPP])*A_BAL_hourly[n,y,HPP]/rho)*secs_hr
                                
                            # [calculate] reservoir lake area in m^2 and hydraulic head in m from bathymetric relationship
                            h_temp = np.where(abs(calibrate_volume[:,HPP] - f_cascade_downstream[HPP]*V_BAL_hourly[n+1,y,HPP]) == min(abs(calibrate_volume[:,HPP] - f_cascade_downstream[HPP]*V_BAL_hourly[n+1,y,HPP])))[0][0]
                            h_BAL_hourly[n+1,y,HPP] = calibrate_head[h_temp,HPP]
                            # [calculate] overall surface area (cumulative in case of cascade)
                            if cascade_bool[HPP] == 1:
                                h_temp_upstream = np.where(abs(calibrate_volume[:,HPP_upstream] - f_cascade_upstream[HPP]*V_BAL_hourly[n+1,y,HPP]) == min(abs(calibrate_volume[:,HPP_upstream] - f_cascade_upstream[HPP]*V_BAL_hourly[n+1,y,HPP])))[0][0]
                                A_BAL_hourly[n+1,y,HPP] = calibrate_area[h_temp,HPP] + calibrate_area[h_temp_upstream,HPP_upstream]
                            else:
                                A_BAL_hourly[n+1,y,HPP] = calibrate_area[h_temp,HPP]
                            
                            # [calculate] ramp rate restrictions (MW attainable) at next time step (eq. S16)
                            if n < len(hrs_year) - 1:
                                if (P_BAL_difference_hourly[n+1,y,HPP] - P_BAL_difference_hourly[n,y,HPP]) < 0:
                                    temp_sgn_turb = 1
                                else:
                                    temp_sgn_turb = -1
                                P_BAL_ramp_restr_hourly[n+1,y,HPP] = P_BAL_hydro_flexible_hourly[n,y,HPP] + temp_sgn_turb*P_r_turb[HPP]*dP_ramp_turb[HPP]*mins_hr
                                if P_BAL_ramp_restr_hourly[n+1,y,HPP] < 0:
                                    P_BAL_ramp_restr_hourly[n+1,y,HPP] = 0
                                
                            # [calculate] whether lake levels have dropped so low as to require hydropower curtailment
                            # [calculate] for small HPPs: use 'RoR' flow component to fill up reservoir in case water levels have dropped below f_restart*V_max
                            # (see explanation below eq. S33)
                            if HPP_category[HPP] == 'B':
                                if V_BAL_hourly[n+1,y,HPP] < f_restart_cumul[HPP]*V_max_cumul[HPP]:
                                    if n < len(hrs_year) - 1:
                                        Q_in_frac_hourly[n+1,y,HPP] = Q_in_frac_hourly[n+1,y,HPP] + Q_in_RoR_hourly[n+1,y,HPP]
                                        Q_in_RoR_hourly[n+1,y,HPP] = 0
                                    elif n == len(hrs_year) - 1 and y < len(simulation_years) - 1:
                                        Q_in_frac_hourly[0,y+1,HPP] = Q_in_frac_hourly[0,y+1,HPP] + Q_in_RoR_hourly[0,y+1,HPP]
                                        Q_in_RoR_hourly[0,y+1,HPP] = 0
                            
                            # [calculate] for large and small HPPs: curtail hydropower generation in case water levels have dropped below f_stop*V_max
                            # (see Note 3.1)
                            if V_BAL_hourly[n+1,y,HPP] < f_stop_cumul[HPP]*V_max_cumul[HPP]:
                                if n < len(hrs_year) - 1:
                                    hydro_BAL_curtailment_factor_hourly[n+1,y,HPP] = 0
                                elif n == len(hrs_year) - 1 and y < len(simulation_years) - 1:
                                    hydro_BAL_curtailment_factor_hourly[0,y+1,HPP] = 0
                                    
                            # [calculate] restart hydropower generation if reservoir levels have recovered
                            # (see Note 3.1)
                            if hydro_BAL_curtailment_factor_hourly[n,y,HPP] == 0 and V_BAL_hourly[n+1,y,HPP] > f_restart_cumul[HPP]*V_max_cumul[HPP]:
                                if n < len(hrs_year) - 1:
                                    hydro_BAL_curtailment_factor_hourly[n+1,y,HPP] = 1
                                elif n == len(hrs_year) - 1 and y < len(simulation_years) - 1:
                                    hydro_BAL_curtailment_factor_hourly[0,y+1,HPP] = 1
                            elif hydro_BAL_curtailment_factor_hourly[n,y,HPP] == 0 and V_BAL_hourly[n+1,y,HPP] <= f_restart_cumul[HPP]*V_max_cumul[HPP]:
                                if n < len(hrs_year) - 1:
                                    hydro_BAL_curtailment_factor_hourly[n+1,y,HPP] = 0
                                elif n == len(hrs_year) - 1 and y < len(simulation_years) - 1:
                                    hydro_BAL_curtailment_factor_hourly[0,y+1,HPP] = 0
                                    
                            
                        
                        ##### IDENTIFY YEARLY ELCC #####
                        
                        # [suppress] warnings of empty slices in case all-nan slices encountered
                        with warnings.catch_warnings():
                            warnings.simplefilter('ignore', category = RuntimeWarning)
        
                            # [calculate] total supplied HSW generation under optimal BAL solution
                            total_power_supply_BAL = P_BAL_hydro_stable_hourly[hrs_year,y,HPP] + P_BAL_hydro_flexible_hourly[hrs_year,y,HPP] + np.mean(c_multiplier_BAL[:,HPP])*c_solar_relative[HPP]*CF_solar_hourly[hrs_year,y,HPP] + np.mean(c_multiplier_BAL[:,HPP])*c_wind_relative[HPP]*CF_wind_hourly[hrs_year,y,HPP]
                            N_power_supply_BAL = int(np.ceil(np.max(total_power_supply_BAL)))
            
                            # [preallocate] range in which to identify ELCC
                            P_followed_BAL_range[y,:,HPP] = np.linspace(0,N_power_supply_BAL,N_ELCC)
                            power_unmet_BAL = np.zeros(shape = N_ELCC)
                            
                            # [loop] to identify ELCC under optimal BAL solution
                            for n in range(N_ELCC):
                                temp = total_power_supply_BAL - P_followed_BAL_range[y,n,HPP]*L_norm[hrs_year,y,HPP]
                                if np.abs(np.mean(temp[temp<=0])) > 0:
                                    power_unmet_BAL[n] = np.abs(np.sum(temp[temp<=0]))/np.sum(P_followed_BAL_range[y,n,HPP]*L_norm[hrs_year,y,HPP])
                            
                            # [identify] total P_followed given the constraint LOEE_allowed (default zero)
                            N_demand_covered_BAL_temp = np.where(power_unmet_BAL[power_unmet_BAL != np.inf] > LOEE_allowed)[0][0]
                            if N_demand_covered_BAL_temp.size == 0 or N_demand_covered_BAL_temp == 0:
                                P_followed_BAL_index[y,HPP] = 0
                            else:
                                P_followed_BAL_index[y,HPP] = N_demand_covered_BAL_temp
                            
                            # [identify] hourly time series of L_followed (MW) (eq. S23)
                            L_followed_BAL_hourly[hrs_year,y,HPP] = P_followed_BAL_range[y,int(P_followed_BAL_index[y,HPP]),HPP]*L_norm[hrs_year,y,HPP]
            
                            # [calculate] difference between ELCC and total HSW generated (excl. RoR component) to obtain Residual Load Duration Curve (RLDC) (eq. S22)
                            L_res_BAL_hourly[hrs_year,y,HPP] = L_followed_BAL_hourly[hrs_year,y,HPP] - total_power_supply_BAL
                            
                            # [arrange] mean fraction of unmet load by month
                            for m in range(months_yr):
                                temp1 = L_res_BAL_hourly[int(positions[m,y]):int(positions[m+1,y]),y,HPP]
                                temp2 = L_followed_BAL_hourly[int(positions[m,y]):int(positions[m+1,y]),y,HPP]
                                L_unmet_BAL_frac_bymonth[m,y,HPP] = np.sum(temp1[temp1>0])/np.sum(temp2)
                            
                        
                    # [check] to check convergence of solution towards P_stable
                    convergence_test_BAL[x] = np.nanmean(P_BAL_hydro_stable_hourly[:,:,HPP])
                
                
                # [arrange] complete time series of water volume, area and levels
                for y in range(len(simulation_years)): 
                    V_BAL_hourly[int(hrs_byyear[y]),y,HPP] = np.nan
                    A_BAL_hourly[int(hrs_byyear[y]),y,HPP] = np.nan
                    h_BAL_hourly[int(hrs_byyear[y]),y,HPP] = np.nan
                    
                temp_volume_upper_BAL_series = V_BAL_hourly[:,:,HPP]
                temp_volume_upper_BAL_series = (np.transpose(temp_volume_upper_BAL_series)).ravel()
                temp_volume_upper_BAL_series = temp_volume_upper_BAL_series[np.isfinite(temp_volume_upper_BAL_series)]
                temp_volume_upper_BAL_series[temp_volume_upper_BAL_series == -1] = np.nan
                V_BAL_hourly[:,:,HPP][V_BAL_hourly[:,:,HPP] == -1] = np.nan
                V_BAL_series_hourly[:,HPP] = temp_volume_upper_BAL_series
                
                temp_area_BAL_series = A_BAL_hourly[:,:,HPP]
                temp_area_BAL_series = (np.transpose(temp_area_BAL_series)).ravel()
                temp_area_BAL_series = temp_area_BAL_series[np.isfinite(temp_area_BAL_series)]
                temp_area_BAL_series[temp_area_BAL_series == -1] = np.nan
                A_BAL_hourly[:,:,HPP][A_BAL_hourly[:,:,HPP] == -1] = np.nan
                A_BAL_series_hourly[:,HPP] = temp_area_BAL_series
                
                temp_head_BAL_series = h_BAL_hourly[:,:,HPP]
                temp_head_BAL_series = (np.transpose(temp_head_BAL_series)).ravel()
                temp_head_BAL_series = temp_head_BAL_series[np.isfinite(temp_head_BAL_series)]
                temp_head_BAL_series[temp_head_BAL_series == -1] = np.nan
                h_BAL_hourly[:,:,HPP][h_BAL_hourly[:,:,HPP] == -1] = np.nan
                h_BAL_series_hourly[:,HPP] = temp_head_BAL_series
                
                # [display] once BAL simulation is complete
                print('done')
                
                
                # [calculate] percentage of time in which this operation fails
                number_zeros = np.size(hydro_BAL_curtailment_factor_hourly[:,:,HPP]) - np.count_nonzero(hydro_BAL_curtailment_factor_hourly[:,:,HPP])
                fraction_outage_BAL[HPP] = number_zeros/np.sum(~np.isnan(Q_CONV_out_hourly[:,:,HPP]))
                
                # [warning] in case hydropower curtailment occurs, let user know about possibility to resimulate with lower f_reg
                if fraction_outage_BAL[HPP] > 0:
                    print('> Warning: BAL operation may fail in dry periods with failure rate =', np.around(100*fraction_outage_BAL[HPP],2), '%. To improve, try reducing f_reg =', np.min([np.around(f_reg[HPP], 2), 1]), 'and/or set prevent_droughts_increase = 1.')
                    
                # [calculate] percentage of flow in which this operation leads to spilling
                fraction_overflow_BAL[HPP] = np.nanmean(Q_BAL_spill_hourly[:,:,HPP])/np.nanmean(Q_in_nat_hourly[:,:,HPP])
                    
                if fraction_overflow_BAL[HPP] > 0:
                    print('> Note: Average spilling in BAL equal to', np.around(100*fraction_overflow_BAL[HPP],2), '% of average inflow.')
                    
                
                ###############################################################
                ############------ CHECK NEED TO RESIMULATE -------############
                ###############################################################
                
                # [calculate] turbine exhaustion factor k_turb in BAL (eq. S28)
                k_turb_hourly_BAL[:,:,HPP] = (Q_BAL_stable_hourly[:,:,HPP] + Q_BAL_flexible_hourly[:,:,HPP])/Q_max_turb[HPP]
                
                # [check] if criterion on k_turb is met for BAL, wrap up simulation and write data
                if np.nanmedian(np.nanpercentile(k_turb_hourly_BAL[:, year_calibration_start[HPP] - year_start : year_calibration_end[HPP] - year_start, HPP], k_turb_saturation, 0)) < 1:
                    break
                else:
                    # [display] in case k_turb criterion was not met (eq. S28)
                    print('> Requires resimulating at lower C_OR...')
            
            
            
            ###############################################################
            ############----------- STOR iterations -----------############
            ###############################################################
                
            # [initialise] STOR scenario is only relevant for large HPPs
            if HPP_category[HPP] == 'B' and option_storage == 1:
                STOR_break[HPP] = 1
                print('> STOR not simulated as reservoir is small compared to inflow')
            elif option_storage == 0:
                STOR_break[HPP] = 1
            
            # [check] start loop if STOR scenario could be an option (0 = yes, 1 = no)
            if STOR_break[HPP] == 0:
                
                # [display] start of iterations to find optimal solution for STOR operation
                print('(iv) finding optimal STOR solution')
                
                # [set] variable to skip optimisation (yes/no)
                temp_skip_optimisation = 0
                
                for q in range(len(C_OR_range_STOR)):
                
                    # [calculate] ratio of stable to average total outflow (see eq. S14)
                    Q_stable_ratio = 1 - C_OR_range_STOR[q]
            
                    # [display] refinement step in STOR simulation
                    print('Reservoir operating reserve = ', np.round(100*C_OR_range_STOR[q], decimals = 1), '%')
                    
                    # [check] if optimality parameter known from previous simulation, skip optimisation
                    if ~np.isnan(f_init_STOR_opt[HPP]) and q == 0:
                        temp_skip_optimisation = 1
                        temp_N_refine_STOR = N_refine_STOR[HPP]
                        N_refine_STOR[HPP] = 1
                        print('skipping optimisation - using user-specified optimum directly')
                    elif ~np.isnan(f_init_STOR_opt[HPP]) and q != 0:
                        temp_skip_optimisation = 0
                        N_refine_STOR[HPP] = temp_N_refine_STOR
                    
                    # [loop] across refinement steps to increase accuracy
                    for n_refiner_STOR in range(int(N_refine_STOR[HPP])):
                        
                        # [check] if instructed to skip optimisation
                        if temp_skip_optimisation == 1:
                            # [set] aforementioned optimality parameter directly
                            f_demand_opt_STOR = f_init_STOR_opt[HPP]
                            continue
                        
                        # [initialise] range for current refinement step; each step increases accuracy by one digit
                        if np.isnan(f_init_STOR_opt[HPP]):
                            if n_refiner_STOR == 0:
                                f_demand_STOR_start = f_init_STOR_start[HPP]
                                f_demand_STOR_step = f_init_STOR_step[HPP]
                                f_demand_STOR_end = f_init_STOR_end[HPP]
                            elif n_refiner_STOR > 0:
                                f_demand_STOR_start = f_demand_opt_STOR - f_demand_STOR_step
                                f_demand_STOR_end = f_demand_opt_STOR + f_demand_STOR_step
                                f_demand_STOR_step = f_demand_STOR_step/10
                        
                        f_demand_STOR = np.arange(f_demand_STOR_start, f_demand_STOR_end + f_demand_STOR_step, f_demand_STOR_step)
            
                        # [preallocate] psi (eq. S21)
                        psi_STOR = np.full([len(f_demand_STOR)], np.nan)
                        
                        
                        # [loop] to find optimal values of E_solar and E_wind (eq. S25) by locating minimum in psi (eq. S22)
                        for f in range(len(f_demand_STOR)):
                            
                            # [display] progress within each refinement step in STOR simulation
                            print('refinement step', n_refiner_STOR + 1, '/', int(N_refine_STOR[HPP]), '> scanning:', np.floor(100*(f + 1)/len(f_demand_STOR)), '%')
            
                            # [initialise] realistic value of total SW power (MWh/year) so that we can loop over realistic values of c_solar and c_wind (eq. S25)
                            E_SW_loop_STOR = np.mean(E_hydro_CONV_stable_yearly[:,HPP])*f_demand_STOR[f]*np.ones(shape = (len(E_hydro_CONV_stable_yearly[:,HPP])))
                            
                            # [preallocate] stable hydropower generation P_stable in MW (see explanation below eq. S19)
                            P_STOR_hydro_stable_hourly[:,:,HPP] = np.nan
                            
                            # [loop] across all simulation years to identify realistic c_solar and c_wind values
                            for y in range(len(simulation_years)):
            
                                # [read] vector with hours in each year
                                hrs_year = range(int(hrs_byyear[y]))
                                
                                # [calculate] determine realistic amount of SW capacity in MW (c_solar, c_wind) corresponding to generation equal to E_SW_loop_STOR
                                E_SW_per_MW_STOR_yearly[y,HPP] = np.sum(c_solar_relative[HPP]*CF_solar_hourly[hrs_year,y,HPP] + c_wind_relative[HPP]*CF_wind_hourly[hrs_year,y,HPP])
                                if c_VRE_corrector[HPP] == 1: c_multiplier_STOR[y,HPP] = E_SW_loop_STOR[y]/E_SW_per_MW_STOR_yearly[y,HPP]
                                
                            # [loop] perform iterations to get converged estimate of P_stable (see explanation below eq. S19)
                            for x in range(X_max):
                                                
                                # [calculate] required stable outflow (eq. S14)
                                temp_Q_out_STOR = Q_in_nat_av*np.ones(shape = (len(Q_CONV_stable_hourly),len(Q_CONV_stable_hourly[0])))
                                temp_Q_out_STOR[np.isnan(Q_CONV_stable_hourly[:,:,HPP])] = np.nan
                                Q_STOR_stable_hourly[:,:,HPP] = np.fmax(Q_stable_ratio*temp_Q_out_STOR, Q_out_stable_env_irr_hourly[:,:,HPP])
                                
                                # [initialise] This variable is equal to unity by default, but set to zero in case of extreme droughts forcing a
                                # temporary curtailment on hydropower generation (Note 3.1)
                                hydro_STOR_curtailment_factor_hourly[:,:,HPP] = 1
            
                                # [loop] across all simulation years to initialise P_stable (see explanation below eq. S19)
                                for y in range(len(simulation_years)):
                                
                                    # [read] vector with hours in each year
                                    hrs_year = range(int(hrs_byyear[y]))
            
                                    # [initialise] stable hydropower generation P_stable in MW (see explanation below eq. S19)
                                    # use estimate P_stable,STOR = (1 - C_OR)*P_stable,CONV as initial guess
                                    if x == 0:
                                        P_STOR_inflexible_hourly[hrs_year,y,HPP] = (np.mean(c_multiplier_STOR[:,HPP])*c_solar_relative[HPP]*CF_solar_hourly[hrs_year,y,HPP] + np.mean(c_multiplier_STOR[:,HPP])*c_wind_relative[HPP]*CF_wind_hourly[hrs_year,y,HPP] + Q_stable_ratio*np.nanmean(P_CONV_hydro_stable_hourly[:,:,HPP]))
                                    elif x > 0:
                                        # use estimate P_stable,STOR from previous iteration
                                        P_STOR_inflexible_hourly[hrs_year,y,HPP] = (np.mean(c_multiplier_STOR[:,HPP])*c_solar_relative[HPP]*CF_solar_hourly[hrs_year,y,HPP] + np.mean(c_multiplier_STOR[:,HPP])*c_wind_relative[HPP]*CF_wind_hourly[hrs_year,y,HPP] + P_STOR_hydro_stable_hourly[hrs_year,y,HPP])
                                    
                                # [calculate] P_load according to constraints on overproduction (eq. S11)
                                if c_VRE_corrector[HPP] == 1:
                                    P_load_STOR = np.nanpercentile(P_STOR_inflexible_hourly[:,:,HPP],f_size[HPP])
                                # [set] dummy P_load in case of no-VRE simulations (overproduction does not apply here) (eq. S43)
                                if c_VRE_corrector[HPP] == 0:
                                    P_load_STOR = P_r_turb[HPP]*f_demand_STOR[f]*f_reg[HPP]
                                
                                # [loop] across all simulation years to perform optimization
                                for y in range(len(simulation_years)):
                                    
                                    # [read] vector with hours in each year
                                    hrs_year = range(int(hrs_byyear[y]))
                                    
                                    # [calculate] hourly load time series in MW (eq. S10)
                                    L_STOR_hourly[hrs_year,y,HPP] = P_load_STOR*L_norm[hrs_year,y,HPP]
                                    
                                    # [calculate] load difference P_d (eq. S9)
                                    P_STOR_difference_hourly[hrs_year,y,HPP] = P_STOR_inflexible_hourly[hrs_year,y,HPP] - L_STOR_hourly[hrs_year,y,HPP]
                                    
                                    # [initialise] initial values of volume (m^3), area (m^2), hydraulic head (m) and ramp restrictions (MW/hr) for each simulation year
                                    if y == np.min([year_calibration_start[HPP], year_operation_start[HPP]]) - year_start:
                                        
                                        V_STOR_hourly_upper[0,y,HPP] = V_CONV_hourly[0,y,HPP]
                                        V_STOR_hourly_lower[0,y,HPP] = V_lower_max[HPP]*V_lower_initial_frac[HPP]
                                        A_STOR_hourly_upper[0,y,HPP] = A_CONV_hourly[0,y,HPP]
                                        h_STOR_hourly[0,y,HPP] = h_CONV_hourly[0,y,HPP]
                                        
                                        # [calculate] ramping constraint (eq. S16)
                                        temp_sgn_turb = 1
                                        P_STOR_ramp_restr_hourly[0,y,HPP] = P_r_turb[HPP]*dP_ramp_turb[HPP]*mins_hr
                                        
                                        # [calculate] ramping constraint for pump (eq. S37)
                                        temp_sgn_pump = 1
                                        P_STOR_ramp_restr_pump_hourly[0,y,HPP] = P_r_pump[HPP]*dP_ramp_pump[HPP]*mins_hr
                                                                    
                                    elif y > np.min([year_calibration_start[HPP], year_operation_start[HPP]]) - year_start and y < np.max([year_calibration_end[HPP], year_operation_end[HPP]]) - year_start + 1:
                                        
                                        temp = V_STOR_hourly_upper[:,y-1,HPP]
                                        temp = temp[np.isfinite(temp)]
                                        V_STOR_hourly_upper[0,y,HPP] = temp[-1]
                                        
                                        temp = V_STOR_hourly_lower[:,y-1,HPP]
                                        temp = temp[np.isfinite(temp)]
                                        V_STOR_hourly_lower[0,y,HPP] = temp[-1]
                        
                                        temp = A_STOR_hourly_upper[:,y-1,HPP]
                                        temp = temp[np.isfinite(temp)]
                                        A_STOR_hourly_upper[0,y,HPP] = temp[-1]
                        
                                        temp = h_STOR_hourly[:,y-1,HPP]
                                        temp = temp[np.isfinite(temp)]
                                        h_STOR_hourly[0,y,HPP] = temp[-1]
                                        
                                        
                                        # [calculate] ramping constraint (eq. S16)
                                        temp = P_STOR_hydro_flexible_hourly[:,y-1,HPP]
                                        temp = temp[np.isfinite(temp)]
                                        temp_P_difference = P_STOR_difference_hourly[:,y-1,HPP]
                                        temp_P_difference = temp_P_difference[np.isfinite(temp_P_difference)]
                                        # [calculate] whether ramping up (temp_sgn = 1) or down (temp_sgn = -1)
                                        if P_STOR_difference_hourly[0,y,HPP] - temp_P_difference[-1] < 0:
                                            temp_sgn_turb = 1
                                        else:
                                            temp_sgn_turb = -1
                                        P_STOR_ramp_restr_hourly[0,y,HPP] = temp[-1] + temp_sgn_turb*P_r_turb[HPP]*dP_ramp_turb[HPP]*mins_hr
                                        if P_STOR_ramp_restr_hourly[0,y,HPP] < 0:
                                            P_STOR_ramp_restr_hourly[0,y,HPP] = 0
                                            
                                            
                                        # [calculate] ramping constraint for pump (eq. S37)
                                        temp = P_STOR_pump_hourly[:,y-1,HPP]
                                        temp = temp[np.isfinite(temp)]
                                        # [calculate] whether ramping up (temp_sgn = 1) or down (temp_sgn = -1)
                                        if P_STOR_difference_hourly[0,y,HPP] - temp_P_difference[-1] < 0:
                                            temp_sgn_pump = -1
                                        else:
                                            temp_sgn_pump = 1
                                        P_STOR_ramp_restr_pump_hourly[0,y,HPP] = temp[-1] + temp_sgn_pump*P_r_pump[HPP]*dP_ramp_pump[HPP]*mins_hr
                                        if P_STOR_ramp_restr_pump_hourly[0,y,HPP] < 0:
                                            P_STOR_ramp_restr_pump_hourly[0,y,HPP] = 0
                                    
                                    else:
                                        continue
                                        
                                    # [loop] over all time steps in each simulation year to calculate reservoir dynamics and hydropower generation
                                    for n in hrs_year:
                                        
                                        # [check] stable outflow is reduced to zero in case of droughts
                                        Q_STOR_stable_hourly[n,y,HPP] = Q_STOR_stable_hourly[n,y,HPP] * hydro_STOR_curtailment_factor_hourly[n,y,HPP]
                                        
                                        # [initialise] first guess for turbine efficiency
                                        eta_flow = 1
                                        
                                        # [iterate] to make flow-based efficiency explicit
                                        for z in range(Z_max + 1):
    
                                            # [calculate] stable hydropower generation in MW (eq. S15)
                                            P_STOR_hydro_stable_hourly[n,y,HPP] = np.min([Q_STOR_stable_hourly[n,y,HPP], Q_max_turb[HPP]])*eta_turb[HPP]*eta_flow*rho*g*h_STOR_hourly[n,y,HPP]/10**6
                                            
                                            # [calculate] flexible hydropower generation in MW (eq. S16, S17)
                                            if P_STOR_difference_hourly[n,y,HPP] < 0:
                                                Q_STOR_pot_turb_flexible[n,y,HPP] = np.max([0, Q_max_turb[HPP] - Q_STOR_stable_hourly[n,y,HPP]]) * hydro_STOR_curtailment_factor_hourly[n,y,HPP]
                                                # [calculate] if ramping up
                                                if temp_sgn_turb == 1:
                                                    P_STOR_hydro_flexible_hourly[n,y,HPP] = np.min([Q_STOR_pot_turb_flexible[n,y,HPP]*eta_turb[HPP]*eta_flow*rho*g*h_STOR_hourly[n,y,HPP]/10**6, np.min([np.abs(P_STOR_difference_hourly[n,y,HPP]), P_STOR_ramp_restr_hourly[n,y,HPP]]), P_r_turb[HPP] - P_STOR_hydro_stable_hourly[n,y,HPP] ])
                                                # [calculate] if ramping down
                                                elif temp_sgn_turb == -1:
                                                    P_STOR_hydro_flexible_hourly[n,y,HPP] = np.min([Q_STOR_pot_turb_flexible[n,y,HPP]*eta_turb[HPP]*eta_flow*rho*g*h_STOR_hourly[n,y,HPP]/10**6, np.max([np.abs(P_STOR_difference_hourly[n,y,HPP]), P_STOR_ramp_restr_hourly[n,y,HPP]]), P_r_turb[HPP] - P_STOR_hydro_stable_hourly[n,y,HPP] ])
                                                # [calculate] if P_d < 0 pumping is not performed (eq. S37)
                                                P_STOR_pump_hourly[n,y,HPP] = 0
                                            
                                            # [calculate] pumping power in cases of surpluses (eq. S37, S38)
                                            if P_STOR_difference_hourly[n,y,HPP] >= 0:
                                                if V_STOR_hourly_upper[n,y,HPP]/V_max[HPP] < f_spill[HPP]:
                                                    Q_STOR_pot_pump_hourly[n,y,HPP] = np.min([V_STOR_hourly_lower[n,y,HPP]/secs_hr, Q_max_pump[HPP]])
                                                    # [calculate] if ramping up
                                                    if temp_sgn_pump == 1:
                                                        P_STOR_pump_hourly[n,y,HPP] = np.min([Q_STOR_pot_pump_hourly[n,y,HPP]*eta_pump[HPP]**(-1)*rho*g*h_STOR_hourly[n,y,HPP]/10**6, np.min([np.abs(P_STOR_difference_hourly[n,y,HPP]), P_STOR_ramp_restr_pump_hourly[n,y,HPP]]) ])
                                                    # [calculate] if ramping down
                                                    elif temp_sgn_pump == -1:
                                                        P_STOR_pump_hourly[n,y,HPP] = np.min([Q_STOR_pot_pump_hourly[n,y,HPP]*eta_pump[HPP]**(-1)*rho*g*h_STOR_hourly[n,y,HPP]/10**6, np.max([np.abs(P_STOR_difference_hourly[n,y,HPP]), P_STOR_ramp_restr_pump_hourly[n,y,HPP]]) ])
                                                else:
                                                    P_STOR_pump_hourly[n,y,HPP] = 0
                                                # [check] flexible hydropower generation is zero when P_d >= 0 (eq. S16)
                                                P_STOR_hydro_flexible_hourly[n,y,HPP] = 0
                                                
                                            # [calculate] flexible turbined flow (eq. S18) and pumped flow (eq. 39) in m^3/s
                                            if h_STOR_hourly[n,y,HPP] > 0:
                                                Q_STOR_flexible_hourly[n,y,HPP] = np.nanmin([Q_STOR_pot_turb_flexible[n,y,HPP], P_STOR_hydro_flexible_hourly[n,y,HPP]/(eta_turb[HPP]*eta_flow*rho*g*h_STOR_hourly[n,y,HPP])*10**6])
                                                Q_STOR_pump_hourly[n,y,HPP] = P_STOR_pump_hourly[n,y,HPP]/(eta_pump[HPP]**(-1)*rho*g*h_STOR_hourly[n,y,HPP])*10**6
                                            else:
                                                # [check] cannot be negative
                                                h_STOR_hourly[n,y,HPP] = 0
                                                Q_STOR_flexible_hourly[n,y,HPP] = 0
                                                Q_STOR_pump_hourly[n,y,HPP] = 0
                                            
                                            # [set] eta_flow for next loop iteration
                                            if str(HPP_name_data_efficiency[0]) == 'nan':
                                                break
                                            else:
                                                # [calculate] total turbined outflow for efficiency estimation
                                                Qtot = Q_STOR_stable_hourly[n,y,HPP] + Q_STOR_flexible_hourly[n,y,HPP]
                                                eta_flow = turbine_efficiency(Qtot, calibrate_flowrate[:,HPP], calibrate_efficiency[:,HPP], no_turbines[HPP], Q_max_turb[HPP], min_load_turbine[HPP])
    
                                        
                                        # [calculate] spilling component of upper reservoir in m^3/s (eq. S19)
                                        if V_STOR_hourly_upper[n,y,HPP]/V_max[HPP] < f_spill[HPP]:
                                            Q_STOR_spill_hourly_upper[n,y,HPP] = 0
                                        else:
                                            Q_STOR_spill_hourly_upper[n,y,HPP] = (Q_in_frac_hourly[n,y,HPP] + (precipitation_flux_hourly[n,y,HPP] - evaporation_flux_hourly[n,y,HPP])*A_STOR_hourly_upper[n,y,HPP]/rho)*(1 + mu[HPP]) - Q_STOR_stable_hourly[n,y,HPP] - Q_STOR_flexible_hourly[n,y,HPP]
                                            # [check] spilling component cannot be negative (eq. S7)
                                            if Q_STOR_spill_hourly_upper[n,y,HPP] < 0:
                                                Q_STOR_spill_hourly_upper[n,y,HPP] = 0
                                        
                                        # [calculate] spilling component of lower reservoir in m^3/s (eq. S40)
                                        if (V_lower_max[HPP] - V_STOR_hourly_lower[n,y,HPP])/secs_hr < Q_STOR_stable_hourly[n,y,HPP] - Q_out_stable_env_irr_hourly[n,y,HPP] + Q_STOR_flexible_hourly[n,y,HPP]:
                                            Q_STOR_spill_hourly_lower[n,y,HPP] = Q_STOR_stable_hourly[n,y,HPP] - Q_out_stable_env_irr_hourly[n,y,HPP] + Q_STOR_flexible_hourly[n,y,HPP] - (V_lower_max[HPP] - V_STOR_hourly_lower[n,y,HPP])/secs_hr
                                        elif (V_lower_max[HPP] - V_STOR_hourly_lower[n,y,HPP])/secs_hr >= Q_STOR_stable_hourly[n,y,HPP] - Q_out_stable_env_irr_hourly[n,y,HPP] + Q_STOR_flexible_hourly[n,y,HPP]:
                                            Q_STOR_spill_hourly_lower[n,y,HPP] = 0
                                        
                                        # [calculate] total net outflow in m^3/s (eq. S36)
                                        Q_STOR_out_hourly[n,y,HPP] = Q_out_stable_env_irr_hourly[n,y,HPP] + Q_STOR_spill_hourly_upper[n,y,HPP] + Q_STOR_spill_hourly_lower[n,y,HPP]
                                                                    
                                        # [calculate] reservoir volume in m^3 at next time step (eq. S34, S35)
                                        V_STOR_hourly_upper[n+1,y,HPP] = V_STOR_hourly_upper[n,y,HPP] + (Q_in_frac_hourly[n,y,HPP] - Q_STOR_stable_hourly[n,y,HPP] - Q_STOR_flexible_hourly[n,y,HPP] - Q_STOR_spill_hourly_upper[n,y,HPP] + Q_STOR_pump_hourly[n,y,HPP] + (precipitation_flux_hourly[n,y,HPP] - evaporation_flux_hourly[n,y,HPP])*A_STOR_hourly_upper[n,y,HPP]/rho)*secs_hr
                                        V_STOR_hourly_lower[n+1,y,HPP] = V_STOR_hourly_lower[n,y,HPP] + (Q_STOR_stable_hourly[n,y,HPP] - Q_out_stable_env_irr_hourly[n,y,HPP] + Q_STOR_flexible_hourly[n,y,HPP] - Q_STOR_pump_hourly[n,y,HPP] - Q_STOR_spill_hourly_lower[n,y,HPP])*secs_hr
                                        
                                        # [check] prevent unreal values when lake levels drop low
                                        if V_STOR_hourly_upper[n+1,y,HPP] < 0:
                                            Q_STOR_stable_hourly[n,y,HPP] = 0
                                            P_STOR_hydro_stable_hourly[n,y,HPP] = 0
                                            Q_STOR_flexible_hourly[n,y,HPP] = 0
                                            P_STOR_hydro_flexible_hourly[n,y,HPP] = 0
                                            Q_STOR_out_hourly[n,y,HPP] = Q_STOR_stable_hourly[n,y,HPP] + Q_STOR_flexible_hourly[n,y,HPP] + Q_STOR_spill_hourly_upper[n,y,HPP]
                                            A_STOR_hourly_upper[n,y,HPP] = 0
                                            V_STOR_hourly_upper[n+1,y,HPP] = V_STOR_hourly_upper[n,y,HPP] + (Q_in_frac_hourly[n,y,HPP] - Q_STOR_stable_hourly[n,y,HPP] - Q_STOR_flexible_hourly[n,y,HPP] - Q_STOR_spill_hourly_upper[n,y,HPP] + Q_STOR_pump_hourly[n,y,HPP] + (precipitation_flux_hourly[n,y,HPP] - evaporation_flux_hourly[n,y,HPP])*A_STOR_hourly_upper[n,y,HPP]/rho)*secs_hr
                                        
                                        # [calculate] reservoir lake area in m^2 and hydraulic head in m from bathymetric relationship
                                        h_temp = np.where(abs(calibrate_volume[:,HPP] - V_STOR_hourly_upper[n+1,y,HPP]) == min(abs(calibrate_volume[:,HPP] - V_STOR_hourly_upper[n+1,y,HPP])))[0][0]
                                        A_STOR_hourly_upper[n+1,y,HPP] = calibrate_area[h_temp,HPP]
                                        h_STOR_hourly[n+1,y,HPP] = calibrate_head[h_temp,HPP]
                                        
                                        # [calculate] ramp rate restrictions (MW attainable) at next time step (for turbine) (eq. S16)
                                        if n < len(hrs_year) - 1:
                                            if (P_STOR_difference_hourly[n+1,y,HPP] - P_STOR_difference_hourly[n,y,HPP]) < 0:
                                                temp_sgn_turb = 1
                                            else:
                                                temp_sgn_turb = -1
                                            P_STOR_ramp_restr_hourly[n+1,y,HPP] = P_STOR_hydro_flexible_hourly[n,y,HPP] + temp_sgn_turb*P_r_turb[HPP]*dP_ramp_turb[HPP]*mins_hr
                                            if P_STOR_ramp_restr_hourly[n+1,y,HPP] < 0:
                                                P_STOR_ramp_restr_hourly[n+1,y,HPP] = 0
                                        
                                        # [calculate] ramp rate restrictions (MW attainable) at next time step (for pump) (eq. S37)
                                        if n < len(hrs_year) - 1:
                                            if (P_STOR_difference_hourly[n+1,y,HPP] - P_STOR_difference_hourly[n,y,HPP]) < 0:
                                                temp_sgn_pump = -1
                                            else:
                                                temp_sgn_pump = 1
                                            P_STOR_ramp_restr_pump_hourly[n+1,y,HPP] = P_STOR_pump_hourly[n,y,HPP] + temp_sgn_pump*P_r_pump[HPP]*dP_ramp_pump[HPP]*mins_hr
                                            if P_STOR_ramp_restr_pump_hourly[n+1,y,HPP] < 0:
                                                P_STOR_ramp_restr_pump_hourly[n+1,y,HPP] = 0
                                        
                                        
                                        # [calculate] whether lake levels have dropped so low as to require hydropower curtailment
                                        # curtail hydropower generation in case water levels have dropped below f_stop*V_max
                                        # (see Note 3.1)
                                        if V_STOR_hourly_upper[n+1,y,HPP] < f_stop[HPP]*V_max[HPP]:
                                            if n < len(hrs_year) - 1:
                                                hydro_STOR_curtailment_factor_hourly[n+1,y,HPP] = 0
                                            elif n == len(hrs_year) - 1 and y < len(simulation_years) - 1:
                                                hydro_STOR_curtailment_factor_hourly[0,y+1,HPP] = 0
                                                
                                        # [calculate] restart hydropower generation if reservoir levels have recovered
                                        # (see Note 3.1)
                                        if hydro_STOR_curtailment_factor_hourly[n,y,HPP] == 0 and V_STOR_hourly_upper[n+1,y,HPP] > f_restart[HPP]*V_max[HPP]:
                                            if n < len(hrs_year) - 1:
                                                hydro_STOR_curtailment_factor_hourly[n+1,y,HPP] = 1
                                            elif n == len(hrs_year) - 1 and y < len(simulation_years) - 1:
                                                hydro_STOR_curtailment_factor_hourly[0,y+1,HPP] = 1
                                        elif hydro_STOR_curtailment_factor_hourly[n,y,HPP] == 0 and V_STOR_hourly_upper[n+1,y,HPP] <= f_restart[HPP]*V_max[HPP]:
                                            if n < len(hrs_year) - 1:
                                                hydro_STOR_curtailment_factor_hourly[n+1,y,HPP] = 0
                                            elif n == len(hrs_year) - 1 and y < len(simulation_years) - 1:
                                                hydro_STOR_curtailment_factor_hourly[0,y+1,HPP] = 0
                                        
                                    
                                
                            # [arrange] complete time series of water volume for eq. S20
                            for y in range(len(simulation_years)):
                                V_STOR_hourly_upper[int(hrs_byyear[y]),y,HPP] = np.nan
                            
                            temp_volume_upper_STOR_series = V_STOR_hourly_upper[:, year_calibration_start[HPP] - year_start : year_calibration_end[HPP] - year_start + 1, HPP]
                            temp_volume_upper_STOR_series = (np.transpose(temp_volume_upper_STOR_series)).ravel()
                            temp_volume_upper_STOR_series = temp_volume_upper_STOR_series[np.isfinite(temp_volume_upper_STOR_series)]
                            
                            # [use] calibration series for volume: from CONV as default
                            if force_cascade_outflow[HPP] == 0:
                                temp_volume_upper_CONV_series_calib = V_CONV_hourly[:, year_calibration_start[HPP] - year_start : year_calibration_end[HPP] - year_start + 1, HPP]
                            # [use] calibration series for volume: from downstream BAL/STOR in cascade case
                            if force_cascade_outflow[HPP] == 1:
                                if use_STOR_upstream[HPP] == 0:
                                    temp_volume_upper_CONV_series_calib = f_cascade_upstream[HPP_downstream]*V_BAL_hourly[:, year_calibration_start[HPP] - year_start : year_calibration_end[HPP] - year_start + 1, HPP_downstream]
                                if use_STOR_upstream[HPP] == 1:
                                    if STOR_break[HPP_upstream] == 0 and option_storage == 1:
                                        temp_volume_upper_CONV_series_calib = f_cascade_upstream[HPP_downstream]*V_STOR_hourly_upper[:, year_calibration_start[HPP] - year_start : year_calibration_end[HPP] - year_start + 1, HPP_downstream]
                                    else:
                                        temp_volume_upper_CONV_series_calib = f_cascade_upstream[HPP_downstream]*V_BAL_hourly[:, year_calibration_start[HPP] - year_start : year_calibration_end[HPP] - year_start + 1, HPP_downstream]
                                        if temp_warning_STOR == 0:
                                            print('> Warning: cannot use STOR configuration from downstream - defaulting to BAL. Check use_STOR_upstream parameter.')
                                            temp_warning_STOR = 1
                            
                            temp_volume_upper_CONV_series_calib = (np.transpose(temp_volume_upper_CONV_series_calib)).ravel()
                            temp_volume_upper_CONV_series_calib = temp_volume_upper_CONV_series_calib[np.isfinite(temp_volume_upper_CONV_series_calib)]
                                                    
                            # [calculate] deviation between CONV and STOR reservoir dynamics within calibration period (eq. S21)
                            psi_STOR[f] = np.mean(np.abs(temp_volume_upper_STOR_series - temp_volume_upper_CONV_series_calib))/np.mean(temp_volume_upper_CONV_series_calib)
                            
                            # [check] see explanation below eq. S21: if droughts occur in CONV, STOR should have no MORE days of curtailed flow than CONV ...
                            # and curtailed flow should occur in less than 50% of the years in the simulation, so median yearly statistics represent normal operation
                            if prevent_droughts_increase == 1:
                                if np.nanmin(V_CONV_hourly[:, year_calibration_start[HPP] - year_start : year_calibration_end[HPP] - year_start + 1, HPP]) < f_stop[HPP]*V_max[HPP]\
                                and (np.nansum(Q_STOR_out_hourly[:, year_calibration_start[HPP] - year_start : year_calibration_end[HPP] - year_start + 1, HPP] == 0) > np.nansum(Q_CONV_out_hourly[:, year_calibration_start[HPP] - year_start : year_calibration_end[HPP] - year_start + 1, HPP] == 0) \
                                or np.sum(np.sum(Q_STOR_out_hourly[:, year_calibration_start[HPP] - year_start : year_calibration_end[HPP] - year_start + 1, HPP] == 0, axis = 0) > 0) > np.floor((year_calibration_end[HPP] - year_calibration_start[HPP] + 1)/2)):
                                    psi_STOR[f] = np.nan
                                    # [check] if droughts do not occur in CONV, then neither should they in STOR
                                elif np.nanmin(V_CONV_hourly[:, year_calibration_start[HPP] - year_start : year_calibration_end[HPP] - year_start + 1, HPP]) >= f_stop[HPP]*V_max[HPP] and np.nanmin(V_STOR_hourly_upper[:, year_calibration_start[HPP] - year_start : year_calibration_end[HPP] - year_start + 1, HPP]) < f_stop[HPP]*V_max[HPP]:
                                    psi_STOR[f] = np.nan
                                    
                            # [stop] the iteration at the current detail if nan values have been reached at over-withdrawal settings
                            if f == 0:
                                save_minimum_psi_STOR = np.nan
                            if f > 0:
                                if psi_STOR[f] - psi_STOR[f-1] > 0:
                                    save_minimum_psi_STOR = psi_STOR[f-1]
                                if psi_STOR[f] > (1 + tolerance_minimum)*save_minimum_psi_STOR:
                                    print('f_STOR =', np.around(f_demand_STOR[f], np.max([int(N_refine_STOR[HPP]), 2])), '; obj =', np.around(psi_STOR[f], 3))
                                    print('minimum identified...')
                                    break
                                if np.isnan(psi_STOR[f]) and ~np.isnan(psi_STOR[f-1]):
                                    print('f_STOR =', np.around(f_demand_STOR[f], np.max([int(N_refine_STOR[HPP]), 2])), '; entered infeasible domain')
                                    print('minimum identified...')
                                    break
                            
                            # [print] objective function
                            print('f_STOR =', np.around(f_demand_STOR[f], np.max([int(N_refine_STOR[HPP]), 2])), '; obj =', np.around(psi_STOR[f], 3))
                        
                        # [identify] minimum in psi (eq. S21)
                        if np.sum(np.isnan(psi_STOR)) == len(psi_STOR) and f_demand_STOR[0] == 0:
                            f_demand_opt_STOR = 0
                            psi_STOR_opt = 0
                            break
                        else:
                            crossing_STOR = np.where(psi_STOR == min(psi_STOR))[0][0]
                            f_demand_opt_STOR = f_demand_STOR[crossing_STOR]
                            psi_STOR_opt = np.abs(psi_STOR[crossing_STOR])
                        
                        # [check] prevent negative results
                        if f_demand_opt_STOR == 0:
                            f_demand_opt_STOR = f_demand_STOR[crossing_STOR + 1]
                            psi_STOR_opt = np.abs(psi_STOR[crossing_STOR + 1])
                            
                        # [check] determine if psi is low enough for this to qualify as optimum solution
                        if psi_STOR_opt < psi_min_threshold:
                            break
                        
                        # [check] if range in which to identify ELCC is adequate
                        if f_demand_opt_STOR == f_demand_STOR[-1] and np.isnan(f_init_STOR_opt[HPP]):
                            print('> Warning: parameter f_init_STOR_end possibly set too low')
                        
                    # [initialise] optimal value of total SW power (MWh/year) so that we can calculate optimal c_solar and c_wind (eq. S25)
                    E_SW_loop_STOR_opt[HPP] = np.mean(E_hydro_CONV_stable_yearly[:,HPP])*f_demand_opt_STOR
                    
                    # [reset] N_refine_STOR to its original value
                    N_refine_STOR[HPP] = temp_N_refine_STOR
                    
                    
                    ###############################################################
                    ############----------- STOR optimised ------------############
                    ###############################################################
                    
                    # [display]
                    print('(v) found optimum STOR solution at f_opt_STOR =', np.around(f_demand_opt_STOR, 2), '- saving all variables')
                    f_opt_STOR[HPP] = f_demand_opt_STOR
                    
                    # [preallocate] to test convergence towards P_stable (see explanation below eq. S19)
                    convergence_test_STOR = np.zeros(shape = (X_max))
                    
                    # [loop] across all simulation years to identify realistic c_solar and c_wind values
                    for y in range(len(simulation_years)):
        
                        # [read] vector with hours in each year
                        hrs_year = range(int(hrs_byyear[y]))
                        
                        # [calculate] determine realistic amount of SW capacity in MW (c_solar, c_wind) corresponding to generation equal to E_SW_loop_STOR
                        E_SW_per_MW_STOR_yearly[y,HPP] = np.sum(c_solar_relative[HPP]*CF_solar_hourly[hrs_year,y,HPP] + c_wind_relative[HPP]*CF_wind_hourly[hrs_year,y,HPP])
                        if c_VRE_corrector[HPP] == 1: c_multiplier_STOR[y,HPP] = E_SW_loop_STOR_opt[HPP]/E_SW_per_MW_STOR_yearly[y,HPP]
                        
                    # [loop] perform iterations to get converged estimate of P_stable (see explanation below eq. S19)
                    for x in range(X_max):
                                        
                        # [calculate] required stable outflow (eq. S14)
                        temp_Q_out_STOR = Q_in_nat_av*np.ones(shape = (len(Q_CONV_stable_hourly),len(Q_CONV_stable_hourly[0])))
                        temp_Q_out_STOR[np.isnan(Q_CONV_stable_hourly[:,:,HPP])] = np.nan
                        Q_STOR_stable_hourly[:,:,HPP] = np.fmax(Q_stable_ratio*temp_Q_out_STOR, Q_out_stable_env_irr_hourly[:,:,HPP])
                        
                        # [initialise] This variable is equal to unity by default, but set to zero in case of extreme droughts forcing a
                        # temporary curtailment on hydropower generation (Note 3.1)
                        hydro_STOR_curtailment_factor_hourly[:,:,HPP] = 1
        
                        # [loop] across all simulation years to initialise P_stable (see explanation below eq. S19)
                        for y in range(len(simulation_years)):
                        
                            # [read] vector with hours in each year
                            hrs_year = range(int(hrs_byyear[y]))
        
                            # [initialise] stable hydropower generation P_stable in MW (see explanation below eq. S19)
                            # use estimate P_stable,STOR = (1 - C_OR)*P_stable,CONV as initial guess
                            if x == 0:
                                P_STOR_inflexible_hourly[hrs_year,y,HPP] = (np.mean(c_multiplier_STOR[:,HPP])*c_solar_relative[HPP]*CF_solar_hourly[hrs_year,y,HPP] + np.mean(c_multiplier_STOR[:,HPP])*c_wind_relative[HPP]*CF_wind_hourly[hrs_year,y,HPP] + Q_stable_ratio*np.nanmean(P_CONV_hydro_stable_hourly[:,:,HPP]))
                            elif x > 0:
                                # use estimate P_stable,STOR from previous iteration
                                P_STOR_inflexible_hourly[hrs_year,y,HPP] = (np.mean(c_multiplier_STOR[:,HPP])*c_solar_relative[HPP]*CF_solar_hourly[hrs_year,y,HPP] + np.mean(c_multiplier_STOR[:,HPP])*c_wind_relative[HPP]*CF_wind_hourly[hrs_year,y,HPP] + P_STOR_hydro_stable_hourly[hrs_year,y,HPP])
                            
                            # [calculate] total solar and wind power generation by hour (eq. S12)
                            if y >= year_operation_start[HPP] - year_start and y < year_operation_end[HPP] - year_start + 1:
                                P_STOR_solar_hourly[hrs_year,y,HPP] = np.mean(c_multiplier_STOR[:,HPP])*c_solar_relative[HPP]*CF_solar_hourly[hrs_year,y,HPP]
                                P_STOR_wind_hourly[hrs_year,y,HPP] = np.mean(c_multiplier_STOR[:,HPP])*c_wind_relative[HPP]*CF_wind_hourly[hrs_year,y,HPP]
                        
                        
                        # [calculate] P_load according to constraints on overproduction (eq. S11)
                        if c_VRE_corrector[HPP] == 1:
                            P_load_STOR = np.nanpercentile(P_STOR_inflexible_hourly[:,:,HPP],f_size[HPP])
                        # [set] dummy P_load in case of no-VRE simulations (overproduction does not apply here) (eq. S43)
                        if c_VRE_corrector[HPP] == 0:
                            P_load_STOR = P_r_turb[HPP]*f_demand_opt_STOR*f_reg[HPP]
                        
                        # [loop] across all simulation years to perform optimization
                        for y in range(len(simulation_years)):
                            
                            # [read] vector with hours in each year
                            hrs_year = range(int(hrs_byyear[y]))
                            
                            # [calculate] hourly load time series in MW (eq. S10)
                            L_STOR_hourly[hrs_year,y,HPP] = P_load_STOR*L_norm[hrs_year,y,HPP]
                            
                            # [calculate] load difference P_d (eq. S9)
                            P_STOR_difference_hourly[hrs_year,y,HPP] = P_STOR_inflexible_hourly[hrs_year,y,HPP] - L_STOR_hourly[hrs_year,y,HPP]
                            
                            # [initialise] initial values of volume (m^3), area (m^2), hydraulic head (m) and ramp restrictions (MW/hr) for each simulation year
                            if y == np.min([year_calibration_start[HPP], year_operation_start[HPP]]) - year_start:
                                
                                V_STOR_hourly_upper[0,y,HPP] = V_CONV_hourly[0,y,HPP]
                                V_STOR_hourly_lower[0,y,HPP] = V_lower_max[HPP]*V_lower_initial_frac[HPP]
                                A_STOR_hourly_upper[0,y,HPP] = A_CONV_hourly[0,y,HPP]
                                h_STOR_hourly[0,y,HPP] = h_CONV_hourly[0,y,HPP]
                                
                                # [calculate] ramping constraint (eq. S16)
                                temp_sgn_turb = 1
                                P_STOR_ramp_restr_hourly[0,y,HPP] = P_r_turb[HPP]*dP_ramp_turb[HPP]*mins_hr
                                
                                # [calculate] ramping constraint for pump (eq. S37)
                                temp_sgn_pump = 1
                                P_STOR_ramp_restr_pump_hourly[0,y,HPP] = P_r_pump[HPP]*dP_ramp_pump[HPP]*mins_hr
                                                            
                            elif y > np.min([year_calibration_start[HPP], year_operation_start[HPP]]) - year_start and y < np.max([year_calibration_end[HPP], year_operation_end[HPP]]) - year_start + 1:
                                
                                temp = V_STOR_hourly_upper[:,y-1,HPP]
                                temp = temp[np.isfinite(temp)]
                                V_STOR_hourly_upper[0,y,HPP] = temp[-1]
                                
                                temp = V_STOR_hourly_lower[:,y-1,HPP]
                                temp = temp[np.isfinite(temp)]
                                V_STOR_hourly_lower[0,y,HPP] = temp[-1]
                
                                temp = A_STOR_hourly_upper[:,y-1,HPP]
                                temp = temp[np.isfinite(temp)]
                                A_STOR_hourly_upper[0,y,HPP] = temp[-1]
                
                                temp = h_STOR_hourly[:,y-1,HPP]
                                temp = temp[np.isfinite(temp)]
                                h_STOR_hourly[0,y,HPP] = temp[-1]
                                
                                
                                # [calculate] ramping constraint (eq. S16)
                                temp = P_STOR_hydro_flexible_hourly[:,y-1,HPP]
                                temp = temp[np.isfinite(temp)]
                                temp_P_difference = P_STOR_difference_hourly[:,y-1,HPP]
                                temp_P_difference = temp_P_difference[np.isfinite(temp_P_difference)]
                                # [calculate] whether ramping up (temp_sgn = 1) or down (temp_sgn = -1)
                                if P_STOR_difference_hourly[0,y,HPP] - temp_P_difference[-1] < 0:
                                    temp_sgn_turb = 1
                                else:
                                    temp_sgn_turb = -1
                                P_STOR_ramp_restr_hourly[0,y,HPP] = temp[-1] + temp_sgn_turb*P_r_turb[HPP]*dP_ramp_turb[HPP]*mins_hr
                                if P_STOR_ramp_restr_hourly[0,y,HPP] < 0:
                                    P_STOR_ramp_restr_hourly[0,y,HPP] = 0
                                    
                                    
                                # [calculate] ramping constraint for pump (eq. S37)
                                temp = P_STOR_pump_hourly[:,y-1,HPP]
                                temp = temp[np.isfinite(temp)]
                                # [calculate] whether ramping up (temp_sgn = 1) or down (temp_sgn = -1)
                                if P_STOR_difference_hourly[0,y,HPP] - temp_P_difference[-1] < 0:
                                    temp_sgn_pump = -1
                                else:
                                    temp_sgn_pump = 1
                                P_STOR_ramp_restr_pump_hourly[0,y,HPP] = temp[-1] + temp_sgn_pump*P_r_pump[HPP]*dP_ramp_pump[HPP]*mins_hr
                                if P_STOR_ramp_restr_pump_hourly[0,y,HPP] < 0:
                                    P_STOR_ramp_restr_pump_hourly[0,y,HPP] = 0
                                    
                            else:
                                
                                # [parse] unphysical values for years outside calibration and operation period, to be converted to nan later
                                V_STOR_hourly_upper[hrs_year,y,HPP] = -1
                                V_STOR_hourly_lower[hrs_year,y,HPP] = -1
                                A_STOR_hourly_upper[hrs_year,y,HPP] = -1
                                h_STOR_hourly[hrs_year,y,HPP] = -1
                                continue
                                
                            # [loop] over all time steps in each simulation year to calculate reservoir dynamics and hydropower generation
                            for n in hrs_year:
                                
                                # [check] stable outflow is reduced to zero in case of droughts
                                Q_STOR_stable_hourly[n,y,HPP] = Q_STOR_stable_hourly[n,y,HPP] * hydro_STOR_curtailment_factor_hourly[n,y,HPP]
                                
                                # [initialise] first guess for turbine efficiency
                                eta_flow = 1
                    
                                # [iterate] to make flow-based efficiency explicit
                                for z in range(Z_max + 1):
    
                                    # [calculate] stable hydropower generation in MW (eq. S15)
                                    P_STOR_hydro_stable_hourly[n,y,HPP] = np.min([Q_STOR_stable_hourly[n,y,HPP], Q_max_turb[HPP]])*eta_turb[HPP]*eta_flow*rho*g*h_STOR_hourly[n,y,HPP]/10**6
                                    
                                    # [calculate] flexible hydropower generation in MW (eq. S16, S17)
                                    if P_STOR_difference_hourly[n,y,HPP] < 0:
                                        Q_STOR_pot_turb_flexible[n,y,HPP] = np.max([0, Q_max_turb[HPP] - Q_STOR_stable_hourly[n,y,HPP]]) * hydro_STOR_curtailment_factor_hourly[n,y,HPP]
                                        # [calculate] if ramping up
                                        if temp_sgn_turb == 1:
                                            P_STOR_hydro_flexible_hourly[n,y,HPP] = np.min([Q_STOR_pot_turb_flexible[n,y,HPP]*eta_turb[HPP]*eta_flow*rho*g*h_STOR_hourly[n,y,HPP]/10**6, np.min([np.abs(P_STOR_difference_hourly[n,y,HPP]), P_STOR_ramp_restr_hourly[n,y,HPP]]), P_r_turb[HPP] - P_STOR_hydro_stable_hourly[n,y,HPP] ])
                                        # [calculate] if ramping down
                                        elif temp_sgn_turb == -1:
                                            P_STOR_hydro_flexible_hourly[n,y,HPP] = np.min([Q_STOR_pot_turb_flexible[n,y,HPP]*eta_turb[HPP]*eta_flow*rho*g*h_STOR_hourly[n,y,HPP]/10**6, np.max([np.abs(P_STOR_difference_hourly[n,y,HPP]), P_STOR_ramp_restr_hourly[n,y,HPP]]), P_r_turb[HPP] - P_STOR_hydro_stable_hourly[n,y,HPP] ])
                                        # [calculate] if P_d < 0 pumping is not performed (eq. S37)
                                        P_STOR_pump_hourly[n,y,HPP] = 0
                                    
                                    # [calculate] pumping power in cases of surpluses (eq. S37, S38)
                                    if P_STOR_difference_hourly[n,y,HPP] >= 0:
                                        if V_STOR_hourly_upper[n,y,HPP]/V_max[HPP] < f_spill[HPP]:
                                            Q_STOR_pot_pump_hourly[n,y,HPP] = np.min([V_STOR_hourly_lower[n,y,HPP]/secs_hr, Q_max_pump[HPP]])
                                            # [calculate] if ramping up
                                            if temp_sgn_pump == 1:
                                                P_STOR_pump_hourly[n,y,HPP] = np.min([Q_STOR_pot_pump_hourly[n,y,HPP]*eta_pump[HPP]**(-1)*rho*g*h_STOR_hourly[n,y,HPP]/10**6, np.min([np.abs(P_STOR_difference_hourly[n,y,HPP]), P_STOR_ramp_restr_pump_hourly[n,y,HPP]]) ])
                                            # [calculate] if ramping down
                                            elif temp_sgn_pump == -1:
                                                P_STOR_pump_hourly[n,y,HPP] = np.min([Q_STOR_pot_pump_hourly[n,y,HPP]*eta_pump[HPP]**(-1)*rho*g*h_STOR_hourly[n,y,HPP]/10**6, np.max([np.abs(P_STOR_difference_hourly[n,y,HPP]), P_STOR_ramp_restr_pump_hourly[n,y,HPP]]) ])
                                        else:
                                            P_STOR_pump_hourly[n,y,HPP] = 0
                                        # [check] flexible hydropower generation is zero when P_d >= 0 (eq. S16)
                                        P_STOR_hydro_flexible_hourly[n,y,HPP] = 0
                                        
                                    # [calculate] flexible turbined flow (eq. S18) and pumped flow (eq. 39) in m^3/s
                                    if h_STOR_hourly[n,y,HPP] > 0:
                                        Q_STOR_flexible_hourly[n,y,HPP] = np.nanmin([Q_STOR_pot_turb_flexible[n,y,HPP], P_STOR_hydro_flexible_hourly[n,y,HPP]/(eta_turb[HPP]*eta_flow*rho*g*h_STOR_hourly[n,y,HPP])*10**6])
                                        Q_STOR_pump_hourly[n,y,HPP] = P_STOR_pump_hourly[n,y,HPP]/(eta_pump[HPP]**(-1)*rho*g*h_STOR_hourly[n,y,HPP])*10**6
                                    else:
                                        # [check] cannot be negative
                                        h_STOR_hourly[n,y,HPP] = 0
                                        Q_STOR_flexible_hourly[n,y,HPP] = 0
                                        Q_STOR_pump_hourly[n,y,HPP] = 0
                                        
                                    # [set] eta_flow for next loop iteration
                                    if str(HPP_name_data_efficiency[0]) == 'nan':
                                        break
                                    else:
                                        # [calculate] total turbined outflow for efficiency estimation
                                        Qtot = Q_STOR_stable_hourly[n,y,HPP] + Q_STOR_flexible_hourly[n,y,HPP]
                                        eta_flow = turbine_efficiency(Qtot, calibrate_flowrate[:,HPP], calibrate_efficiency[:,HPP], no_turbines[HPP], Q_max_turb[HPP], min_load_turbine[HPP])
                                        
                                
                                # [calculate] spilling component of upper reservoir in m^3/s (eq. S19)
                                if V_STOR_hourly_upper[n,y,HPP]/V_max[HPP] < f_spill[HPP]:
                                    Q_STOR_spill_hourly_upper[n,y,HPP] = 0
                                else:
                                    Q_STOR_spill_hourly_upper[n,y,HPP] = (Q_in_frac_hourly[n,y,HPP] + (precipitation_flux_hourly[n,y,HPP] - evaporation_flux_hourly[n,y,HPP])*A_STOR_hourly_upper[n,y,HPP]/rho)*(1 + mu[HPP]) - Q_STOR_stable_hourly[n,y,HPP] - Q_STOR_flexible_hourly[n,y,HPP]
                                    # [check] spilling component cannot be negative (eq. S7)
                                    if Q_STOR_spill_hourly_upper[n,y,HPP] < 0:
                                        Q_STOR_spill_hourly_upper[n,y,HPP] = 0
                                
                                # [calculate] spilling component of lower reservoir in m^3/s (eq. S40)
                                if (V_lower_max[HPP] - V_STOR_hourly_lower[n,y,HPP])/secs_hr < Q_STOR_stable_hourly[n,y,HPP] - Q_out_stable_env_irr_hourly[n,y,HPP] + Q_STOR_flexible_hourly[n,y,HPP]:
                                    Q_STOR_spill_hourly_lower[n,y,HPP] = Q_STOR_stable_hourly[n,y,HPP] - Q_out_stable_env_irr_hourly[n,y,HPP] + Q_STOR_flexible_hourly[n,y,HPP] - (V_lower_max[HPP] - V_STOR_hourly_lower[n,y,HPP])/secs_hr
                                elif (V_lower_max[HPP] - V_STOR_hourly_lower[n,y,HPP])/secs_hr >= Q_STOR_stable_hourly[n,y,HPP] - Q_out_stable_env_irr_hourly[n,y,HPP] + Q_STOR_flexible_hourly[n,y,HPP]:
                                    Q_STOR_spill_hourly_lower[n,y,HPP] = 0
                                
                                # [calculate] total net outflow in m^3/s (eq. S36)
                                Q_STOR_out_hourly[n,y,HPP] = Q_out_stable_env_irr_hourly[n,y,HPP] + Q_STOR_spill_hourly_upper[n,y,HPP] + Q_STOR_spill_hourly_lower[n,y,HPP]
                                                            
                                # [calculate] reservoir volume in m^3 at next time step (eq. S34, S35)
                                V_STOR_hourly_upper[n+1,y,HPP] = V_STOR_hourly_upper[n,y,HPP] + (Q_in_frac_hourly[n,y,HPP] - Q_STOR_stable_hourly[n,y,HPP] - Q_STOR_flexible_hourly[n,y,HPP] - Q_STOR_spill_hourly_upper[n,y,HPP] + Q_STOR_pump_hourly[n,y,HPP] + (precipitation_flux_hourly[n,y,HPP] - evaporation_flux_hourly[n,y,HPP])*A_STOR_hourly_upper[n,y,HPP]/rho)*secs_hr
                                V_STOR_hourly_lower[n+1,y,HPP] = V_STOR_hourly_lower[n,y,HPP] + (Q_STOR_stable_hourly[n,y,HPP] - Q_out_stable_env_irr_hourly[n,y,HPP] + Q_STOR_flexible_hourly[n,y,HPP] - Q_STOR_pump_hourly[n,y,HPP] - Q_STOR_spill_hourly_lower[n,y,HPP])*secs_hr
                                
                                # [check] prevent unreal values when lake levels drop low
                                if V_STOR_hourly_upper[n+1,y,HPP] < 0:
                                    Q_STOR_stable_hourly[n,y,HPP] = 0
                                    P_STOR_hydro_stable_hourly[n,y,HPP] = 0
                                    Q_STOR_flexible_hourly[n,y,HPP] = 0
                                    P_STOR_hydro_flexible_hourly[n,y,HPP] = 0
                                    Q_STOR_out_hourly[n,y,HPP] = Q_STOR_stable_hourly[n,y,HPP] + Q_STOR_flexible_hourly[n,y,HPP] + Q_STOR_spill_hourly_upper[n,y,HPP]
                                    A_STOR_hourly_upper[n,y,HPP] = 0
                                    V_STOR_hourly_upper[n+1,y,HPP] = V_STOR_hourly_upper[n,y,HPP] + (Q_in_frac_hourly[n,y,HPP] - Q_STOR_stable_hourly[n,y,HPP] - Q_STOR_flexible_hourly[n,y,HPP] - Q_STOR_spill_hourly_upper[n,y,HPP] + Q_STOR_pump_hourly[n,y,HPP] + (precipitation_flux_hourly[n,y,HPP] - evaporation_flux_hourly[n,y,HPP])*A_STOR_hourly_upper[n,y,HPP]/rho)*secs_hr
                                
                                # [calculate] reservoir lake area in m^2 and hydraulic head in m from bathymetric relationship
                                h_temp = np.where(abs(calibrate_volume[:,HPP] - V_STOR_hourly_upper[n+1,y,HPP]) == min(abs(calibrate_volume[:,HPP] - V_STOR_hourly_upper[n+1,y,HPP])))[0][0]
                                A_STOR_hourly_upper[n+1,y,HPP] = calibrate_area[h_temp,HPP]
                                h_STOR_hourly[n+1,y,HPP] = calibrate_head[h_temp,HPP]
                                
                                # [calculate] ramp rate restrictions (MW attainable) at next time step (for turbine) (eq. S16)
                                if n < len(hrs_year) - 1:
                                    if (P_STOR_difference_hourly[n+1,y,HPP] - P_STOR_difference_hourly[n,y,HPP]) < 0:
                                        temp_sgn_turb = 1
                                    else:
                                        temp_sgn_turb = -1
                                    P_STOR_ramp_restr_hourly[n+1,y,HPP] = P_STOR_hydro_flexible_hourly[n,y,HPP] + temp_sgn_turb*P_r_turb[HPP]*dP_ramp_turb[HPP]*mins_hr
                                    if P_STOR_ramp_restr_hourly[n+1,y,HPP] < 0:
                                        P_STOR_ramp_restr_hourly[n+1,y,HPP] = 0
                                
                                # [calculate] ramp rate restrictions (MW attainable) at next time step (for pump) (eq. S37)
                                if n < len(hrs_year) - 1:
                                    if (P_STOR_difference_hourly[n+1,y,HPP] - P_STOR_difference_hourly[n,y,HPP]) < 0:
                                        temp_sgn_pump = -1
                                    else:
                                        temp_sgn_pump = 1
                                    P_STOR_ramp_restr_pump_hourly[n+1,y,HPP] = P_STOR_pump_hourly[n,y,HPP] + temp_sgn_pump*P_r_pump[HPP]*dP_ramp_pump[HPP]*mins_hr
                                    if P_STOR_ramp_restr_pump_hourly[n+1,y,HPP] < 0:
                                        P_STOR_ramp_restr_pump_hourly[n+1,y,HPP] = 0
                                
                                
                                # [calculate] whether lake levels have dropped so low as to require hydropower curtailment
                                # curtail hydropower generation in case water levels have dropped below f_stop*V_max
                                # (see Note 3.1)
                                if V_STOR_hourly_upper[n+1,y,HPP] < f_stop[HPP]*V_max[HPP]:
                                    if n < len(hrs_year) - 1:
                                        hydro_STOR_curtailment_factor_hourly[n+1,y,HPP] = 0
                                    elif n == len(hrs_year) - 1 and y < len(simulation_years) - 1:
                                        hydro_STOR_curtailment_factor_hourly[0,y+1,HPP] = 0
                                        
                                # [calculate] restart hydropower generation if reservoir levels have recovered
                                # (see Note 3.1)
                                if hydro_STOR_curtailment_factor_hourly[n,y,HPP] == 0 and V_STOR_hourly_upper[n+1,y,HPP] > f_restart[HPP]*V_max[HPP]:
                                    if n < len(hrs_year) - 1:
                                        hydro_STOR_curtailment_factor_hourly[n+1,y,HPP] = 1
                                    elif n == len(hrs_year) - 1 and y < len(simulation_years) - 1:
                                        hydro_STOR_curtailment_factor_hourly[0,y+1,HPP] = 1
                                elif hydro_STOR_curtailment_factor_hourly[n,y,HPP] == 0 and V_STOR_hourly_upper[n+1,y,HPP] <= f_restart[HPP]*V_max[HPP]:
                                    if n < len(hrs_year) - 1:
                                        hydro_STOR_curtailment_factor_hourly[n+1,y,HPP] = 0
                                    elif n == len(hrs_year) - 1 and y < len(simulation_years) - 1:
                                        hydro_STOR_curtailment_factor_hourly[0,y+1,HPP] = 0
                                
                            
                            ##### IDENTIFY YEARLY ELCC #####
                            
                            # [suppress] warnings of empty slices in case all-nan slices encountered
                            with warnings.catch_warnings():
                                warnings.simplefilter('ignore', category = RuntimeWarning)
                            
                                # [calculate] total supplied HSW generation under optimal STOR solution
                                total_power_supply_STOR = P_STOR_hydro_stable_hourly[hrs_year,y,HPP] + P_STOR_hydro_flexible_hourly[hrs_year,y,HPP] - P_STOR_pump_hourly[hrs_year,y,HPP] + np.mean(c_multiplier_STOR[:,HPP])*c_solar_relative[HPP]*CF_solar_hourly[hrs_year,y,HPP] + np.mean(c_multiplier_STOR[:,HPP])*c_wind_relative[HPP]*CF_wind_hourly[hrs_year,y,HPP]
                                N_power_supply_STOR = int(np.ceil(np.max(total_power_supply_STOR)))
                                                                          
                                # [preallocate] range in which to identify ELCC
                                P_followed_STOR_range[y,:,HPP] = np.linspace(0,N_power_supply_STOR,N_ELCC)
                                power_unmet_STOR = np.zeros(shape = N_ELCC)
                                
                                # [loop] to identify ELCC under optimal STOR solution
                                for n in range(N_ELCC):
                                    temp = total_power_supply_STOR - P_followed_STOR_range[y,n,HPP]*L_norm[hrs_year,y,HPP]
                                    if np.abs(np.mean(temp[temp<=0])) > 0:
                                        power_unmet_STOR[n] = np.abs(np.sum(temp[temp<=0]))/np.sum(P_followed_STOR_range[y,n,HPP]*L_norm[hrs_year,y,HPP])
                                
                                # [identify] total P_followed given the constraint LOEE_allowed (default zero)
                                N_demand_covered_STOR_temp = np.where(power_unmet_STOR[power_unmet_STOR != np.inf] > LOEE_allowed)[0][0]
                                if N_demand_covered_STOR_temp.size == 0 or N_demand_covered_STOR_temp == 0:
                                    P_followed_STOR_index[y,HPP] = 0
                                else:
                                    P_followed_STOR_index[y,HPP] = N_demand_covered_STOR_temp
                                
                                # [identify] hourly time series of L_followed (MW) (eq. S23)
                                L_followed_STOR_hourly[hrs_year,y,HPP] = P_followed_STOR_range[y,int(P_followed_STOR_index[y,HPP]),HPP]*L_norm[hrs_year,y,HPP]
                
                                # [calculate] difference between ELCC and total HSW generated (excl. RoR component) to obtain Residual Load Duration Curve (RLDC) (eq. S22)
                                L_res_STOR_hourly[hrs_year,y,HPP] = L_followed_STOR_hourly[hrs_year,y,HPP] - total_power_supply_STOR
                                
                                # [arrange] mean fraction of unmet load by month
                                for m in range(months_yr):
                                    temp1 = L_res_STOR_hourly[int(positions[m,y]):int(positions[m+1,y]),y,HPP]
                                    temp2 = L_followed_STOR_hourly[int(positions[m,y]):int(positions[m+1,y]),y,HPP]
                                    L_unmet_STOR_frac_bymonth[m,y,HPP] = np.sum(temp1[temp1>0])/np.sum(temp2)
                                
                            
                        # [check] to check convergence of solution towards P_stable
                        convergence_test_STOR[x] = np.nanmean(P_STOR_hydro_stable_hourly[:,:,HPP])
                        
                    
                    # [arrange] complete time series of water volume, area and levels
                    for y in range(len(simulation_years)): 
                        V_STOR_hourly_upper[int(hrs_byyear[y]),y,HPP] = np.nan
                        V_STOR_hourly_lower[int(hrs_byyear[y]),y,HPP] = np.nan
                        A_STOR_hourly_upper[int(hrs_byyear[y]),y,HPP] = np.nan
                        h_STOR_hourly[int(hrs_byyear[y]),y,HPP] = np.nan
                        
                    temp_volume_upper_STOR_series = V_STOR_hourly_upper[:,:,HPP]
                    temp_volume_upper_STOR_series = (np.transpose(temp_volume_upper_STOR_series)).ravel()
                    temp_volume_upper_STOR_series = temp_volume_upper_STOR_series[np.isfinite(temp_volume_upper_STOR_series)]
                    temp_volume_upper_STOR_series[temp_volume_upper_STOR_series == -1] = np.nan
                    V_STOR_hourly_upper[:,:,HPP][V_STOR_hourly_upper[:,:,HPP] == -1] = np.nan
                    V_STOR_series_hourly_upper[:,HPP] = temp_volume_upper_STOR_series
                    
                    temp_volume_lower_STOR_series = V_STOR_hourly_lower[:,:,HPP]
                    temp_volume_lower_STOR_series = (np.transpose(temp_volume_lower_STOR_series)).ravel()
                    temp_volume_lower_STOR_series = temp_volume_lower_STOR_series[np.isfinite(temp_volume_lower_STOR_series)]
                    temp_volume_lower_STOR_series[temp_volume_lower_STOR_series == -1] = np.nan
                    V_STOR_hourly_lower[:,:,HPP][V_STOR_hourly_lower[:,:,HPP] == -1] = np.nan
                    V_STOR_series_hourly_lower[:,HPP] = temp_volume_lower_STOR_series
                    
                    temp_area_STOR_series = A_STOR_hourly_upper[:,:,HPP]
                    temp_area_STOR_series = (np.transpose(temp_area_STOR_series)).ravel()
                    temp_area_STOR_series = temp_area_STOR_series[np.isfinite(temp_area_STOR_series)]
                    temp_area_STOR_series[temp_area_STOR_series == -1] = np.nan
                    A_STOR_hourly_upper[:,:,HPP][A_STOR_hourly_upper[:,:,HPP] == -1] = np.nan
                    A_STOR_series_hourly_upper[:,HPP] = temp_area_STOR_series
                    
                    temp_head_STOR_series = h_STOR_hourly[:,:,HPP]
                    temp_head_STOR_series = (np.transpose(temp_head_STOR_series)).ravel()
                    temp_head_STOR_series = temp_head_STOR_series[np.isfinite(temp_head_STOR_series)]
                    temp_head_STOR_series[temp_head_STOR_series == -1] = np.nan
                    h_STOR_hourly[:,:,HPP][h_STOR_hourly[:,:,HPP] == -1] = np.nan
                    h_STOR_series_hourly[:,HPP] = temp_head_STOR_series
                    
                    # [display] once STOR simulation is complete
                    print('done')
                    
                    
                    # [calculate] percentage of time in which this operation fails
                    number_zeros = np.size(hydro_STOR_curtailment_factor_hourly[:,:,HPP]) - np.count_nonzero(hydro_STOR_curtailment_factor_hourly[:,:,HPP])
                    fraction_outage_STOR[HPP] = number_zeros/np.sum(~np.isnan(Q_CONV_out_hourly[:,:,HPP]))
                    
                    # [warning] in case hydropower curtailment occurs, let user know about possibility to resimulate with lower f_reg
                    if fraction_outage_STOR[HPP] > 0:
                        print('> Warning: STOR operation may fail in dry periods with failure rate =', np.around(100*fraction_outage_STOR[HPP],2), '%. To improve, try reducing f_reg =', np.min([np.around(f_reg[HPP], 2), 1]), 'and/or set prevent_droughts_increase = 1.')
                        
                    # [calculate] percentage of flow in which this operation leads to spilling
                    fraction_overflow_STOR[HPP] = np.nanmean(Q_STOR_spill_hourly_upper[:,:,HPP])/np.nanmean(Q_in_nat_hourly[:,:,HPP])
                        
                    if fraction_overflow_STOR[HPP] > 0:
                        print('> Note: Average spilling in STOR equal to', np.around(100*fraction_overflow_STOR[HPP],2), '% of average inflow.')
                        
                    
                    ###############################################################
                    ############------ CHECK NEED TO RESIMULATE -------############
                    ###############################################################
                    
                    # [calculate] turbine exhaustion factor k_turb in STOR (eq. S28)
                    k_turb_hourly_STOR[:,:,HPP] = (Q_STOR_stable_hourly[:,:,HPP] + Q_STOR_flexible_hourly[:,:,HPP])/Q_max_turb[HPP]
                    
                    # [check] if criterion on k_turb is met for STOR, wrap up simulation and write data
                    if np.nanmedian(np.nanpercentile(k_turb_hourly_STOR[:, year_calibration_start[HPP] - year_start : year_calibration_end[HPP] - year_start, HPP], k_turb_saturation, 0)) < 1:
                        break
                    else:
                        # [display] in case k_turb criterion was not met (eq. S28)
                        print('> Requires resimulating at lower C_OR...')
                    
                
            else:
                
                c_multiplier_STOR[:,HPP] = np.nan
            
            
    if unique_flag[HPP] == 1:
        
        # [display] HPP for which simulation is being performed
        print('')
        print('HPP', HPP + 1, '/', HPP_number_run, ':', HPP_name[HPP])
        print('> loading previously obtained results')
        
        

# %% REVUB.5) Post-processing


# [initialise] correct RoR production in cascade to account for upstream outages.
# Also use STOR equal to BAL for reservoirs where STOR not modelled (except RoR component). 
# This latter step has no physical meaning and is purely meant to avoid plotting errors in script C_multiple if users want to plot scenarios where certain dams have STOR scenarios and others only BAL.
for HPP in range(HPP_number):
    if HPP_category[HPP] == 'RoR' and HPP_active[HPP] == -2:
        P_CONV_hydro_RoR_hourly[:,:,HPP] = P_CONV_hydro_RoR_hourly[:,:,HPP] * hydro_CONV_curtailment_factor_hourly[:,:,np.where(HPP_name[HPP] == HPP_cascade_downstream)[0][0]]
        P_BAL_hydro_RoR_hourly[:,:,HPP] = P_BAL_hydro_RoR_hourly[:,:,HPP] * hydro_BAL_curtailment_factor_hourly[:,:,np.where(HPP_name[HPP] == HPP_cascade_downstream)[0][0]]
        
    if STOR_break[HPP] == 1:
        P_STOR_hydro_stable_hourly[:,:,HPP] = P_BAL_hydro_stable_hourly[:,:,HPP]
        P_STOR_hydro_flexible_hourly[:,:,HPP] = P_BAL_hydro_flexible_hourly[:,:,HPP]
        P_STOR_wind_hourly[:,:,HPP] = P_BAL_wind_hourly[:,:,HPP]
        P_STOR_solar_hourly[:,:,HPP] = P_BAL_solar_hourly[:,:,HPP] 
        P_STOR_pump_hourly[:,:,HPP] = 0
        ELCC_STOR_yearly[:,HPP] = ELCC_BAL_yearly[:,HPP]
        L_followed_STOR_hourly[:,:,HPP] = L_followed_BAL_hourly[:,:,HPP]


# [fill] mask matrix to make sure only operational years are plotted (even if calibration done on longer period)
for HPP in range(HPP_number):
    P_CONV_hydro_stable_hourly[:,:,HPP] = P_CONV_hydro_stable_hourly[:,:,HPP]*mask_operation[:,:,HPP]
    P_CONV_hydro_RoR_hourly[:,:,HPP] = P_CONV_hydro_RoR_hourly[:,:,HPP]*mask_operation[:,:,HPP]
    P_BAL_hydro_stable_hourly[:,:,HPP] = P_BAL_hydro_stable_hourly[:,:,HPP]*mask_operation[:,:,HPP]
    P_BAL_hydro_flexible_hourly[:,:,HPP] = P_BAL_hydro_flexible_hourly[:,:,HPP]*mask_operation[:,:,HPP]
    P_BAL_wind_hourly[:,:,HPP] = P_BAL_wind_hourly[:,:,HPP]*mask_operation[:,:,HPP]
    P_BAL_solar_hourly[:,:,HPP] = P_BAL_solar_hourly[:,:,HPP]*mask_operation[:,:,HPP]
    P_BAL_hydro_RoR_hourly[:,:,HPP] = P_BAL_hydro_RoR_hourly[:,:,HPP]*mask_operation[:,:,HPP]
    L_followed_BAL_hourly[:,:,HPP] = L_followed_BAL_hourly[:,:,HPP]*mask_operation[:,:,HPP]
    P_STOR_hydro_stable_hourly[:,:,HPP] = P_STOR_hydro_stable_hourly[:,:,HPP]*mask_operation[:,:,HPP]
    P_STOR_hydro_flexible_hourly[:,:,HPP] = P_STOR_hydro_flexible_hourly[:,:,HPP]*mask_operation[:,:,HPP]
    P_STOR_wind_hourly[:,:,HPP] = P_STOR_wind_hourly[:,:,HPP]*mask_operation[:,:,HPP]
    P_STOR_solar_hourly[:,:,HPP] = P_STOR_solar_hourly[:,:,HPP]*mask_operation[:,:,HPP]
    P_STOR_pump_hourly[:,:,HPP] = P_STOR_pump_hourly[:,:,HPP]*mask_operation[:,:,HPP]
    L_followed_STOR_hourly[:,:,HPP] = L_followed_STOR_hourly[:,:,HPP]*mask_operation[:,:,HPP]
    

# [suppress] warnings of empty slices in case all-nan slices encountered
with warnings.catch_warnings():
    warnings.simplefilter('ignore', category = RuntimeWarning)
        
    # [loop] across all HPPs
    for HPP in range(HPP_number):
        
        # [calculate] yearly hydropower capacity factor for CONV
        CF_hydro_CONV_yearly[:,HPP] = (E_hydro_CONV_stable_yearly[:,HPP] + E_hydro_CONV_RoR_yearly[:,HPP])/((P_r_turb[HPP])*hrs_byyear)
        
        # [check] if user selected calibration run only, not needed to calculate BAL/STOR parameters
        if calibration_only == 0:
            # [calculate] hourly hydropower capacity factor for BAL (eq. S42)
            CF_hydro_BAL_hourly[:,:,HPP] = (P_BAL_hydro_stable_hourly[:,:,HPP] + P_BAL_hydro_flexible_hourly[:,:,HPP] + P_BAL_hydro_RoR_hourly[:,:,HPP])/(P_r_turb[HPP])
            
            # [calculate] hourly hydropower capacity factor for STOR (eq. S42)
            CF_hydro_STOR_hourly[:,:,HPP] = (P_STOR_hydro_stable_hourly[:,:,HPP] + P_STOR_hydro_flexible_hourly[:,:,HPP])/(P_r_turb[HPP])
            
            # [calculate] whether hydropower/turbine flow capacity is maxed out to determine regime
            cat_maxed_out_BAL[:,:,HPP] = np.logical_or((Q_in_RoR_hourly[:,:,HPP] > Q_max_turb[HPP] - Q_BAL_stable_hourly[:,:,HPP] - Q_BAL_flexible_hourly[:,:,HPP]), CF_hydro_BAL_hourly[:,:,HPP] >= 1).astype(int)
            cat_maxed_out_STOR[:,:,HPP] = np.logical_or((Q_in_RoR_hourly[:,:,HPP] > Q_max_turb[HPP] - Q_STOR_stable_hourly[:,:,HPP] - Q_STOR_flexible_hourly[:,:,HPP]), CF_hydro_STOR_hourly[:,:,HPP] >= 1).astype(int)
            
        # [loop] across all simulation years
        for y in range(len(simulation_years)):
                 
            # [loop] across all months of the year
            for m in range(months_yr):
                            
                # [calculate] average monthly inflow (m^3/s)
                Q_in_nat_monthly[m,y,HPP] = np.nanmean(Q_in_nat_hourly[int(positions[m,y]):int(positions[m+1,y]),y,HPP])
                
                # [calculate] average monthly outflows (m^3/s)
                Q_CONV_out_monthly[m,y,HPP] = np.nanmean(Q_CONV_out_hourly[int(positions[m,y]):int(positions[m+1,y]),y,HPP])
                if calibration_only == 0:
                    Q_BAL_out_monthly[m,y,HPP] = np.nanmean(Q_BAL_out_hourly[int(positions[m,y]):int(positions[m+1,y]),y,HPP])
                    Q_STOR_out_monthly[m,y,HPP] = np.nanmean(Q_STOR_out_hourly[int(positions[m,y]):int(positions[m+1,y]),y,HPP])
                    
                # [calculate] load profile by month
                L_norm_bymonth[m,y,HPP] = np.nanmean(L_norm[int(np.sum(days_year[range(m),y])*hrs_day) : int(np.sum(days_year[range(m+1),y])*hrs_day),y,HPP])
                
                # [calculate] power generation, converting hourly values (MW or MWh/h) to GWh/month
                E_hydro_CONV_stable_bymonth[m,y,HPP] = 1e-3*np.nansum(P_CONV_hydro_stable_hourly[int(positions[m,y]):int(positions[m+1,y]),y,HPP])
                E_hydro_CONV_RoR_bymonth[m,y,HPP] = 1e-3*np.nansum(P_CONV_hydro_RoR_hourly[int(positions[m,y]):int(positions[m+1,y]),y,HPP])
                E_hydro_CONV_total_bymonth[m,y,HPP] = E_hydro_CONV_stable_bymonth[m,y,HPP] + E_hydro_CONV_RoR_bymonth[m,y,HPP]
                
                # [calculate] average monthly hydraulic head as proxy for water level (m)
                h_CONV_bymonth[m,y,HPP] = np.nanmean(h_CONV_hourly[int(positions[m,y]):int(positions[m+1,y]),y,HPP])
                
                # [check] if user selected calibration run only, not needed to calculate BAL/STOR parameters
                if calibration_only == 0:
                    
                    # [calculate] power generation, converting hourly values (MW or MWh/h) to GWh/month
                    E_hydro_BAL_stable_bymonth[m,y,HPP] = 1e-3*np.nansum(P_BAL_hydro_stable_hourly[int(positions[m,y]):int(positions[m+1,y]),y,HPP])
                    E_solar_BAL_bymonth[m,y,HPP] = 1e-3*np.nansum(P_BAL_solar_hourly[int(positions[m,y]):int(positions[m+1,y]),y,HPP])
                    E_wind_BAL_bymonth[m,y,HPP] = 1e-3*np.nansum(P_BAL_wind_hourly[int(positions[m,y]):int(positions[m+1,y]),y,HPP])
                    E_hydro_BAL_flexible_bymonth[m,y,HPP] = 1e-3*np.nansum(P_BAL_hydro_flexible_hourly[int(positions[m,y]):int(positions[m+1,y]),y,HPP])
                    E_hydro_BAL_RoR_bymonth[m,y,HPP] = 1e-3*np.nansum(P_BAL_hydro_RoR_hourly[int(positions[m,y]):int(positions[m+1,y]),y,HPP])
                    E_hydro_BAL_total_bymonth[m,y,HPP] = E_hydro_BAL_stable_bymonth[m,y,HPP] + E_hydro_BAL_flexible_bymonth[m,y,HPP] + E_hydro_BAL_RoR_bymonth[m,y,HPP]
                    
                    E_hydro_STOR_stable_bymonth[m,y,HPP] = 1e-3*np.nansum(P_STOR_hydro_stable_hourly[int(positions[m,y]):int(positions[m+1,y]),y,HPP])
                    E_solar_STOR_bymonth[m,y,HPP] = 1e-3*np.nansum(P_STOR_solar_hourly[int(positions[m,y]):int(positions[m+1,y]),y,HPP])
                    E_wind_STOR_bymonth[m,y,HPP] = 1e-3*np.nansum(P_STOR_wind_hourly[int(positions[m,y]):int(positions[m+1,y]),y,HPP])
                    E_hydro_STOR_flexible_bymonth[m,y,HPP] = 1e-3*np.nansum(P_STOR_hydro_flexible_hourly[int(positions[m,y]):int(positions[m+1,y]),y,HPP])
                    E_hydro_STOR_pump_bymonth[m,y,HPP] = 1e-3*np.nansum(P_STOR_pump_hourly[int(positions[m,y]):int(positions[m+1,y]),y,HPP])
                    E_hydro_STOR_total_bymonth[m,y,HPP] = E_hydro_STOR_stable_bymonth[m,y,HPP] + E_hydro_STOR_flexible_bymonth[m,y,HPP] 
                    
                    # [calculate] average monthly hydraulic head as proxy for water level (m)
                    h_BAL_bymonth[m,y,HPP] = np.nanmean(h_BAL_hourly[int(positions[m,y]):int(positions[m+1,y]),y,HPP])
                    h_STOR_bymonth[m,y,HPP] = np.nanmean(h_STOR_hourly[int(positions[m,y]):int(positions[m+1,y]),y,HPP])
                    
                    # [calculate] average monthly storage volume
                    V_BAL_bymonth[m,y,HPP] = np.nanmean(V_BAL_hourly[int(positions[m,y]):int(positions[m+1,y]),y,HPP])
                    V_STOR_bymonth_upper[m,y,HPP] = np.nanmean(V_STOR_hourly_upper[int(positions[m,y]):int(positions[m+1,y]),y,HPP])
                    
                    # [calculate] binary variable indicating hydropower curtailment in given month
                    hydro_BAL_curtailment_factor_monthly[m,y,HPP] = np.nanmin(hydro_BAL_curtailment_factor_hourly[int(np.sum(days_year[range(m),y])*hrs_day) : int(np.sum(days_year[range(m+1),y])*hrs_day),y,HPP])
                    hydro_STOR_curtailment_factor_monthly[m,y,HPP] = np.nanmin(hydro_STOR_curtailment_factor_hourly[int(np.sum(days_year[range(m),y])*hrs_day) : int(np.sum(days_year[range(m+1),y])*hrs_day),y,HPP])
                    
                    # [calculate] monthly regime of hydropower flexibility (-1 = curtailed, 0 = flexibility, 0.5 = periodic saturation, 1 = full saturation, 1.5 = flexibility + pumping, 2 = periodic saturation + pumping)
                    cat_maxed_out_BAL_monthly[m,y,HPP] = np.mean(cat_maxed_out_BAL[int(positions[m,y]):int(positions[m+1,y]),y,HPP])
                    if hydro_BAL_curtailment_factor_monthly[m,y,HPP] == 0:
                        cat_maxed_out_BAL_monthly[m,y,HPP] = -1
                    if cat_maxed_out_BAL_monthly[m,y,HPP] > 0 and cat_maxed_out_BAL_monthly[m,y,HPP] < 1:
                        cat_maxed_out_BAL_monthly[m,y,HPP] = 0.5
                        
                    cat_maxed_out_STOR_monthly[m,y,HPP] = np.mean(cat_maxed_out_STOR[int(positions[m,y]):int(positions[m+1,y]),y,HPP])
                    if hydro_STOR_curtailment_factor_monthly[m,y,HPP] == 0:
                        cat_maxed_out_STOR_monthly[m,y,HPP] = -1
                    if cat_maxed_out_STOR_monthly[m,y,HPP] > 0 and cat_maxed_out_STOR_monthly[m,y,HPP] < 1:
                        cat_maxed_out_STOR_monthly[m,y,HPP] = 0.5
                    if E_hydro_STOR_pump_bymonth[m,y,HPP] > 0:
                        if cat_maxed_out_STOR_monthly[m,y,HPP] == 0.5:
                            cat_maxed_out_STOR_monthly[m,y,HPP] = 2
                        elif cat_maxed_out_STOR_monthly[m,y,HPP] == 0:
                            cat_maxed_out_STOR_monthly[m,y,HPP] = 1.5
                    
                    # [calculate] ELCC by month (MWh/h)
                    if np.nansum(L_followed_BAL_hourly[int(positions[m,y]):int(positions[m+1,y]),y,HPP]) > 0:
                        ELCC_BAL_bymonth[m,y,HPP] = np.nansum(L_followed_BAL_hourly[int(positions[m,y]):int(positions[m+1,y]),y,HPP])/days_year[m,y]/hrs_day
                    else:
                        ELCC_BAL_bymonth[m,y,HPP] = np.nan
                    
                    if np.nansum(L_followed_STOR_hourly[int(positions[m,y]):int(positions[m+1,y]),y,HPP]) > 0:
                        ELCC_STOR_bymonth[m,y,HPP] = np.nansum(L_followed_STOR_hourly[int(positions[m,y]):int(positions[m+1,y]),y,HPP])/days_year[m,y]/hrs_day
                    else:
                        ELCC_STOR_bymonth[m,y,HPP] = np.nan
                    
            
            # [read] vector with hours in each year
            hrs_year = range(int(hrs_byyear[y]))
            
            # [calculate] yearly power generation in MWh/year for RoR plants (since CONV calculation, where this is normally calculated beforehand as BAL/STOR input, was skipped)
            if HPP_category[HPP] == 'RoR':
                E_hydro_CONV_stable_yearly[y,HPP] = np.nansum(P_CONV_hydro_stable_hourly[hrs_year,y,HPP])
                E_hydro_CONV_RoR_yearly[y,HPP] = np.nansum(P_CONV_hydro_RoR_hourly[hrs_year,y,HPP])
                E_hydro_CONV_yearly[y,HPP] = E_hydro_CONV_stable_yearly[y,HPP] + E_hydro_CONV_RoR_yearly[y,HPP]
                CF_hydro_CONV_yearly[:,HPP] = (E_hydro_CONV_stable_yearly[:,HPP] + E_hydro_CONV_RoR_yearly[:,HPP])/((P_r_turb[HPP])*hrs_byyear)
            
            # [check] if user selected calibration run only, not needed to calculate BAL/STOR parameters
            if calibration_only == 0:
                # [arrange] yearly average outflow under optimal BAL solution (m^3/s)
                Q_BAL_out_yearly[y,HPP] = np.nanmean(Q_BAL_out_hourly[hrs_year,y,HPP])
                
                # [calculate] total flexible hydropower generation under optimal BAL solution in MWh/year (eq. S24)
                E_hydro_BAL_flexible_yearly[y,HPP] = np.nansum(P_BAL_hydro_flexible_hourly[hrs_year,y,HPP])
                        
                # [calculate] total stable hydropower generation under optimal BAL solution in MWh/year (eq. S24)
                E_hydro_BAL_stable_yearly[y,HPP] = np.nansum(P_BAL_hydro_stable_hourly[hrs_year,y,HPP])
                
                # [calculate] total stable + flexible hydropower generation under optimal BAL solution in MWh/year (eq. S24)
                E_hydro_BAL_nonRoR_yearly[y,HPP] = E_hydro_BAL_flexible_yearly[y,HPP] + E_hydro_BAL_stable_yearly[y,HPP]
                
                # [calculate] total RoR hydropower generation under optimal BAL solution in MWh/year (eq. S33)
                E_hydro_BAL_RoR_yearly[y,HPP] = np.nansum(P_BAL_hydro_RoR_hourly[hrs_year,y,HPP])
                
                # [calculate] total hydropower generation under optimal BAL solution in MWh/year (eq. S33)
                E_hydro_BAL_yearly[y,HPP] = E_hydro_BAL_nonRoR_yearly[y,HPP] + E_hydro_BAL_RoR_yearly[y,HPP]
                
                # [calculate] average CF for BAL
                CF_hydro_BAL_yearly[y,HPP] = np.nanmean(CF_hydro_BAL_hourly[hrs_year,y,HPP])
                
                # [calculate] ELCC by year in MWh/year (eq. S23)
                if np.nansum(L_followed_BAL_hourly[hrs_year,y,HPP]) > 0:
                    ELCC_BAL_yearly[y,HPP] = np.nansum(L_followed_BAL_hourly[hrs_year,y,HPP])
                else:
                    ELCC_BAL_yearly[y,HPP] = np.nan
                
                # [calculate] total solar and wind power generation under optimal BAL solution in MWh/year (eq. S25)
                E_solar_BAL_yearly[y,HPP] = np.nansum(P_BAL_solar_hourly[hrs_year,y,HPP])
                E_wind_BAL_yearly[y,HPP] = np.nansum(P_BAL_wind_hourly[hrs_year,y,HPP])
                
                # [arrange] yearly average outflow under optimal STOR solution (m^3/s)
                Q_STOR_out_yearly[y,HPP] = np.nanmean(Q_STOR_out_hourly[hrs_year,y,HPP])
    
                # [calculate] total flexible hydropower generation under optimal STOR solution in MWh/year (eq. S24)
                E_hydro_STOR_flexible_yearly[y,HPP] = np.nansum(P_STOR_hydro_flexible_hourly[hrs_year,y,HPP])
                
                # [calculate] total stable hydropower generation under optimal STOR solution in MWh/year (eq. S24)
                E_hydro_STOR_stable_yearly[y,HPP] = np.nansum(P_STOR_hydro_stable_hourly[hrs_year,y,HPP])
                
                # [calculate] total stable + flexible hydropower generation under optimal STOR solution in MWh/year (eq. S24)
                E_hydro_STOR_yearly[y,HPP] = E_hydro_STOR_flexible_yearly[y,HPP] + E_hydro_STOR_stable_yearly[y,HPP]
                
                # [calculate] total energy pumped up into reservoir in MWh/year
                E_hydro_STOR_pump_yearly[y,HPP] = np.nansum(P_STOR_pump_hourly[hrs_year,y,HPP])*eta_pump[HPP]
                
                # [calculate] average CF for BAL
                CF_hydro_STOR_yearly[y,HPP] = np.nanmean(CF_hydro_STOR_hourly[hrs_year,y,HPP])
                
                # [calculate] ELCC by year in MWh/year (eq. S23)
                if np.nansum(L_followed_STOR_hourly[hrs_year,y,HPP]) > 0:
                    ELCC_STOR_yearly[y,HPP] = np.nansum(L_followed_STOR_hourly[hrs_year,y,HPP])
                else:
                    ELCC_STOR_yearly[y,HPP] = np.nan
                            
                # [calculate] total solar and wind power generation under optimal STOR solution in MWh/year (eq. S24)
                E_solar_STOR_yearly[y,HPP] = np.nansum(P_STOR_solar_hourly[hrs_year,y,HPP])
                E_wind_STOR_yearly[y,HPP] = np.nansum(P_STOR_wind_hourly[hrs_year,y,HPP])
                

# [display] signal simulation end
print('')
print('simulation finished')

time_end = time.time()
print("time taken:", round((time_end - time_start), 3), "s")


# %% REVUB.6) Saving workspace and control file


# [create] folder if does not exist yet
if not os.path.exists(export_path):
    os.makedirs(export_path)
    
# [save] workspace
save_workspace(export_path)

# [define] the names of the sheets to copy
sheets_to_keep = ["Paths", "Hydropower plant parameters", "General parameters"]

# [loop] through all sheet names to keep the selected ones
for sheet_name in wb.sheetnames:
    if sheet_name not in sheets_to_keep:
        del wb[sheet_name]

# [save] copy as new file
wb.save(export_path + '\\_copy_control_file.xlsx')