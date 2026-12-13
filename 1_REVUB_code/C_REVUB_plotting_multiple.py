# -*- coding: utf-8 -*-
"""
Created on Tue Jan 21 16:43:56 2020

@author: ssterl
"""

##########################################
######### REVUB plotting results #########
##########################################

# 2019-present
# Author: Sebastian Sterl, Vrije Universiteit Brussel
# All equation, section &c. numbers refer to the REVUB manual.

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import numpy.matlib
import textwrap
import warnings
warnings.filterwarnings(action = 'ignore', message = 'Mean of empty slice')


# %% output_multiple.i) obtain relevant parameters

print('')

# [check] whether simulation results available
if calibration_only == 1:
    print('Error for system-level results: No dispatch simulation results available; disable calibration-only mode by setting calibration_only = 0')
    raise SystemExit

# [load] plotting parameters
parameters_plotting_multiple_list = np.array(parameters_plotting_multiple[0][0:].tolist())
parameters_plotting_multiple_values = np.array(parameters_plotting_multiple)[0:,1:]

# [set by user] select hydropower plant (by name) and year (starting count at one) for which to display results
plot_HPP_name_multiple = parameters_plotting_multiple_values[np.where(parameters_plotting_multiple_list == 'plot_HPP_multiple', True, False)][0]
plot_HPP_multiple = np.full(len(plot_HPP_name_multiple), np.nan)
for n in range(len(plot_HPP_name_multiple)):
    temp = plot_HPP_name_multiple.astype(str)[n]
    if temp == 'nan':
        plot_HPP_multiple[n] = -1
    else:
        if np.size(np.where(np.array(HPP_name) == temp)[0]) == 0:
            print('> Error: at least one hydropower plant selected for system-level plotting was not simulated')
            raise SystemExit
        plot_HPP_multiple[n] = np.where(np.array(HPP_name) == temp)[0].item()
plot_HPP_multiple = plot_HPP_multiple.astype(int)[plot_HPP_multiple.astype(int) >= 0]
HPP_number_multiple = len(plot_HPP_multiple)

# [find] HPPs simulated but excluded from visualisation run
HPP_excluded = np.setdiff1d(HPP_name, np.asarray(HPP_name)[plot_HPP_multiple])
HPP_included = HPP_name[~np.isin(HPP_name, HPP_excluded)]

# [stop] run in case any power plant selected doubly
if np.unique(plot_HPP_multiple).size != plot_HPP_multiple.size:
    print('> Error: at least one power plant has been entered more than once')
    raise SystemExit

plot_year_multiple = int(parameters_plotting_multiple_values[:,0][np.where(parameters_plotting_multiple_list == 'plot_year_multiple', True, False)][0]) - 1

# [set by user] select month of year (1 = Jan, 2 = Feb, &c.) and day of month, and number of days to display results
plot_month_multiple = int(parameters_plotting_multiple_values[:,0][np.where(parameters_plotting_multiple_list == 'plot_month_multiple', True, False)][0])
plot_day_month_multiple = int(parameters_plotting_multiple_values[:,0][np.where(parameters_plotting_multiple_list == 'plot_day_month_multiple', True, False)][0])
plot_num_days_multiple = int(parameters_plotting_multiple_values[:,0][np.where(parameters_plotting_multiple_list == 'plot_num_days_multiple', True, False)][0])

# [import] range of hours for calculating ramping envelopes
plot_ramping_range = int(parameters_plotting_multiple_values[:,0][np.where(parameters_plotting_multiple_list == 'plot_ramping_range', True, False)][0]) + 1

# [set by user] percentile value used to calculate exceedance probability of delivered power
p_exceedance = int(parameters_plotting_multiple_values[:,0][np.where(parameters_plotting_multiple_list == 'p_exceedance', True, False)][0])

# [set by user] select whether or not to plot ELCC (0 = no, 1 = yes)
plot_ELCC_line_multiple = int(parameters_plotting_multiple_values[:,0][np.where(parameters_plotting_multiple_list == 'plot_ELCC_line_multiple', True, False)][0])

# [set by user] total electricity demand to be met (MW) - these numbers are chosen for illustrative purposes only
P_total_av = parameters_plotting_multiple_values[:,0][np.where(parameters_plotting_multiple_list == 'P_total_av', True, False)][0]
P_total_av_series = parameters_plotting_multiple_values[np.where(parameters_plotting_multiple_list == 'P_total_av_series', True, False)][0].astype(float)
P_total_av_series = P_total_av_series[~np.isnan(P_total_av_series)]
choose_demand_type = int(parameters_plotting_multiple_values[:,0][np.where(parameters_plotting_multiple_list == 'choose_demand_type', True, False)][0])
L_norm_HPP = parameters_plotting_multiple_values[:,0][np.where(parameters_plotting_multiple_list == 'chosen_load', True, False)][0]

if choose_demand_type == 0:
    P_total_hourly = P_total_av*L_norm[:,:,np.where(np.array(HPP_name_data_load) == L_norm_HPP)[0][0]]
if choose_demand_type == 1:
    if len(P_total_av_series) != len(simulation_years):
        print('> Error: Demand time series {P_total_av_series} does not match simulation window -', len(simulation_years),'entries needed,', len(P_total_av_series), 'counted')
        raise SystemExit
    else:
        P_total_hourly = P_total_av_series*L_norm[:,:,np.where(np.array(HPP_name_data_load) == L_norm_HPP)[0][0]]
    

# %% output_multiple.ii) activate figures and tables

# [set by user] select which figures to produce (0 = no, 1 = yes)
Figure1_multiple_on = int(parameters_plotting_multiple_values[:,0][np.where(parameters_plotting_multiple_list == 'Figure1_multiple_on', True, False)][0])
Figure2_multiple_on = int(parameters_plotting_multiple_values[:,0][np.where(parameters_plotting_multiple_list == 'Figure2_multiple_on', True, False)][0])
Figure3_multiple_on = int(parameters_plotting_multiple_values[:,0][np.where(parameters_plotting_multiple_list == 'Figure3_multiple_on', True, False)][0])
Figure4_multiple_on = int(parameters_plotting_multiple_values[:,0][np.where(parameters_plotting_multiple_list == 'Figure4_multiple_on', True, False)][0])
Figure5_multiple_on = int(parameters_plotting_multiple_values[:,0][np.where(parameters_plotting_multiple_list == 'Figure5_multiple_on', True, False)][0])


# [set by user] select whether to produce output tables
tables_on_multiple = int(parameters_plotting_multiple_values[:,0][np.where(parameters_plotting_multiple_list == 'tables_on_multiple', True, False)][0])


# %% output_multiple.iii) calculate non-hydro flexibility needs

# [calculate] non-hydro-solar-wind (thermal) power contribution (difference between total and hydro-solar-wind)
P_BAL_thermal_hourly = P_total_hourly - np.nansum(P_BAL_hydro_stable_hourly[:,:,plot_HPP_multiple] + P_BAL_hydro_flexible_hourly[:,:,plot_HPP_multiple] + P_BAL_wind_hourly[:,:,plot_HPP_multiple] + P_BAL_solar_hourly[:,:,plot_HPP_multiple] + P_BAL_hydro_RoR_hourly[:,:,plot_HPP_multiple], axis = 2)
P_STOR_thermal_hourly = P_total_hourly - np.nansum(P_STOR_hydro_stable_hourly[:,:,plot_HPP_multiple] + P_STOR_hydro_flexible_hourly[:,:,plot_HPP_multiple] + P_STOR_wind_hourly[:,:,plot_HPP_multiple] + P_STOR_solar_hourly[:,:,plot_HPP_multiple] + P_BAL_hydro_RoR_hourly[:,:,plot_HPP_multiple] - P_STOR_pump_hourly[:,:,plot_HPP_multiple], axis = 2)

P_BAL_thermal_hourly[P_BAL_thermal_hourly < 0] = 0
P_STOR_thermal_hourly[P_STOR_thermal_hourly < 0] = 0

# [import] available capacity of thermal power
P_r_total_thermal = parameters_plotting_multiple_values[:,0][np.where(parameters_plotting_multiple_list == 'P_r_total_thermal', True, False)][0]
P_r_total_thermal_series = parameters_plotting_multiple_values[np.where(parameters_plotting_multiple_list == 'P_r_total_thermal_series', True, False)][0].astype(float)
P_r_total_thermal_series = P_r_total_thermal_series[~np.isnan(P_r_total_thermal_series)]

# [cap] thermal power to available capacity
# [in case] demand is static
if choose_demand_type == 0:
    P_BAL_thermal_hourly[P_BAL_thermal_hourly > P_r_total_thermal] = P_r_total_thermal
    P_STOR_thermal_hourly[P_STOR_thermal_hourly > P_r_total_thermal] = P_r_total_thermal

# [in case] demand is dynamic
if choose_demand_type == 1:
    
    if len(P_r_total_thermal_series) != len(simulation_years):
        print('> Error: Demand time series {P_r_total_thermal_series} does not match simulation window -', len(simulation_years),'entries needed,', len(P_r_total_thermal_series), 'counted')
        raise SystemExit
    else:
        
        for y in range(len(simulation_years)):
            temp_thermal = P_BAL_thermal_hourly[:,y]
            temp_thermal[temp_thermal > P_r_total_thermal_series[y]] = P_r_total_thermal_series[y]
            P_BAL_thermal_hourly[:,y] = temp_thermal
            
            temp_thermal = P_STOR_thermal_hourly[:,y]
            temp_thermal[temp_thermal > P_r_total_thermal_series[y]] = P_r_total_thermal_series[y]
            P_STOR_thermal_hourly[:,y] = temp_thermal

# [calculate] moments of unsatisfied power demand (LOLE)        
P_BAL_unsatisfied_hourly = P_total_hourly - P_BAL_thermal_hourly - np.nansum(P_BAL_hydro_stable_hourly[:,:,plot_HPP_multiple] + P_BAL_hydro_flexible_hourly[:,:,plot_HPP_multiple] + P_BAL_wind_hourly[:,:,plot_HPP_multiple] + P_BAL_solar_hourly[:,:,plot_HPP_multiple] + P_BAL_hydro_RoR_hourly[:,:,plot_HPP_multiple], axis = 2)
P_BAL_unsatisfied_hourly[P_BAL_unsatisfied_hourly < 0] = 0

P_STOR_unsatisfied_hourly = P_total_hourly - P_STOR_thermal_hourly - np.nansum(P_STOR_hydro_stable_hourly[:,:,plot_HPP_multiple] + P_STOR_hydro_flexible_hourly[:,:,plot_HPP_multiple] + P_STOR_wind_hourly[:,:,plot_HPP_multiple] + P_STOR_solar_hourly[:,:,plot_HPP_multiple] + P_BAL_hydro_RoR_hourly[:,:,plot_HPP_multiple] - P_STOR_pump_hourly[:,:,plot_HPP_multiple], axis = 2)
P_STOR_unsatisfied_hourly[P_STOR_unsatisfied_hourly < 0] = 0
        
# [calculate] excess (to-be-curtailed) power
P_BAL_curtailed_hourly = np.nansum(P_BAL_hydro_stable_hourly[:,:,plot_HPP_multiple] + P_BAL_hydro_flexible_hourly[:,:,plot_HPP_multiple] + P_BAL_wind_hourly[:,:,plot_HPP_multiple] + P_BAL_solar_hourly[:,:,plot_HPP_multiple] + P_BAL_hydro_RoR_hourly[:,:,plot_HPP_multiple], axis = 2) + P_BAL_thermal_hourly + P_BAL_unsatisfied_hourly - P_total_hourly
P_STOR_curtailed_hourly = np.nansum(P_STOR_hydro_stable_hourly[:,:,plot_HPP_multiple] + P_STOR_hydro_flexible_hourly[:,:,plot_HPP_multiple] + P_STOR_wind_hourly[:,:,plot_HPP_multiple] + P_STOR_solar_hourly[:,:,plot_HPP_multiple] + P_BAL_hydro_RoR_hourly[:,:,plot_HPP_multiple] - P_STOR_pump_hourly[:,:,plot_HPP_multiple], axis = 2) + P_STOR_thermal_hourly + P_STOR_unsatisfied_hourly - P_total_hourly

# [preallocate] extra variables for thermal power generation assessment
E_total_bymonth = np.zeros(shape = (months_yr,len(simulation_years)))
E_thermal_BAL_bymonth = np.zeros(shape = (months_yr,len(simulation_years)))
E_thermal_STOR_bymonth = np.zeros(shape = (months_yr,len(simulation_years)))
E_unsatisfied_BAL_bymonth = np.zeros(shape = (months_yr,len(simulation_years)))
E_unsatisfied_STOR_bymonth = np.zeros(shape = (months_yr,len(simulation_years)))
E_curtailed_BAL_bymonth = np.zeros(shape = (months_yr,len(simulation_years)))
E_curtailed_STOR_bymonth = np.zeros(shape = (months_yr,len(simulation_years)))

# [loop] across all years in the simulation
for y in range(len(simulation_years)):
    # [loop] across all months of the year, converting hourly values (MW or MWh/h) to GWh/month (see eq. S24, S25)
    for m in range(months_yr):
        E_total_bymonth[m,y] = 10**(-3)*np.sum(P_total_hourly[int(positions[m,y]):int(positions[m+1,y]),y])
        E_thermal_BAL_bymonth[m,y] = 10**(-3)*np.sum(P_BAL_thermal_hourly[int(positions[m,y]):int(positions[m+1,y]),y])
        E_thermal_STOR_bymonth[m,y] = 10**(-3)*np.sum(P_STOR_thermal_hourly[int(positions[m,y]):int(positions[m+1,y]),y])
        E_unsatisfied_BAL_bymonth[m,y] = 10**(-3)*np.sum(P_BAL_unsatisfied_hourly[int(positions[m,y]):int(positions[m+1,y]),y])
        E_unsatisfied_STOR_bymonth[m,y] = 10**(-3)*np.sum(P_STOR_unsatisfied_hourly[int(positions[m,y]):int(positions[m+1,y]),y])
        E_curtailed_BAL_bymonth[m,y] = 10**(-3)*np.sum(P_BAL_curtailed_hourly[int(positions[m,y]):int(positions[m+1,y]),y])
        E_curtailed_STOR_bymonth[m,y] = 10**(-3)*np.sum(P_STOR_curtailed_hourly[int(positions[m,y]):int(positions[m+1,y]),y])


# %% Figure (total) 1-3

# [read] vector with hours in each year
hrs_year = range(int(hrs_byyear[plot_year_multiple]))

# [identify] index of day of month to plot
plot_day_load = np.sum(days_year[range(plot_month_multiple - 1),plot_year_multiple]) + plot_day_month_multiple - 1

# [strings] string arrays containing the names and abbreviations of the different months
months_names_full = np.array(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
months_names_short = np.array(["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"])
months_byyear = np.empty(shape = (months_yr,len(simulation_years)), dtype = 'object')

# [arrange] create string for each month-year combination in the time series
for y in range(len(simulation_years)):
    for m in range(months_yr):
        months_byyear[m,y] = months_names_full[m] + str(simulation_years[y])

# [arrange] create string for each day-month-year combination in the time series
days_bymonth_byyear = np.empty(shape = (int(np.max(days_year)), months_yr,len(simulation_years)), dtype = 'object')
for y in range(len(simulation_years)):
    for m in range(months_yr):
        for d in range(int(days_year[m,y])):
            days_bymonth_byyear[d,m,y] = str(d+1) + months_names_full[m] + 'Yr' + str(y+1)

days_bymonth_byyear_axis = (np.transpose(days_bymonth_byyear[:,:,plot_year_multiple])).ravel()
days_bymonth_byyear_axis = numpy.append(days_bymonth_byyear_axis, 'NextYear')
days_bymonth_byyear_axis = list(filter(None, days_bymonth_byyear_axis))


# [figure]
if Figure1_multiple_on == 1:
    # [plot] average monthly power mix in user-selected year
    fig = plt.figure()
    area_mix_BAL_bymonth = [np.nansum(E_hydro_BAL_stable_bymonth[:,plot_year_multiple,plot_HPP_multiple], axis = 1), np.nansum(E_hydro_BAL_flexible_bymonth[:,plot_year_multiple,plot_HPP_multiple], axis = 1), np.nansum(E_wind_BAL_bymonth[:,plot_year_multiple,plot_HPP_multiple], axis = 1), np.nansum(E_solar_BAL_bymonth[:,plot_year_multiple,plot_HPP_multiple], axis = 1), np.nansum(E_hydro_BAL_RoR_bymonth[:,plot_year_multiple,plot_HPP_multiple], axis = 1), E_thermal_BAL_bymonth[:,plot_year_multiple], E_unsatisfied_BAL_bymonth[:,plot_year_multiple], -1*E_curtailed_BAL_bymonth[:,plot_year_multiple]]/days_year[:,plot_year_multiple]*10**3/hrs_day
    labels_generation_BAL = ['Hydropower (stable)', 'Hydropower (flexible)', 'Wind power', 'Solar power', 'Hydropower (RoR)', 'Thermal/imports', 'Unsatisfied', 'Curtailed/exports']
    plt.stackplot(np.array(range(months_yr)), area_mix_BAL_bymonth, labels = labels_generation_BAL, colors = [colour_hydro_stable, colour_hydro_flexible, colour_wind, colour_solar, colour_hydro_RoR, colour_thermal, colour_unsatisfied, colour_curtailed])
    plt.plot(np.array(range(months_yr)), E_total_bymonth[:,plot_year_multiple]/days_year[:,plot_year_multiple]*10**3/hrs_day, label = 'Total load', color = 'black', linewidth = 3)
    if plot_ELCC_line_multiple == 1: plt.plot(np.array(range(months_yr)), np.nansum(ELCC_BAL_bymonth[:,plot_year_multiple,plot_HPP_multiple], axis = 1), label = 'ELCC$_{tot}$', color = 'black', linestyle = '--', linewidth = 3)
    plt.legend(loc = 'center left', bbox_to_anchor = (1, 0.5))
    plt.xticks(np.array(range(months_yr)), months_names_full, rotation = 'vertical')
    plt.ylabel('Power generation (MWh/h)')
    plt.title('Monthly power generation (selected year #' + str(plot_year_multiple + 1) + ', BAL)')
    plt.savefig(path_results + '\\' + 'Total_Fig1_' + 'y' + str(plot_year_multiple + 1) + '.png', dpi = 300, bbox_inches = 'tight')
    print('> Saving Figure 1 (multiple)')


# [figure]
if Figure2_multiple_on == 1:
    # [plot] power mix by year
    fig = plt.figure()
    E_generated_BAL_bymonth_sum = [np.nansum(np.sum(E_hydro_BAL_stable_bymonth[:,:,plot_HPP_multiple], axis = 0), axis = 1), np.nansum(np.sum(E_hydro_BAL_flexible_bymonth[:,:,plot_HPP_multiple], axis = 0), axis = 1), np.nansum(np.sum(E_wind_BAL_bymonth[:,:,plot_HPP_multiple], axis = 0), axis = 1), np.nansum(np.sum(E_solar_BAL_bymonth[:,:,plot_HPP_multiple], axis = 0), axis = 1), np.nansum(np.sum(E_hydro_BAL_RoR_bymonth[:,:,plot_HPP_multiple], axis = 0), axis = 1), np.sum(E_thermal_BAL_bymonth, axis = 0), np.sum(E_unsatisfied_BAL_bymonth, axis = 0), -1*np.sum(E_curtailed_BAL_bymonth, axis = 0)]
    plt.bar(np.array(range(len(simulation_years))), E_generated_BAL_bymonth_sum[0], bottom = np.sum(E_generated_BAL_bymonth_sum[0:0], axis = 0), label = 'Hydropower (stable)', color = colour_hydro_stable)
    plt.bar(np.array(range(len(simulation_years))), E_generated_BAL_bymonth_sum[1], bottom = np.sum(E_generated_BAL_bymonth_sum[0:1], axis = 0), label = 'Hydropower (flexible)', color = colour_hydro_flexible)
    plt.bar(np.array(range(len(simulation_years))), E_generated_BAL_bymonth_sum[2], bottom = np.sum(E_generated_BAL_bymonth_sum[0:2], axis = 0), label = 'Wind power', color = colour_wind)
    plt.bar(np.array(range(len(simulation_years))), E_generated_BAL_bymonth_sum[3], bottom = np.sum(E_generated_BAL_bymonth_sum[0:3], axis = 0), label = 'Solar power', color = colour_solar)
    plt.bar(np.array(range(len(simulation_years))), E_generated_BAL_bymonth_sum[4], bottom = np.sum(E_generated_BAL_bymonth_sum[0:4], axis = 0), label = 'Hydropower (RoR)', color = colour_hydro_RoR)
    plt.bar(np.array(range(len(simulation_years))), E_generated_BAL_bymonth_sum[5], bottom = np.sum(E_generated_BAL_bymonth_sum[0:5], axis = 0), label = 'Thermal/imports', color = colour_thermal)
    plt.bar(np.array(range(len(simulation_years))), E_generated_BAL_bymonth_sum[6], bottom = np.sum(E_generated_BAL_bymonth_sum[0:6], axis = 0), label = 'Unsatisfied', color = colour_unsatisfied)
    plt.bar(np.array(range(len(simulation_years))), E_generated_BAL_bymonth_sum[7], bottom = np.sum(E_generated_BAL_bymonth_sum[0:7], axis = 0), label = 'Curtailed/exports', color = colour_curtailed)
    plt.plot(np.array(range(len(simulation_years))), np.sum(E_total_bymonth, axis = 0), label = 'Total load', color = 'black', linewidth = 3)
    if plot_ELCC_line_multiple == 1: plt.plot(np.array(range(len(simulation_years))), np.nansum(ELCC_BAL_yearly[:,plot_HPP_multiple], axis = 1)/10**3, label = 'ELCC$_{tot}$', color = 'black', linestyle = '--', linewidth = 3)
    plt.legend(loc = 'center left', bbox_to_anchor = (1, 0.5))
    plt.xticks(np.array(range(len(simulation_years))), np.array(range(len(simulation_years))) + 1)
    plt.xlabel('year')
    plt.ylabel('Power generation (GWh/year)')
    plt.ylim([0, np.nanmax(np.sum(E_generated_BAL_bymonth_sum, axis = 0))*1.1])
    plt.title('Multiannual generation (BAL)')
    plt.savefig(path_results + '\\' + 'Total_Fig2.png', dpi = 300, bbox_inches = 'tight')
    print('> Saving Figure 2 (multiple)')


# [figure]
if Figure3_multiple_on == 1:
    # [plot] power mix for selected days of selected month
    fig = plt.figure()
    area_mix_full = [np.nansum(P_BAL_hydro_stable_hourly[hrs_year,plot_year_multiple,plot_HPP_multiple[:,np.newaxis]], axis = 0), np.nansum(P_BAL_hydro_flexible_hourly[hrs_year,plot_year_multiple,plot_HPP_multiple[:,np.newaxis]], axis = 0), np.nansum(P_BAL_wind_hourly[hrs_year,plot_year_multiple,plot_HPP_multiple[:,np.newaxis]], axis = 0), np.nansum(P_BAL_solar_hourly[hrs_year,plot_year_multiple,plot_HPP_multiple[:,np.newaxis]], axis = 0), np.nansum(P_BAL_hydro_RoR_hourly[hrs_year,plot_year_multiple,plot_HPP_multiple[:,np.newaxis]], axis = 0), P_BAL_thermal_hourly[hrs_year,plot_year_multiple], P_BAL_unsatisfied_hourly[hrs_year,plot_year_multiple], -1*P_BAL_curtailed_hourly[hrs_year,plot_year_multiple]]
    plt.stackplot(np.array(hrs_year), area_mix_full, labels = labels_generation_BAL, colors = [colour_hydro_stable, colour_hydro_flexible, colour_wind, colour_solar, colour_hydro_RoR, colour_thermal, colour_unsatisfied, colour_curtailed])
    plt.plot(np.array(hrs_year), P_total_hourly[hrs_year,plot_year_multiple], label = 'Total load', color = 'black', linewidth = 3)
    if plot_ELCC_line_multiple == 1: plt.plot(np.array(hrs_year), np.nansum(L_followed_BAL_hourly[hrs_year,plot_year_multiple,plot_HPP_multiple[:,np.newaxis]], axis = 0), label = 'ELCC$_{tot}$', color = 'black', linestyle = '--', linewidth = 3)
    plt.legend(loc = 'center left', bbox_to_anchor = (1, 0.5))
    plt.xticks(np.array(np.arange(hrs_year[0],hrs_year[-1] + hrs_day,hrs_day)), days_bymonth_byyear_axis)
    plt.xlim([hrs_day*plot_day_load, hrs_day*(plot_day_load + plot_num_days_multiple)])
    plt.ylim([0, np.nanmax(np.sum(area_mix_full, axis = 0)*1.1)])
    plt.xlabel('Day of the year')
    plt.ylabel('Power generation (MWh/h)')
    plt.title('Daily generation & load profiles (BAL)')
    plt.savefig(path_results + '\\' + 'Total_Fig3_' + 'y' + str(plot_year_multiple + 1) + 'm' + str(plot_month_multiple) + 'd' + str(plot_day_month_multiple) + '_' + str(plot_num_days_multiple) + 'days.png', dpi = 300, bbox_inches = 'tight')
    print('> Saving Figure 3 (multiple)')


# [check] if STOR scenario available
if option_storage == 1 and np.min(STOR_break[plot_HPP_multiple]) == 0:
    
    # [figure]
    if Figure1_multiple_on == 1:
        # [plot] average monthly power mix in user-selected year
        fig = plt.figure()
        area_mix_STOR_bymonth = [np.nansum(E_hydro_STOR_stable_bymonth[:,plot_year_multiple,plot_HPP_multiple], axis = 1), np.nansum(E_hydro_STOR_flexible_bymonth[:,plot_year_multiple,plot_HPP_multiple], axis = 1), np.nansum(E_wind_STOR_bymonth[:,plot_year_multiple,plot_HPP_multiple], axis = 1), np.nansum(E_solar_STOR_bymonth[:,plot_year_multiple,plot_HPP_multiple] - E_hydro_STOR_pump_bymonth[:,plot_year_multiple,plot_HPP_multiple], axis = 1), np.nansum(E_hydro_BAL_RoR_bymonth[:,plot_year_multiple,plot_HPP_multiple], axis = 1), E_thermal_STOR_bymonth[:,plot_year_multiple], E_unsatisfied_STOR_bymonth[:,plot_year_multiple], -1*E_curtailed_STOR_bymonth[:,plot_year_multiple]]/days_year[:,plot_year_multiple]*10**3/hrs_day
        labels_generation_STOR = ['Hydropower (stable)', 'Hydropower (flexible)', 'Wind power', 'Solar power', 'Hydropower (RoR)', 'Thermal/imports', 'Unsatisfied', 'Curtailed/exports']
        plt.stackplot(np.array(range(months_yr)), area_mix_STOR_bymonth, labels = labels_generation_STOR, colors = [colour_hydro_stable, colour_hydro_flexible, colour_wind, colour_solar, colour_hydro_RoR, colour_thermal, colour_unsatisfied, colour_curtailed])
        plt.fill_between(np.array(range(months_yr)), -1*np.nansum(E_hydro_STOR_pump_bymonth[:,plot_year_multiple,plot_HPP_multiple], axis = 1), label = 'Stored', facecolor = colour_hydro_pumped)
        plt.plot(np.array(range(months_yr)), E_total_bymonth[:,plot_year_multiple]/days_year[:,plot_year_multiple]*10**3/hrs_day, label = 'Total load', color = 'black', linewidth = 3)
        if plot_ELCC_line_multiple == 1: plt.plot(np.array(range(months_yr)), np.nansum(ELCC_STOR_bymonth[:,plot_year_multiple,plot_HPP_multiple], axis = 1), label = 'ELCC$_{tot}$', color = 'black', linestyle = '--', linewidth = 3)
        plt.plot(np.array(range(months_yr)), np.zeros(months_yr), color = 'black', linewidth = 1)
        plt.legend(loc = 'center left', bbox_to_anchor = (1, 0.5))
        plt.xticks(np.array(range(months_yr)),months_names_full, rotation = 'vertical')
        plt.ylabel('Power generation (MWh/h)')
        plt.title('monthly power generation (selected year #' + str(plot_year_multiple + 1) + ', STOR)')
        plt.savefig(path_results + '\\' + 'Total_Fig1_' + 'y' + str(plot_year_multiple + 1) + '_b.png', dpi = 300, bbox_inches = 'tight')
        print('> Saving Figure 1b (multiple)')
    
    
    # [figure]
    if Figure2_multiple_on == 1:
        # [plot] power mix by year
        fig = plt.figure()
        E_generated_STOR_bymonth_sum = [np.nansum(np.sum(E_hydro_STOR_stable_bymonth[:,:,plot_HPP_multiple], axis = 0), axis = 1), np.nansum(np.sum(E_hydro_STOR_flexible_bymonth[:,:,plot_HPP_multiple], axis = 0), axis = 1), np.nansum(np.sum(E_wind_STOR_bymonth[:,:,plot_HPP_multiple], axis = 0), axis = 1), np.nansum(np.sum(E_solar_STOR_bymonth[:,:,plot_HPP_multiple] - E_hydro_STOR_pump_bymonth[:,:,plot_HPP_multiple], axis = 0), axis = 1), np.nansum(np.sum(E_hydro_BAL_RoR_bymonth[:,:,plot_HPP_multiple], axis = 0), axis = 1), np.sum(E_thermal_STOR_bymonth, axis = 0), np.sum(E_unsatisfied_STOR_bymonth, axis = 0), -1*np.sum(E_curtailed_STOR_bymonth, axis = 0)]
        plt.bar(np.array(range(len(simulation_years))), E_generated_STOR_bymonth_sum[0], bottom = np.sum(E_generated_STOR_bymonth_sum[0:0], axis = 0), label = 'Hydropower (stable)', color = colour_hydro_stable)
        plt.bar(np.array(range(len(simulation_years))), E_generated_STOR_bymonth_sum[1], bottom = np.sum(E_generated_STOR_bymonth_sum[0:1], axis = 0), label = 'Hydropower (flexible)', color = colour_hydro_flexible)
        plt.bar(np.array(range(len(simulation_years))), E_generated_STOR_bymonth_sum[2], bottom = np.sum(E_generated_STOR_bymonth_sum[0:2], axis = 0), label = 'Wind power', color = colour_wind)
        plt.bar(np.array(range(len(simulation_years))), E_generated_STOR_bymonth_sum[3], bottom = np.sum(E_generated_STOR_bymonth_sum[0:3], axis = 0), label = 'Solar power', color = colour_solar)
        plt.bar(np.array(range(len(simulation_years))), E_generated_STOR_bymonth_sum[4], bottom = np.sum(E_generated_STOR_bymonth_sum[0:4], axis = 0), label = 'Hydropower (RoR)', color = colour_hydro_RoR)
        plt.bar(np.array(range(len(simulation_years))), E_generated_STOR_bymonth_sum[5], bottom = np.sum(E_generated_STOR_bymonth_sum[0:5], axis = 0), label = 'Thermal/imports', color = colour_thermal)
        plt.bar(np.array(range(len(simulation_years))), E_generated_STOR_bymonth_sum[6], bottom = np.sum(E_generated_STOR_bymonth_sum[0:6], axis = 0), label = 'Unsatisfied', color = colour_unsatisfied)
        plt.bar(np.array(range(len(simulation_years))), E_generated_STOR_bymonth_sum[7], bottom = np.sum(E_generated_STOR_bymonth_sum[0:7], axis = 0), label = 'Curtailed/exports', color = colour_curtailed)
        plt.bar(np.array(range(len(simulation_years))), -1*np.nansum(np.sum(E_hydro_STOR_pump_bymonth[:,:,plot_HPP_multiple], axis = 0), axis = 1), label = 'Stored', color = colour_hydro_pumped)
        plt.plot(np.array(range(len(simulation_years))), np.sum(E_total_bymonth, axis = 0), label = 'Total load', color = 'black', linewidth = 3)
        if plot_ELCC_line_multiple == 1: plt.plot(np.array(range(len(simulation_years))), np.nansum(ELCC_STOR_yearly[:,plot_HPP_multiple], axis = 1)/10**3, label = 'ELCC$_{tot}$', color = 'black', linestyle = '--', linewidth = 3)
        plt.plot(np.array(range(len(simulation_years))), np.zeros(len(simulation_years)), color = 'black', linewidth = 1)
        plt.legend(loc = 'center left', bbox_to_anchor = (1, 0.5))
        plt.xticks(np.array(range(len(simulation_years))), np.array(range(len(simulation_years))) + 1)
        plt.xlabel('year')
        plt.ylabel('Power generation (GWh/year)')
        plt.ylim([np.nanmin(-1*np.sum(E_hydro_STOR_pump_bymonth[:,:,plot_HPP_multiple], axis = 0))*1.1, np.nanmax(np.sum(E_generated_STOR_bymonth_sum, axis = 0))*1.1])
        plt.title('Multiannual generation (STOR)')
        plt.savefig(path_results + '\\' + "Total_Fig2_b.png", dpi = 300, bbox_inches = 'tight')
        print('> Saving Figure 2b (multiple)')
    
    
    # [figure]
    if Figure3_multiple_on == 1:
        # [plot] power mix for selected days of selected month
        fig = plt.figure()
        area_mix_full = [np.nansum(P_STOR_hydro_stable_hourly[hrs_year,plot_year_multiple,plot_HPP_multiple[:,np.newaxis]], axis = 0), np.nansum(P_STOR_hydro_flexible_hourly[hrs_year,plot_year_multiple,plot_HPP_multiple[:,np.newaxis]], axis = 0), np.nansum(P_STOR_wind_hourly[hrs_year,plot_year_multiple,plot_HPP_multiple[:,np.newaxis]], axis = 0), np.nansum(P_STOR_solar_hourly[hrs_year,plot_year_multiple,plot_HPP_multiple[:,np.newaxis]] - P_STOR_pump_hourly[hrs_year,plot_year_multiple,plot_HPP_multiple[:,np.newaxis]], axis = 0), np.nansum(P_BAL_hydro_RoR_hourly[hrs_year,plot_year_multiple,plot_HPP_multiple[:,np.newaxis]], axis = 0), P_STOR_thermal_hourly[hrs_year,plot_year_multiple], P_STOR_unsatisfied_hourly[hrs_year,plot_year_multiple], -1*P_STOR_curtailed_hourly[hrs_year,plot_year_multiple]]
        plt.stackplot(np.array(hrs_year), area_mix_full, labels = labels_generation_STOR, colors = [colour_hydro_stable, colour_hydro_flexible, colour_wind, colour_solar, colour_hydro_RoR, colour_thermal, colour_unsatisfied, colour_curtailed])
        plt.fill_between(np.array(hrs_year), -1*np.nansum(P_STOR_pump_hourly[hrs_year,plot_year_multiple,plot_HPP_multiple[:,np.newaxis]], axis = 0), label = 'Stored', color = colour_hydro_pumped)
        plt.plot(np.array(hrs_year), P_total_hourly[hrs_year,plot_year_multiple], label = 'Total load', color = 'black', linewidth = 3)
        if plot_ELCC_line_multiple == 1: plt.plot(np.array(hrs_year), np.nansum(L_followed_STOR_hourly[hrs_year,plot_year_multiple,plot_HPP_multiple[:,np.newaxis]], axis = 0), label = 'ELCC$_{tot}$', color = 'black', linestyle = '--', linewidth = 3)
        plt.plot(np.array(hrs_year), np.zeros(len(hrs_year)), color = 'black', linewidth = 1)
        plt.legend(loc = 'center left', bbox_to_anchor = (1, 0.5))
        plt.xticks(np.array(np.arange(hrs_year[0],hrs_year[-1] + hrs_day,hrs_day)), days_bymonth_byyear_axis)
        plt.xlim([hrs_day*plot_day_load, hrs_day*(plot_day_load + plot_num_days_multiple)])
        plt.ylim([np.nanmin(-1*np.nansum(P_STOR_pump_hourly[hrs_year,plot_year_multiple,plot_HPP_multiple[:,np.newaxis]], axis = 0))*1.1, np.nanmax(np.sum(area_mix_full, axis = 0)*1.1)])
        plt.xlabel('Day of the year')
        plt.ylabel('Power generation (MWh/h)')
        plt.title('Daily generation & load profiles (STOR)')
        plt.savefig(path_results + '\\' + 'Total_Fig3_' + 'y' + str(plot_year_multiple + 1) + 'm' + str(plot_month_multiple) + 'd' + str(plot_day_month_multiple) + '_' + str(plot_num_days_multiple) + 'days_b.png', dpi = 300, bbox_inches = 'tight')
        print('> Saving Figure 3b (multiple)')


# %% output_multiple.iv) Calculate hydro and non-hydro ramping needs

# [preallocate] ramping needs
ramp_vector_thermal_BAL = np.full([int(np.max(positions)), plot_ramping_range], np.nan)
ramp_vector_hydro_BAL = np.full([int(np.max(positions)), plot_ramping_range, HPP_number_multiple], np.nan)
ramp_thermal_mean_upward_BAL = np.full([plot_ramping_range], np.nan)
ramp_thermal_mean_downward_BAL = np.full([plot_ramping_range], np.nan)
ramp_hydro_mean_upward_BAL = np.full([plot_ramping_range], np.nan)
ramp_hydro_mean_downward_BAL = np.full([plot_ramping_range], np.nan)

# [loop] across user-defined range of hours for thermal power
for r in range(plot_ramping_range):
    
    # [loop] across hours in selected year
    for n in range(len(hrs_year) - r):
        
        # [calculate] difference between successive time steps with distance r
        ramp_vector_thermal_BAL[n, r] = P_BAL_thermal_hourly[n + r, plot_year_multiple] - P_BAL_thermal_hourly[n, plot_year_multiple]
    
    # [calculate] average
    temp_ramp_vector = ramp_vector_thermal_BAL[:, r]
    ramp_thermal_mean_upward_BAL[r] = np.nanmean(temp_ramp_vector[np.where(temp_ramp_vector > 0)])
    ramp_thermal_mean_downward_BAL[r] = np.nanmean(temp_ramp_vector[np.where(temp_ramp_vector < 0)])

# [loop] across user-defined range of hours for hydropower
for r in range(plot_ramping_range):
    
    # [loop] across hours in selected year
    for n in range(len(hrs_year) - r):
        
        # [loop] across hydropower plants
        for HPP in range(HPP_number_multiple):
            
            HPP_select = plot_HPP_multiple[HPP]
            
            # [skip] iteration in case plant not operated flexibly
            if HPP_category[HPP_select] == 'RoR':
                continue
            
            # [calculate] difference between successive time steps with distance r
            ramp_vector_hydro_BAL[n, r, HPP_select] = P_BAL_hydro_flexible_hourly[n + r, plot_year_multiple, HPP_select] - P_BAL_hydro_flexible_hourly[n, plot_year_multiple, HPP_select]
        
    # [calculate] average ramping for each hour across the sum of hydropower plants
    temp_ramp_vector = np.nansum(ramp_vector_hydro_BAL[:, r, :], axis = 1)
    ramp_hydro_mean_upward_BAL[r] = np.nanmean(temp_ramp_vector[np.where(temp_ramp_vector > 0)])
    ramp_hydro_mean_downward_BAL[r] = np.nanmean(temp_ramp_vector[np.where(temp_ramp_vector < 0)])


# [establish] ramping envelopes
ramp_thermal_envelope_BAL = np.stack((ramp_thermal_mean_upward_BAL, ramp_thermal_mean_downward_BAL))
ramp_thermal_envelope_BAL[np.isnan(ramp_thermal_envelope_BAL)] = 0
ramp_hydro_envelope_BAL = np.stack((ramp_hydro_mean_upward_BAL, ramp_hydro_mean_downward_BAL))
ramp_hydro_envelope_BAL[np.isnan(ramp_hydro_envelope_BAL)] = 0

# [calculate] total capacity capable of ramping
active_category = (plot_year_multiple >= year_operation_start - year_start) & (plot_year_multiple <= year_operation_end - year_start)
P_r_total_ramping_hydro = np.nansum(P_r_turb[plot_HPP_multiple][np.where((np.asarray(HPP_category)[plot_HPP_multiple] != 'RoR') & (active_category[plot_HPP_multiple] == True))])

# [preallocate] ramping speeds
ramp_hydro_envelope_BAL_speed = np.full([2, plot_ramping_range], np.nan)
ramp_thermal_envelope_BAL_speed = np.full([2, plot_ramping_range], np.nan)


# [check] if STOR scenario available
if option_storage == 1 and np.min(STOR_break[plot_HPP_multiple]) == 0:

    # [preallocate] ramping needs
    ramp_vector_thermal_STOR = np.full([int(np.max(positions)), plot_ramping_range], np.nan)
    ramp_vector_hydro_STOR = np.full([int(np.max(positions)), plot_ramping_range, HPP_number_multiple], np.nan)
    ramp_thermal_mean_upward_STOR = np.full([plot_ramping_range], np.nan)
    ramp_thermal_mean_downward_STOR = np.full([plot_ramping_range], np.nan)
    ramp_hydro_mean_upward_STOR = np.full([plot_ramping_range], np.nan)
    ramp_hydro_mean_downward_STOR = np.full([plot_ramping_range], np.nan)

    # [loop] across user-defined range of hours for thermal power
    for r in range(plot_ramping_range):
        
        # [loop] across hours in selected year
        for n in range(len(hrs_year) - r):
            
            # [calculate] difference between successive time steps with distance r
            ramp_vector_thermal_STOR[n, r] = P_STOR_thermal_hourly[n + r, plot_year_multiple] - P_STOR_thermal_hourly[n, plot_year_multiple]
        
        # [calculate] average
        temp_ramp_vector = ramp_vector_thermal_STOR[:, r]
        ramp_thermal_mean_upward_STOR[r] = np.nanmean(temp_ramp_vector[np.where(temp_ramp_vector > 0)])
        ramp_thermal_mean_downward_STOR[r] = np.nanmean(temp_ramp_vector[np.where(temp_ramp_vector < 0)])
        
        
    # [loop] across user-defined range of hours for hydropower
    for r in range(plot_ramping_range):
        
        # [loop] across hours in selected year
        for n in range(len(hrs_year) - r):
            
            # [loop] across hydropower plants
            for HPP in range(HPP_number_multiple):
                
                HPP_select = plot_HPP_multiple[HPP]
                
                # [skip] iteration in case plant not operated flexibly
                if HPP_category[HPP_select] == 'RoR':
                    continue
                
                # [calculate] difference between successive time steps with distance r
                ramp_vector_hydro_STOR[n, r, HPP_select] = P_STOR_hydro_flexible_hourly[n + r, plot_year_multiple, HPP_select] - P_STOR_hydro_flexible_hourly[n, plot_year_multiple, HPP_select]
            
        # [calculate] average ramping for each hour across the sum of hydropower plants
        temp_ramp_vector = np.nansum(ramp_vector_hydro_STOR[:, r, :], axis = 1)
        ramp_hydro_mean_upward_STOR[r] = np.nanmean(temp_ramp_vector[np.where(temp_ramp_vector > 0)])
        ramp_hydro_mean_downward_STOR[r] = np.nanmean(temp_ramp_vector[np.where(temp_ramp_vector < 0)])
    
    # [establish] ramping envelopes
    ramp_thermal_envelope_STOR = np.stack((ramp_thermal_mean_upward_STOR, ramp_thermal_mean_downward_STOR))
    ramp_thermal_envelope_STOR[np.isnan(ramp_thermal_envelope_STOR)] = 0
    ramp_hydro_envelope_STOR = np.stack((ramp_hydro_mean_upward_STOR, ramp_hydro_mean_downward_STOR))
    ramp_hydro_envelope_STOR[np.isnan(ramp_hydro_envelope_STOR)] = 0

    # [preallocate] ramping speeds
    ramp_hydro_envelope_STOR_speed = np.full([2, plot_ramping_range], np.nan)
    ramp_thermal_envelope_STOR_speed = np.full([2, plot_ramping_range], np.nan)


# %% Figure (total) 4

# [figure]
if Figure4_multiple_on == 1:
    # [plot] thermal and hydro ramping envelopes
    fig, (ax1, ax2) = plt.subplots(1,2)
    ax1.plot(range(plot_ramping_range), ramp_hydro_envelope_BAL[0,:], color = colour_hydro_flexible, linestyle = '--', label = ('hydro'))
    ax1.plot(range(plot_ramping_range), ramp_hydro_envelope_BAL[1,:], color = colour_hydro_flexible, linestyle = '--')
    ax1.plot(range(plot_ramping_range), ramp_thermal_envelope_BAL[0,:], color = colour_thermal, linestyle = '-.', label = ('thermal'))
    ax1.plot(range(plot_ramping_range), ramp_thermal_envelope_BAL[1,:], color = colour_thermal, linestyle = '-.')
    ax1.set_xlabel('Time (hours)')
    ax1.set_ylabel('Average ramping needs (MW)')
    
    # [loop] across hours to calculate relative ramping speed
    for r in range(1, plot_ramping_range):
        ramp_hydro_envelope_BAL_speed[:, r] = ramp_hydro_envelope_BAL[:, r]/P_r_total_ramping_hydro/r
        if choose_demand_type == 0:
            ramp_thermal_envelope_BAL_speed[:, r] = ramp_thermal_envelope_BAL[:, r]/P_r_total_thermal/r
        if choose_demand_type == 1:
            ramp_thermal_envelope_BAL_speed[:, r] = ramp_thermal_envelope_BAL[:, r]/P_r_total_thermal_series[plot_year_multiple]/r
            
    
    # [plot] thermal and hydro ramping envelopes per unit of time expressed as percentage of capacity
    ax2.plot(range(plot_ramping_range), ramp_hydro_envelope_BAL_speed[0,:], color = colour_hydro_flexible, linestyle = '--')
    ax2.plot(range(plot_ramping_range), ramp_hydro_envelope_BAL_speed[1,:], color = colour_hydro_flexible, linestyle = '--')
    ax2.plot(range(plot_ramping_range), ramp_thermal_envelope_BAL_speed[0,:], color = colour_thermal, linestyle = '-.')
    ax2.plot(range(plot_ramping_range), ramp_thermal_envelope_BAL_speed[1,:], color = colour_thermal, linestyle = '-.')
    ax2.set_xlabel('Time (hours)')
    ax2.set_ylabel('idem (in fraction of capacity/hr)')
    
    plt.suptitle('Ramping envelopes (year #' + str(plot_year_multiple + 1) + '), BAL')
    plt.figlegend(loc = 'lower center', ncol = 2, bbox_to_anchor = (0.55, -0.075))
    plt.tight_layout()
    plt.savefig(path_results + '\\' + 'Total_Fig4_' + 'y' + str(plot_year_multiple + 1) + '.png', dpi = 300, bbox_inches = 'tight')
    print('> Saving Figure 4 (multiple)')


# [check] if STOR scenario available
if option_storage == 1 and np.min(STOR_break[plot_HPP_multiple]) == 0:
    
    # [figure]
    if Figure4_multiple_on == 1:
        # [plot] thermal and hydro ramping envelopes
        fig, (ax1, ax2) = plt.subplots(1,2)
        ax1.plot(range(plot_ramping_range), ramp_hydro_envelope_STOR[0,:], color = colour_hydro_flexible, linestyle = '--', label = ('hydro'))
        ax1.plot(range(plot_ramping_range), ramp_hydro_envelope_STOR[1,:], color = colour_hydro_flexible, linestyle = '--')
        ax1.plot(range(plot_ramping_range), ramp_thermal_envelope_STOR[0,:], color = colour_thermal, linestyle = '-.', label = ('thermal'))
        ax1.plot(range(plot_ramping_range), ramp_thermal_envelope_STOR[1,:], color = colour_thermal, linestyle = '-.')
        ax1.set_xlabel('Time (hours)')
        ax1.set_ylabel('Average ramping needs (MW)')
    
        # [loop] across hours to calculate relative ramping speed
        for r in range(1, plot_ramping_range):
            ramp_hydro_envelope_STOR_speed[:, r] = ramp_hydro_envelope_STOR[:, r]/P_r_total_ramping_hydro/r
            ramp_thermal_envelope_STOR_speed[:, r] = ramp_thermal_envelope_STOR[:, r]/P_r_total_thermal/r
    
        # [plot] thermal and hydro ramping envelopes per unit of time expressed as percentage of capacity
        ax2.plot(range(plot_ramping_range), ramp_hydro_envelope_STOR_speed[0,:], color = colour_hydro_flexible, linestyle = '--')
        ax2.plot(range(plot_ramping_range), ramp_hydro_envelope_STOR_speed[1,:], color = colour_hydro_flexible, linestyle = '--')
        ax2.plot(range(plot_ramping_range), ramp_thermal_envelope_STOR_speed[0,:], color = colour_thermal, linestyle = '-.')
        ax2.plot(range(plot_ramping_range), ramp_thermal_envelope_STOR_speed[1,:], color = colour_thermal, linestyle = '-.')
        ax2.set_xlabel('Time (hours)')
        ax2.set_ylabel('idem (in fraction of capacity/hr)')
    
        plt.suptitle('Ramping envelopes (year #' + str(plot_year_multiple + 1) + '), STOR')
        plt.figlegend(loc = 'lower center', ncol = 2, bbox_to_anchor = (0.55, -0.075))
        plt.tight_layout()
        plt.savefig(path_results + '\\' + 'Total_Fig4_' + 'y' + str(plot_year_multiple + 1) + '_b.png', dpi = 300, bbox_inches = 'tight')
        print('> Saving Figure 4b (multiple)')
    

# %% output_multiple.v) Calculate reliable output (Pxx as defined by user)

# [preallocate] Guaranteed power (MW) per hydropower plant
P_BAL_hydro_guaranteed_byplant = np.full(HPP_number,np.nan)
P_BAL_VRE_guaranteed_byplant = np.full(HPP_number,np.nan)
P_BAL_total_guaranteed_byplant = np.full(HPP_number,np.nan)
P_STOR_hydro_guaranteed_byplant = np.full(HPP_number,np.nan)
P_STOR_VRE_guaranteed_byplant = np.full(HPP_number,np.nan)
P_STOR_total_guaranteed_byplant = np.full(HPP_number,np.nan)

# [loop] across all HPPs
for HPP in range(HPP_number_multiple):
    
    # [check] if user selected calibration run only, not needed to calculate BAL/STOR parameters
    if calibration_only == 0:
        
        HPP_select = plot_HPP_multiple[HPP]
        
        # [calculate] Pxx (MW) per simulated power plant
        P_BAL_hydro_guaranteed_byplant[HPP_select] = np.nanpercentile(P_BAL_hydro_stable_hourly[:,:,HPP_select] + P_BAL_hydro_flexible_hourly[:,:,HPP_select] + P_BAL_hydro_RoR_hourly[:,:,HPP_select], 100 - p_exceedance)
        P_BAL_VRE_guaranteed_byplant[HPP_select] = np.nanpercentile(P_BAL_solar_hourly[:,:,HPP_select] + P_BAL_wind_hourly[:,:,HPP_select], 100 - p_exceedance)
        P_BAL_total_guaranteed_byplant[HPP_select] = np.nanpercentile(P_BAL_hydro_stable_hourly[:,:,HPP_select] + P_BAL_hydro_flexible_hourly[:,:,HPP_select] + P_BAL_hydro_RoR_hourly[:,:,HPP_select] + P_BAL_solar_hourly[:,:,HPP_select] + P_BAL_wind_hourly[:,:,HPP_select], 100 - p_exceedance)

        if STOR_break[HPP] == 0 and option_storage == 1:
            # [calculate] Pxx (MW) per simulated power plant
            P_STOR_hydro_guaranteed_byplant[HPP_select] = np.nanpercentile(P_STOR_hydro_stable_hourly[:,:,HPP_select] + P_STOR_hydro_flexible_hourly[:,:,HPP_select], 100 - p_exceedance)
            P_STOR_VRE_guaranteed_byplant[HPP_select] = np.nanpercentile(P_STOR_solar_hourly[:,:,HPP_select] + P_STOR_wind_hourly[:,:,HPP_select], 100 - p_exceedance)
            P_STOR_total_guaranteed_byplant[HPP_select] = np.nanpercentile(P_STOR_hydro_stable_hourly[:,:,HPP_select] + P_STOR_hydro_flexible_hourly[:,:,HPP_select] + P_STOR_solar_hourly[:,:,HPP_select] + P_STOR_wind_hourly[:,:,HPP_select], 100 - p_exceedance)


# [remove] non-included plants
P_BAL_hydro_guaranteed_byplant = P_BAL_hydro_guaranteed_byplant[~np.isin(HPP_name, HPP_excluded)]
P_BAL_VRE_guaranteed_byplant = P_BAL_VRE_guaranteed_byplant[~np.isin(HPP_name, HPP_excluded)]
P_BAL_total_guaranteed_byplant = P_BAL_total_guaranteed_byplant[~np.isin(HPP_name, HPP_excluded)]

# [define] bar sizes to show
P_BAL_guaranteed_cluster = np.array([
    [P_BAL_hydro_guaranteed_byplant,  P_BAL_VRE_guaranteed_byplant],
    [P_BAL_hydro_guaranteed_byplant + P_BAL_VRE_guaranteed_byplant,  P_BAL_total_guaranteed_byplant - P_BAL_hydro_guaranteed_byplant - P_BAL_VRE_guaranteed_byplant],
])

# [prepare] array for plotting loop
P_BAL_guaranteed_cluster_transpose = np.transpose(P_BAL_guaranteed_cluster, (2, 0, 1))


if STOR_break[HPP] == 0 and option_storage == 1:
    P_STOR_hydro_guaranteed_byplant = P_STOR_hydro_guaranteed_byplant[~np.isin(HPP_name, HPP_excluded)]
    P_STOR_VRE_guaranteed_byplant = P_STOR_VRE_guaranteed_byplant[~np.isin(HPP_name, HPP_excluded)]
    P_STOR_total_guaranteed_byplant = P_STOR_total_guaranteed_byplant[~np.isin(HPP_name, HPP_excluded)]

    # [define] bar sizes to show
    P_STOR_guaranteed_cluster = np.array([
        [P_STOR_hydro_guaranteed_byplant,  P_STOR_VRE_guaranteed_byplant],
        [P_STOR_hydro_guaranteed_byplant + P_STOR_VRE_guaranteed_byplant,  P_STOR_total_guaranteed_byplant - P_STOR_hydro_guaranteed_byplant - P_STOR_VRE_guaranteed_byplant],
    ])
    
    # [prepare] array for plotting loop
    P_STOR_guaranteed_cluster_transpose = np.transpose(P_STOR_guaranteed_cluster, (2, 0, 1))


n_clusters, n_bars, n_segments = P_BAL_guaranteed_cluster_transpose.shape

# [define] labels per bar
labels = [
    ['Hydro', 'VRE'],  # Bar 1: bottom segment, top segment
    [' ', 'Hydro + VRE \nhybrid gain']   # Bar 2: bottom segment, top segment
]

# [set] colours per bar
colors = [
    [colour_hydro_stable, colour_wind],
    ['white', colour_hydro_flexible]
]

    
# %% Figure (total) 5

# [figure]
if Figure5_multiple_on == 1:
    # [loop] to plot bars along x-axis
    fig, ax = plt.subplots(1,1)
    for b in range(n_bars):
        offset = (b - (n_bars - 1) / 2) / n_bars
        bottom = np.zeros(len(HPP_included))
        
        for s in range(n_segments):
            values = P_BAL_guaranteed_cluster_transpose[:, b, s]
            ax.bar(
                np.arange(n_clusters) + offset,
                values,
                width = 1/n_bars,
                bottom = bottom,
                color = colors[b][s],
                label = labels[b][s],
                edgecolor = 'white'
            )
            bottom += values
    
    labels_guaranteed = np.char.add(np.char.add(HPP_included, (' (' + year_operation_start[~np.isin(HPP_name, HPP_excluded)].astype(str) + '-')), (year_operation_end[~np.isin(HPP_name, HPP_excluded)].astype(str) + ')'))
    wrapped_labels = [textwrap.fill(label, width = 20) for label in labels_guaranteed]
    ax.set_xticks(np.arange(n_clusters))
    ax.set_xticklabels(wrapped_labels, fontsize = 8, rotation = 90,)
    ax.set_ylabel(fr"$P_{{{int(p_exceedance)}}}$ (MW)")
    ax.set_title(fr"$P_{{{int(p_exceedance)}}}$ per hydropower plant, BAL")
    ax.legend(loc = 'center left', bbox_to_anchor = (1, 0.5))
    
    plt.tight_layout()
    plt.savefig(path_results + '\\' + 'Total_Fig5_P' + str(int(p_exceedance)) + '.png', dpi = 300, bbox_inches = 'tight')
    print('> Saving Figure 5 (multiple)')


if STOR_break[HPP] == 0 and option_storage == 1:
    # [figure]
    if Figure5_multiple_on == 1:
        # [loop] to plot bars along x-axis
        fig, ax = plt.subplots(1,1)
        for b in range(n_bars):
            offset = (b - (n_bars - 1) / 2) / n_bars
            bottom = np.zeros(len(HPP_included))
            
            for s in range(n_segments):
                values = P_STOR_guaranteed_cluster_transpose[:, b, s]
                ax.bar(
                    np.arange(n_clusters) + offset,
                    values,
                    width = 1/n_bars,
                    bottom = bottom,
                    color = colors[b][s],
                    label = labels[b][s],
                    edgecolor = 'white'
                )
                bottom += values
        
        labels_guaranteed = np.char.add(np.char.add(HPP_included, (' (' + year_operation_start[~np.isin(HPP_name, HPP_excluded)].astype(str) + '-')), (year_operation_end[~np.isin(HPP_name, HPP_excluded)].astype(str) + ')'))
        wrapped_labels = [textwrap.fill(label, width = 20) for label in labels_guaranteed]
        ax.set_xticks(np.arange(n_clusters))
        ax.set_xticklabels(wrapped_labels, fontsize = 8, rotation = 90,)
        ax.set_ylabel(fr"$P_{{{int(p_exceedance)}}}$ (MW)")
        ax.set_title(fr"$P_{{{int(p_exceedance)}}}$ per hydropower plant, STOR")
        ax.legend(loc = 'center left', bbox_to_anchor = (1, 0.5))
        
        plt.tight_layout() 
        plt.savefig(path_results + '\\' + 'Total_Fig5_P' + str(int(p_exceedance)) + '_b.png', dpi = 300, bbox_inches = 'tight')
        print('> Saving Figure 5b (multiple)')


# %% Tables

# [output] tables with time series
if tables_on_multiple == 1 and calibration_only == 0:
    
    print('> Writing output tables (full dispatch)')
    
    # [set] output filename
    output_filename_multiple = path_results + '\\' + "output_total_dispatch.xlsx"
    
    # [parse] run-of-river hydropower component (MW)
    with pd.ExcelWriter(output_filename_multiple) as writer:
        pd.DataFrame(np.nansum(P_BAL_hydro_RoR_hourly[:,:,plot_HPP_multiple], axis = 2)).to_excel(writer, sheet_name = "total hydro_RoR (MW) BAL", index = False, header = False)
    
    # [parse] stable hydropower component (MW)
    with pd.ExcelWriter(output_filename_multiple, engine = "openpyxl", mode = "a") as writer:
        pd.DataFrame(np.nansum(P_BAL_hydro_stable_hourly[:,:,plot_HPP_multiple], axis = 2)).to_excel(writer, sheet_name = "total hydro_stable (MW) BAL", index = False, header = False)
    if option_storage == 0:
        with pd.ExcelWriter(output_filename_multiple, engine = "openpyxl", mode = "a") as writer:
            pd.DataFrame(np.nansum(P_STOR_hydro_stable_hourly[:,:,plot_HPP_multiple], axis = 2)).to_excel(writer, sheet_name = "total hydro_stable (MW) STOR", index = False, header = False)
        
    # [parse] flexible hydropower component (MW)
    with pd.ExcelWriter(output_filename_multiple, engine = "openpyxl", mode = "a") as writer: 
        pd.DataFrame(np.nansum(P_BAL_hydro_flexible_hourly[:,:,plot_HPP_multiple], axis = 2)).to_excel(writer, sheet_name = "total hydro_flexible (MW) BAL", index = False, header = False)
    if option_storage == 0:
        with pd.ExcelWriter(output_filename_multiple, engine = "openpyxl", mode = "a") as writer:
            pd.DataFrame(np.nansum(P_STOR_hydro_flexible_hourly[:,:,plot_HPP_multiple], axis = 2)).to_excel(writer, sheet_name = "total hydro_flexible (MW) STOR", index = False, header = False)
    
    # [parse] solar component (MW)
    with pd.ExcelWriter(output_filename_multiple, engine = "openpyxl", mode = "a") as writer: 
        pd.DataFrame(np.nansum(P_BAL_solar_hourly[:,:,plot_HPP_multiple], axis = 2)).to_excel(writer, sheet_name = "total solar (MW) BAL", index = False, header = False)
    if option_storage == 0:
        with pd.ExcelWriter(output_filename_multiple, engine = "openpyxl", mode = "a") as writer:
            pd.DataFrame(np.nansum(P_STOR_solar_hourly[:,:,plot_HPP_multiple], axis = 2)).to_excel(writer, sheet_name = "total solar (MW) STOR", index = False, header = False)
    
    # [parse] wind component (MW)
    with pd.ExcelWriter(output_filename_multiple, engine = "openpyxl", mode = "a") as writer: 
        pd.DataFrame(np.nansum(P_BAL_wind_hourly[:,:,plot_HPP_multiple], axis = 2)).to_excel(writer, sheet_name = "total wind (MW) BAL", index = False, header = False)
    if option_storage == 0:
        with pd.ExcelWriter(output_filename_multiple, engine = "openpyxl", mode = "a") as writer:
            pd.DataFrame(np.nansum(P_STOR_wind_hourly[:,:,plot_HPP_multiple], axis = 2)).to_excel(writer, sheet_name = "total wind (MW) STOR", index = False, header = False)
    
    # [parse] thermal/imports component (MW)
    with pd.ExcelWriter(output_filename_multiple, engine = "openpyxl", mode = "a") as writer: 
        pd.DataFrame(P_BAL_thermal_hourly[:,:]).to_excel(writer, sheet_name = "thermal or imports (MW) BAL", index = False, header = False)
    if option_storage == 0:
        with pd.ExcelWriter(output_filename_multiple, engine = "openpyxl", mode = "a") as writer:
            pd.DataFrame(P_STOR_thermal_hourly[:,:]).to_excel(writer, sheet_name = "thermal or imports (MW) STOR", index = False, header = False)
    
    # [parse] unsatisfied component (MW)
    with pd.ExcelWriter(output_filename_multiple, engine = "openpyxl", mode = "a") as writer: 
        pd.DataFrame(P_BAL_unsatisfied_hourly[:,:]).to_excel(writer, sheet_name = "unsatisfied (MW) BAL", index = False, header = False)
    if option_storage == 0:
        with pd.ExcelWriter(output_filename_multiple, engine = "openpyxl", mode = "a") as writer:
            pd.DataFrame(P_STOR_unsatisfied_hourly[:,:]).to_excel(writer, sheet_name = "unsatisfied (MW) STOR", index = False, header = False)
    
    # [parse] curtailed/export component (MW)
    with pd.ExcelWriter(output_filename_multiple, engine = "openpyxl", mode = "a") as writer: 
        pd.DataFrame(P_BAL_curtailed_hourly[:,:]).to_excel(writer, sheet_name = "curtailed or exports (MW) BAL", index = False, header = False)
    if option_storage == 0:
        with pd.ExcelWriter(output_filename_multiple, engine = "openpyxl", mode = "a") as writer:
            pd.DataFrame(P_STOR_curtailed_hourly[:,:]).to_excel(writer, sheet_name = "curtailed or exports (MW) STOR", index = False, header = False)
    
    # [parse] pumped component (MW)
    if option_storage == 0:
        with pd.ExcelWriter(output_filename_multiple, engine = "openpyxl", mode = "a") as writer:
            pd.DataFrame(np.sum(P_STOR_pump_hourly[:,:,plot_HPP_multiple], axis = 2)).to_excel(writer, sheet_name = "total pumped (MW) STOR", index = False, header = False)
    
    # [parse] overall demand curve (MW)
    with pd.ExcelWriter(output_filename_multiple, engine = "openpyxl", mode = "a") as writer: 
        pd.DataFrame(P_total_hourly[:,:]).to_excel(writer, sheet_name = "load (MW)", index = False, header = False)
    