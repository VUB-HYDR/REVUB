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


# %% output_single.i) obtain relevant parameters

print('')

# [load] plotting parameters
parameters_plotting_single_list = np.array(parameters_plotting_single[0][0:].tolist())
parameters_plotting_single_values = np.array(parameters_plotting_single)[0:,1:]

# [set by user] select hydropower plant (by name) and year (starting count at one) for which to display results
plot_HPP_name = parameters_plotting_single_values[:,0][np.where(parameters_plotting_single_list == 'plot_HPP', True, False)][0]
if np.size(np.where(np.array(HPP_name) == plot_HPP_name)[0]) == 0:
    print('> Error: hydropower plant selected for plotting was not simulated')
    raise SystemExit
plot_HPP = np.where(np.array(HPP_name) == plot_HPP_name)[0][0]

# [strings] string arrays containing the names and abbreviations of the different months
months_names_full = np.array(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
months_names_short = np.array(["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"])
months_byyear = np.empty(shape = (months_yr,len(simulation_years)), dtype = 'object')


# %% output_single.ii) activate figures and tables

# [set by user] select which figures to produce (0 = no, 1 = yes)
Figure1_on = int(parameters_plotting_single_values[:,0][np.where(parameters_plotting_single_list == 'Figure1_on', True, False)][0])
Figure2_on = int(parameters_plotting_single_values[:,0][np.where(parameters_plotting_single_list == 'Figure2_on', True, False)][0])
Figure3_on = int(parameters_plotting_single_values[:,0][np.where(parameters_plotting_single_list == 'Figure3_on', True, False)][0])

# [set by user] select whether to produce output tables
tables_on = int(parameters_plotting_single_values[:,0][np.where(parameters_plotting_single_list == 'tables_on', True, False)][0])

# [turn off] dispatch figures in case of calibration-only run
if calibration_only == 1:
    Figure4_on = 0
    Figure5_on = 0
    Figure6_on = 0
    Figure7_on = 0
    Figure8_on = 0 
    Figure9_on = 0
else:  
    Figure4_on = int(parameters_plotting_single_values[:,0][np.where(parameters_plotting_single_list == 'Figure4_on', True, False)][0])
    Figure5_on = int(parameters_plotting_single_values[:,0][np.where(parameters_plotting_single_list == 'Figure5_on', True, False)][0])
    Figure6_on = int(parameters_plotting_single_values[:,0][np.where(parameters_plotting_single_list == 'Figure6_on', True, False)][0])
    Figure7_on = int(parameters_plotting_single_values[:,0][np.where(parameters_plotting_single_list == 'Figure7_on', True, False)][0])
    Figure8_on = int(parameters_plotting_single_values[:,0][np.where(parameters_plotting_single_list == 'Figure8_on', True, False)][0])
    Figure9_on = int(parameters_plotting_single_values[:,0][np.where(parameters_plotting_single_list == 'Figure9_on', True, False)][0])

# [turn off] figures only useful for reservoir plants in case of run-of-river
if HPP_category[plot_HPP] == 'RoR':
    plot_RoR_part = 1
    plot_ELCC_line = 0
    Figure1_on = 0
    Figure2_on = 0
    Figure3_on = 0
    Figure7_on = 0
    Figure9_on = 0

# [display] name of hydropower plant for which results are plotted
print(HPP_name[plot_HPP])


# %% Figure 1

# [figure] (cf. Fig. S7)
if Figure1_on == 1:
    # [plot] reservoir bathymetric relationship: head-volume
    fig, (ax1, ax2, ax3) = plt.subplots(1,3)
    ax1.plot(calibrate_volume[:,plot_HPP], calibrate_head[:,plot_HPP])
    ax1.set_xlim([0, V_max[plot_HPP]])
    ax1.set_ylim([0, h_max[plot_HPP]*1.1])
    ax1.set_xlabel('$V$ (m$^3$)')
    ax1.set_ylabel('$h$ (m)')
    ax1.set_title('head vs. volume')
    
    # [plot] reservoir bathymetric relationship: area-volume
    ax2.plot(calibrate_volume[:,plot_HPP], calibrate_area[:,plot_HPP])
    plt.tight_layout()
    ax2.set_xlim([0, V_max[plot_HPP]])
    ax2.set_ylim([0, A_max[plot_HPP]*1.1])
    ax2.set_xlabel('$V$ (m$^3$)')
    ax2.set_ylabel('$A$ (m$^2$)')
    ax2.set_title('area vs. volume')
    
    # [plot] turbine efficiency curve
    if str(HPP_name_data_efficiency[plot_HPP]) != 'nan':
        ax3.plot(calibrate_flowrate[:,plot_HPP], eta_turb[plot_HPP]*calibrate_efficiency[:,plot_HPP])
    else:
        ax3.plot([0, 1], [eta_turb[plot_HPP], eta_turb[plot_HPP]])
    plt.tight_layout()
    ax3.set_xlim([0, 1])
    ax3.set_ylim([0, 1])
    ax3.set_xlabel('$Q/Q_{rated}$')
    ax3.set_ylabel('$\\eta$')
    ax3.set_title('efficiency curve')
    
    plt.tight_layout()
    plt.savefig(path_results + '\\' + HPP_name[plot_HPP] + '_Fig1.png', dpi = 300)
    print('> Saving Figure 1')
    plt.show
   

# %% Figure 2

# [calculate] frequency spectra of head time series   
if Figure2_on == 1:
    fft_rep = 1
    
    # [calculate] take Fourier transform of CONV head time series (cf. Fig. S6b)
    fft_temp_CONV = np.transpose(np.matlib.repmat(h_CONV_series_hourly[:,plot_HPP],fft_rep,1))
    fft_CONV = np.fft.fft(fft_temp_CONV[np.isfinite(fft_temp_CONV)], axis = 0)
    L_fft_CONV = len(fft_CONV)
    # [calculate] take absolute value
    fft_CONV_amp = np.abs(fft_CONV/L_fft_CONV)
    # [calculate] compute single-sided spectrum and normalise
    fft_CONV_amp = fft_CONV_amp[range(int(L_fft_CONV/2) + 1)]
    fft_CONV_amp[1:-2] = 2*fft_CONV_amp[1:-2]
    fft_CONV_amp[0] = 0
    fft_CONV_amp = fft_CONV_amp/np.max(fft_CONV_amp)
    # [calculate] corresponding frequency series (in Hz)
    fft_CONV_freq = (1/secs_hr)*np.array(range(int(L_fft_CONV/2) + 1))/L_fft_CONV
    
    if calibration_only == 0:
        # [calculate] take Fourier transform of BAL head time series (cf. Fig. S6b)
        fft_temp_BAL = np.transpose(np.matlib.repmat(h_BAL_series_hourly[:,plot_HPP],fft_rep,1))
        fft_BAL = np.fft.fft(fft_temp_BAL[np.isfinite(fft_temp_BAL)], axis = 0)
        L_fft_BAL = len(fft_BAL)
        # [calculate] take absolute value
        fft_BAL_amp = np.abs(fft_BAL/L_fft_BAL)
        # [calculate] compute single-sided spectrum and normalise
        fft_BAL_amp = fft_BAL_amp[range(int(L_fft_BAL/2) + 1)]
        fft_BAL_amp[1:-2] = 2*fft_BAL_amp[1:-2]
        fft_BAL_amp[0] = 0
        fft_BAL_amp = fft_BAL_amp/np.max(fft_BAL_amp)
        # [calculate] corresponding frequency series (in Hz)
        fft_BAL_freq = (1/secs_hr)*np.array(range(int(L_fft_BAL/2) + 1))/L_fft_BAL
        
        if STOR_break[plot_HPP] == 0 and option_storage == 1:
            # [calculate] take Fourier transform of STOR head time series (cf. Fig. S6b)
            fft_temp_STOR = np.transpose(np.matlib.repmat(h_STOR_series_hourly[:,plot_HPP],fft_rep,1))
            fft_STOR = np.fft.fft(fft_temp_STOR[np.isfinite(fft_temp_STOR)], axis = 0)
            L_fft_STOR = len(fft_STOR)
            # [calculate] take absolute value
            fft_STOR_amp = np.abs(fft_STOR/L_fft_STOR)
            # [calculate] compute single-sided spectrum and normalise
            fft_STOR_amp = fft_STOR_amp[range(int(L_fft_STOR/2) + 1)]
            fft_STOR_amp[1:-2] = 2*fft_STOR_amp[1:-2]
            fft_STOR_amp[0] = 0
            fft_STOR_amp = fft_STOR_amp/np.max(fft_STOR_amp)
            # [calculate] corresponding frequency series (in Hz)
            fft_STOR_freq = (1/secs_hr)*np.array(range(int(L_fft_STOR/2) + 1))/L_fft_STOR


# [figure] (cf. Fig. S6)
if Figure2_on == 1:
    
    print('> Saving Figure 2')
    
    fig = plt.figure()
    ax1 = plt.subplot(221)
    ax2 = plt.subplot(223)
    ax3 = plt.subplot(122)
    
    # [plot] hydraulic head time series (Fig. S6a)
    ax1.plot(h_CONV_series_hourly[:,plot_HPP], color = colour_CONV)
    if calibration_only == 0:
        ax1.plot(h_BAL_series_hourly[:,plot_HPP], color = colour_BAL)
        if STOR_break[plot_HPP] == 0 and option_storage == 1:
            ax1.plot(h_STOR_series_hourly[:,plot_HPP], color = colour_STOR, linestyle = '--')
            ax1.legend(['CONV', 'BAL', 'STOR'])
        else:
            ax1.legend(['CONV', 'BAL'])
    else:
        ax1.legend(['CONV'])
    ax1.set_xticks(np.append(np.cumsum(positions[-1,:]) - positions[-1,0], np.sum(positions[-1,:])))
    ax1.set_xticklabels(np.array(range(1, year_end - year_start + 3)))
    ax1.set_xlabel('time (years)')
    ax1.set_ylim([np.nanmin(np.concatenate((h_CONV_series_hourly[:,plot_HPP], h_BAL_series_hourly[:,plot_HPP], h_STOR_series_hourly[:,plot_HPP]), axis = 0))*0.95, h_max[plot_HPP]])
    ax1.set_ylabel('$h(t)$ (m)')
    if year_operation_start[plot_HPP] != year_calibration_start[plot_HPP] or year_operation_end[plot_HPP] != year_calibration_end[plot_HPP]:
        ax1.axvspan(np.append(np.cumsum(positions[-1,:]) - positions[-1,0], np.sum(positions[-1,:]))[year_calibration_start[plot_HPP] - year_start], np.append(np.cumsum(positions[-1,:]) - positions[-1,0], np.sum(positions[-1,:]))[year_calibration_end[plot_HPP] - year_start + 1], edgecolor = 'black', facecolor = 'white', alpha = 1, linestyle = 'dashed')
        ax1.axvspan(np.append(np.cumsum(positions[-1,:]) - positions[-1,0], np.sum(positions[-1,:]))[year_operation_start[plot_HPP] - year_start], np.append(np.cumsum(positions[-1,:]) - positions[-1,0], np.sum(positions[-1,:]))[year_operation_end[plot_HPP] - year_start + 1], color = colour_nat, alpha = 0.2)
        print('> added calibration (dashed lines) and operation (green shaded) period')
    ax1.set_title('time series of hydraulic head')
    plt.setp(ax1.get_xticklabels(), rotation = 90, horizontalalignment = 'right', fontsize = 'x-small')
    
    # [plot] hydraulic head frequency response (Fig. S6b)
    ax2.loglog(fft_CONV_freq*hrs_day*secs_hr, fft_CONV_amp, color = colour_CONV)
    if calibration_only == 0:
        ax2.loglog(fft_BAL_freq*hrs_day*secs_hr, fft_BAL_amp, color = colour_BAL)
        if STOR_break[plot_HPP] == 0 and option_storage == 1:
            ax2.loglog(fft_STOR_freq*hrs_day*secs_hr, fft_STOR_amp, color = colour_STOR, linestyle = '--')
            ax2.legend(['CONV', 'BAL', 'STOR'])
        else:
            ax2.legend(['CONV', 'BAL'])
    else:
        ax1.legend(['CONV'])
    ax2.set_xlim([fft_CONV_freq[1]*hrs_day*secs_hr, hrs_day/2])
    ax2.set_xticks([1/np.sum(np.mean(days_year,1)), 1])
    ax2.set_xticklabels(['1 year', '1 day'])
    ax2.set_ylim([1e-7, 2])
    ax2.set_xlabel('Signal frequency (day$^{-1}$)')
    ax2.set_ylabel('Signal strength')
    ax2.set_title('frequency spectrum of hydraulic head', fontsize = 'small')
    
    # [plot] median + IQ range inflow vs. outflow (Fig. S6c)
    ax3.fill_between(np.array(range(months_yr)), np.nanpercentile(Q_in_nat_monthly[:,:,plot_HPP], 25, axis = 1), np.nanpercentile(Q_in_nat_monthly[:,:,plot_HPP], 75, axis = 1), facecolor = colour_nat)
    ax3.fill_between(np.array(range(months_yr)), np.nanpercentile(Q_CONV_out_monthly[:,:,plot_HPP],25, axis = 1), np.nanpercentile(Q_CONV_out_monthly[:,:,plot_HPP],75, axis = 1), facecolor = colour_CONV)
    if calibration_only == 0:
        ax3.fill_between(np.array(range(months_yr)), np.nanpercentile(Q_BAL_out_monthly[:,:,plot_HPP], 25, axis = 1), np.nanpercentile(Q_BAL_out_monthly[:,:,plot_HPP], 75, axis = 1), facecolor = colour_BAL)
        if STOR_break[plot_HPP] == 0 and option_storage == 1:
            ax3.fill_between(np.array(range(months_yr)), np.nanpercentile(Q_STOR_out_monthly[:,:,plot_HPP], 25, axis = 1), np.nanpercentile(Q_STOR_out_monthly[:,:,plot_HPP], 75, axis = 1), facecolor = colour_STOR)
        ax3.plot(np.array(range(months_yr)), np.nanpercentile(Q_in_nat_monthly[:,:,plot_HPP], 50, axis = 1), color = 'green')
        ax3.plot(np.array(range(months_yr)), np.nanpercentile(Q_CONV_out_monthly[:,:,plot_HPP], 50, axis = 1), color = 'blue')
        ax3.plot(np.array(range(months_yr)), np.nanpercentile(Q_BAL_out_monthly[:,:,plot_HPP], 50, axis = 1), color = 'red')
        if STOR_break[plot_HPP] == 0 and option_storage == 1:
            ax3.plot(np.array(range(months_yr)), np.nanpercentile(Q_STOR_out_monthly[:,:,plot_HPP], 50, axis = 1), color = 'orange')
            ax3.legend(['$Q_{in,nat}$', '$Q_{out,CONV}$', '$Q_{out,BAL}$', '$Q_{out,STOR}$'])
        else:
            ax3.legend(['$Q_{in,nat}$', '$Q_{out,CONV}$', '$Q_{out,BAL}$'])
    else:
        ax3.legend(['$Q_{in,nat}$', '$Q_{out,CONV}$'])
    ax3.set_xticks(np.array(range(months_yr)))
    ax3.set_xticklabels(months_names_short)
    ax3.set_ylabel('$Q$ (m$^3$/s)')
    ax3.set_title('inflow vs. outflow')
    
    plt.tight_layout()
    plt.savefig(path_results + '\\' + HPP_name[plot_HPP] + '_Fig2.png', dpi = 300)
    plt.show


# %% Figure 3

# [figure]
if Figure3_on == 1:
    
    print('> Saving Figure 3')
    
    # [plot] lake volume time series, monthly inflow vs. outflow
    starting_volume = V_max[plot_HPP]*f_initial_frac[plot_HPP]
    fig, (ax1, ax2) = plt.subplots(2,1)
    ax1.plot(f_cascade_downstream[plot_HPP]*(V_CONV_series_hourly[:,plot_HPP] - V_CONV_series_hourly[np.isfinite(V_CONV_series_hourly[:, plot_HPP]),plot_HPP][0]) + starting_volume, color = colour_CONV)
    if calibration_only == 0:
        ax1.plot(f_cascade_downstream[plot_HPP]*(V_BAL_series_hourly[:,plot_HPP] - V_BAL_series_hourly[np.isfinite(V_BAL_series_hourly[:, plot_HPP]),plot_HPP][0]) + starting_volume, color = colour_BAL)
        if force_cascade_outflow[plot_HPP] == 1:
            HPP_downstream = int(np.where(HPP_cascade_upstream == HPP_name[plot_HPP])[0].item())
            ax1.plot(f_cascade_upstream[HPP_downstream]*(V_BAL_series_hourly[:,HPP_downstream] - V_BAL_series_hourly[np.isfinite(V_BAL_series_hourly[:, HPP_downstream]),HPP_downstream][0]) + starting_volume, color = colour_hydro_flexible, linestyle = 'dashed')
            ax1.legend(['CONV', 'BAL', 'BAL calib.'])
        elif STOR_break[plot_HPP] == 0 and option_storage == 1:
            ax1.plot(f_cascade_downstream[plot_HPP]*(V_STOR_series_hourly_upper[:,plot_HPP] - V_BAL_series_hourly[np.isfinite(V_STOR_series_hourly_upper[:, plot_HPP]),plot_HPP][0]) + starting_volume, color = colour_STOR)
            ax1.legend(['CONV', 'BAL', 'STOR'])
        else:
            ax1.legend(['CONV', 'BAL'])
    else:
        ax1.legend(['CONV'])
    if year_operation_start[plot_HPP] != year_calibration_start[plot_HPP] or year_operation_end[plot_HPP] != year_calibration_end[plot_HPP]:
        ax1.axvspan(np.append(np.cumsum(positions[-1,:]) - positions[-1,0], np.sum(positions[-1,:]))[year_calibration_start[plot_HPP] - year_start], np.append(np.cumsum(positions[-1,:]) - positions[-1,0], np.sum(positions[-1,:]))[year_calibration_end[plot_HPP] - year_start + 1], edgecolor = 'black', facecolor = 'white', alpha = 1, linestyle = 'dashed')
        ax1.axvspan(np.append(np.cumsum(positions[-1,:]) - positions[-1,0], np.sum(positions[-1,:]))[year_operation_start[plot_HPP] - year_start], np.append(np.cumsum(positions[-1,:]) - positions[-1,0], np.sum(positions[-1,:]))[year_operation_end[plot_HPP] - year_start + 1], color = colour_nat, alpha = 0.2)
        print('> added calibration (dashed lines) and operation (green shaded) period')
    ax1.set_xticks(np.append(np.cumsum(positions[-1,:]) - positions[-1,0], np.sum(positions[-1,:])))
    ax1.set_xticklabels(np.array(range(1, year_end - year_start + 3)))
    ax1.set_ylim([0, V_max[plot_HPP]])
    ax1.set_xlabel('time (years)')
    ax1.set_ylabel('$V(t)$ (m$^3$)')
    ax1.set_title('time series of lake volume')
    
    temp = Q_in_nat_monthly[:,:,plot_HPP]
    ax2.plot((np.transpose(temp)).ravel(), color = colour_nat)
    temp = Q_CONV_out_monthly[:,:,plot_HPP]
    ax2.plot((np.transpose(temp)).ravel(), color = colour_CONV)
    if calibration_only == 0:
        temp = Q_BAL_out_monthly[:,:,plot_HPP]
        ax2.plot((np.transpose(temp)).ravel(), color = colour_BAL)
        if STOR_break[plot_HPP] == 0 and option_storage == 1:
            temp = Q_STOR_out_monthly[:,:,plot_HPP]
            ax2.plot((np.transpose(temp)).ravel(), color = colour_STOR)
            ax2.legend(['$Q_{in}$', '$Q_{out,CONV}$', '$Q_{out,BAL}$', '$Q_{out,STOR}$'])
        else:
            ax2.legend(['$Q_{in}$', '$Q_{out,CONV}$', '$Q_{out,BAL}$'])
    else:
        ax2.legend(['$Q_{in}$', '$Q_{out,CONV}$'])
    ax2.set_xticks(np.arange(0, months_yr*(len(simulation_years) + 1), months_yr))
    ax2.set_xticklabels(np.array(range(1, year_end - year_start + 3)))
    ax2.set_xlabel('time (years)')
    ax2.set_ylabel('$Q(t)$ (m$^3$/s)')
    if year_operation_start[plot_HPP] != year_calibration_start[plot_HPP] or year_operation_end[plot_HPP] != year_calibration_end[plot_HPP]:
        ax2.axvspan(np.arange(0, months_yr*(len(simulation_years) + 1), months_yr)[year_calibration_start[plot_HPP] - year_start], np.arange(0, months_yr*(len(simulation_years) + 1), months_yr)[year_calibration_end[plot_HPP] - year_start + 1], edgecolor = 'black', facecolor = 'white', alpha = 1, linestyle = 'dashed')
        ax2.axvspan(np.arange(0, months_yr*(len(simulation_years) + 1), months_yr)[year_operation_start[plot_HPP] - year_start], np.arange(0, months_yr*(len(simulation_years) + 1), months_yr)[year_operation_end[plot_HPP] - year_start + 1], color = colour_nat, alpha = 0.2)
    ax2.set_title('inflow vs. outflow (monthly)')
    
    plt.tight_layout()
    plt.savefig(path_results + '\\' + HPP_name[plot_HPP] + '_Fig3.png', dpi = 300)
    plt.show


# %% Figures 4-9

# [plot] BAL and STOR scenario results, in case plant deemed suitable for flexibility
if d_min[plot_HPP] != 1 and calibration_only == 0:
    
    # [set by user] select year, month of year (1 = Jan, 2 = Feb, &c.), day of month, and number of days to display results
    plot_year = int(parameters_plotting_single_values[:,0][np.where(parameters_plotting_single_list == 'plot_year', True, False)][0]) - 1
    plot_month = int(parameters_plotting_single_values[:,0][np.where(parameters_plotting_single_list == 'plot_month', True, False)][0])
    plot_day_month = int(parameters_plotting_single_values[:,0][np.where(parameters_plotting_single_list == 'plot_day_month', True, False)][0])
    plot_num_days = int(parameters_plotting_single_values[:,0][np.where(parameters_plotting_single_list == 'plot_num_days', True, False)][0])
    
    # [set by user] select whether or not to plot RoR-component of power generation (0 = no, 1 = yes)
    plot_RoR_part = int(parameters_plotting_single_values[:,0][np.where(parameters_plotting_single_list == 'plot_RoR_part', True, False)][0])
    
    # [set by user] select whether or not to plot ELCC (0 = no, 1 = yes)
    plot_ELCC_line = int(parameters_plotting_single_values[:,0][np.where(parameters_plotting_single_list == 'plot_ELCC_line', True, False)][0])
    
    # [set by user] select months and hours of day (= o'clock) for which to show release rules
    plot_rules_month = parameters_plotting_single_values[np.where(parameters_plotting_single_list == 'plot_rules_month', True, False)][0]
    plot_rules_month = np.array(plot_rules_month, dtype = float)
    plot_rules_month = plot_rules_month[~np.isnan(plot_rules_month)].astype(int)

    plot_rules_hr = parameters_plotting_single_values[np.where(parameters_plotting_single_list == 'plot_rules_hr', True, False)][0]
    plot_rules_hr = np.array(plot_rules_hr, dtype = float)
    plot_rules_hr = plot_rules_hr[~np.isnan(plot_rules_hr)].astype(int)

    # [read] vector with hours in each year
    hrs_year = range(int(hrs_byyear[plot_year]))

    # [identify] index of day of month to plot
    plot_day_load = np.sum(days_year[range(plot_month - 1),plot_year]) + plot_day_month - 1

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

    days_bymonth_byyear_axis = (np.transpose(days_bymonth_byyear[:,:,plot_year])).ravel()
    days_bymonth_byyear_axis = numpy.append(days_bymonth_byyear_axis, 'NextYear')
    days_bymonth_byyear_axis = list(filter(None, days_bymonth_byyear_axis))
    
    # [figure] (cf. Fig. S4a, S9a)
    if Figure4_on == 1:
        if year_start + plot_year < year_operation_start[plot_HPP] or year_start + plot_year > year_operation_end[plot_HPP]:
            print('> No Figure 4: selected plot_year falls outside of operation period')
        else:
            # [plot] average monthly power mix in user-selected year
            fig = plt.figure()
            area_mix_BAL_bymonth = [E_hydro_BAL_stable_bymonth[:,plot_year,plot_HPP], E_hydro_BAL_flexible_bymonth[:,plot_year,plot_HPP], E_wind_BAL_bymonth[:,plot_year,plot_HPP], E_solar_BAL_bymonth[:,plot_year,plot_HPP], plot_RoR_part*E_hydro_BAL_RoR_bymonth[:,plot_year,plot_HPP]]/days_year[:,plot_year]*10**3/hrs_day
            labels_generation_BAL = ['Hydropower (stable)', 'Hydropower (flexible)', 'Wind power', 'Solar power', 'Hydropower (RoR)']
            labels_load = 'ELCC'
            plt.stackplot(np.array(range(months_yr)), area_mix_BAL_bymonth, labels = labels_generation_BAL, colors = [colour_hydro_stable, colour_hydro_flexible, colour_wind, colour_solar, colour_hydro_RoR])
            if plot_ELCC_line == 1: plt.plot(np.array(range(months_yr)), ELCC_BAL_bymonth[:,plot_year,plot_HPP], label = labels_load, color = 'black', linewidth = 3)
            plt.legend(loc = 'center left', bbox_to_anchor = (1, 0.5))
            plt.xticks(np.array(range(months_yr)),months_names_full, rotation = 'vertical')
            plt.ylabel('Power generation (MWh/h)')
            plt.title('monthly power generation (selected year #' + str(plot_year + 1) + ', BAL)')
            plt.savefig(path_results + '\\' + HPP_name[plot_HPP] + '_Fig4_' + 'y' + str(plot_year + 1) + '.png', dpi = 300, bbox_inches = 'tight')
            print('> Saving Figure 4')
    
    
    # [figure] (cf. Fig. S4b, S9b)
    if Figure5_on == 1:
        # [plot] power mix by year
        fig = plt.figure()
        E_generated_BAL_bymonth_sum = [np.sum(E_hydro_BAL_stable_bymonth[:,:,plot_HPP], axis = 0), np.sum(E_hydro_BAL_flexible_bymonth[:,:,plot_HPP], axis = 0), np.sum(E_wind_BAL_bymonth[:,:,plot_HPP], axis = 0), np.sum(E_solar_BAL_bymonth[:,:,plot_HPP], axis = 0), plot_RoR_part*np.sum(E_hydro_BAL_RoR_bymonth[:,:,plot_HPP], axis = 0)]
        plt.bar(np.array(range(len(simulation_years))), E_generated_BAL_bymonth_sum[0], bottom = np.sum(E_generated_BAL_bymonth_sum[0:0], axis = 0), label = 'Hydropower (stable)', color = colour_hydro_stable)
        plt.bar(np.array(range(len(simulation_years))), E_generated_BAL_bymonth_sum[1], bottom = np.sum(E_generated_BAL_bymonth_sum[0:1], axis = 0), label = 'Hydropower (flexible)', color = colour_hydro_flexible)
        plt.bar(np.array(range(len(simulation_years))), E_generated_BAL_bymonth_sum[2], bottom = np.sum(E_generated_BAL_bymonth_sum[0:2], axis = 0), label = 'Wind power', color = colour_wind)
        plt.bar(np.array(range(len(simulation_years))), E_generated_BAL_bymonth_sum[3], bottom = np.sum(E_generated_BAL_bymonth_sum[0:3], axis = 0), label = 'Solar power', color = colour_solar)
        plt.bar(np.array(range(len(simulation_years))), E_generated_BAL_bymonth_sum[4], bottom = np.sum(E_generated_BAL_bymonth_sum[0:4], axis = 0), label = 'Hydropower (RoR)', color = colour_hydro_RoR)
        if plot_ELCC_line == 1: plt.plot(np.array(range(len(simulation_years))), ELCC_BAL_yearly[:,plot_HPP]/10**3, label = 'ELCC', color = 'black', linewidth = 3)
        plt.legend(loc = 'center left', bbox_to_anchor = (1, 0.5))
        plt.xticks(np.array(range(len(simulation_years))), np.array(range(len(simulation_years))) + 1)
        plt.xlabel('year')
        plt.ylabel('Power generation (GWh/year)')
        plt.ylim([0, np.max(np.sum(E_generated_BAL_bymonth_sum, axis = 0))*1.1])
        plt.title('Multiannual generation (BAL)')
        plt.savefig(path_results + '\\' + HPP_name[plot_HPP] + '_Fig5.png', dpi = 300, bbox_inches = 'tight')
        print('> Saving Figure 5')
    
    
    # [figure] (cf. Fig. 2 main paper, Fig. S5)
    if Figure6_on == 1:
        if year_start + plot_year < year_operation_start[plot_HPP] or year_start + plot_year > year_operation_end[plot_HPP]:
            print('> No Figure 6: selected plot_year falls outside of operation period')
        else:
            # [plot] power mix for selected days of selected month
            fig = plt.figure()
            area_mix_full = [P_BAL_hydro_stable_hourly[hrs_year,plot_year,plot_HPP], P_BAL_hydro_flexible_hourly[hrs_year,plot_year,plot_HPP], P_BAL_wind_hourly[hrs_year,plot_year,plot_HPP], P_BAL_solar_hourly[hrs_year,plot_year,plot_HPP], plot_RoR_part*P_BAL_hydro_RoR_hourly[hrs_year,plot_year,plot_HPP]]
            labels_generation_BAL = ['Hydropower (stable)', 'Hydropower (flexible)', 'Wind power', 'Solar power', 'Hydropower (RoR)']
            plt.stackplot(np.array(hrs_year), area_mix_full, labels = labels_generation_BAL, colors = [colour_hydro_stable, colour_hydro_flexible, colour_wind, colour_solar, colour_hydro_RoR])
            if plot_ELCC_line == 1: plt.plot(np.array(hrs_year), L_followed_BAL_hourly[hrs_year,plot_year,plot_HPP], label = 'ELCC', color = 'black', linewidth = 3)
            plt.legend(loc = 'center left', bbox_to_anchor = (1, 0.5))
            plt.xticks(np.array(np.arange(hrs_year[0],hrs_year[-1] + hrs_day,hrs_day)), days_bymonth_byyear_axis)
            plt.xlim([hrs_day*plot_day_load, hrs_day*(plot_day_load + plot_num_days)])
            plt.ylim([0, np.max(np.nansum(area_mix_full, axis = 0)*1.1)])
            plt.xlabel('Day of the year')
            plt.ylabel('Power generation (MWh/h)')
            plt.title('Daily generation & load profiles (BAL)')
            plt.savefig(path_results + '\\' + HPP_name[plot_HPP] + '_Fig6_' + 'y' + str(plot_year + 1) + 'm' + str(plot_month) + 'd' + str(plot_day_month) + '_' + str(plot_num_days) + 'days.png', dpi = 300, bbox_inches = 'tight')
            print('> Saving Figure 6')
    
    
    # [check] if STOR scenario available
    if STOR_break[plot_HPP] == 0 and option_storage == 1:
        
        # [figure] (cf. Fig. S4a, S9a)
        if Figure4_on == 1:
            if year_start + plot_year < year_operation_start[plot_HPP] or year_start + plot_year > year_operation_end[plot_HPP]:
                print('> No Figure 4b: selected plot_year falls outside of operation period')
            else:
                # [plot] average monthly power mix in user-selected year
                fig = plt.figure()
                area_mix_STOR_bymonth = [E_hydro_STOR_stable_bymonth[:,plot_year,plot_HPP], E_hydro_STOR_flexible_bymonth[:,plot_year,plot_HPP], E_wind_STOR_bymonth[:,plot_year,plot_HPP], E_solar_STOR_bymonth[:,plot_year,plot_HPP], -1*E_hydro_STOR_pump_bymonth[:,plot_year,plot_HPP]]/days_year[:,plot_year]*10**3/hrs_day
                labels_generation_STOR = ['Hydropower (stable)', 'Hydropower (flexible)', 'Wind power', 'Solar power', 'Stored']
                labels_load = 'ELCC'
                plt.stackplot(np.array(range(months_yr)), area_mix_STOR_bymonth, labels = labels_generation_STOR, colors = [colour_hydro_stable, colour_hydro_flexible, colour_wind, colour_solar, colour_hydro_pumped])
                if plot_ELCC_line == 1: plt.plot(np.array(range(months_yr)), ELCC_STOR_bymonth[:,plot_year,plot_HPP], label = labels_load, color = 'black', linewidth = 3)
                plt.legend(loc = 'center left', bbox_to_anchor = (1, 0.5))
                plt.xticks(np.array(range(months_yr)),months_names_full, rotation = 'vertical')
                plt.ylabel('Power generation (MWh/h)')
                plt.title('monthly power generation (selected year #' + str(plot_year + 1) + ', STOR)')
                plt.savefig(path_results + '\\' + HPP_name[plot_HPP] + '_Fig4_' + 'y' + str(plot_year + 1) + '_b.png', dpi = 300, bbox_inches = 'tight')
                print('> Saving Figure 4b')
        
        
        # [figure] (cf. Fig. S4b, S9b)
        if Figure5_on == 1:
            # [plot] power mix by year
            fig = plt.figure()
            E_generated_STOR_bymonth_sum = [np.sum(E_hydro_STOR_stable_bymonth[:,:,plot_HPP], axis = 0), np.sum(E_hydro_STOR_flexible_bymonth[:,:,plot_HPP], axis = 0), np.sum(E_wind_STOR_bymonth[:,:,plot_HPP], axis = 0), np.sum(E_solar_STOR_bymonth[:,:,plot_HPP], axis = 0), -1*np.sum(E_hydro_STOR_pump_bymonth[:,:,plot_HPP], axis = 0)]
            plt.bar(np.array(range(len(simulation_years))), E_generated_STOR_bymonth_sum[0], bottom = np.sum(E_generated_STOR_bymonth_sum[0:0], axis = 0), label = 'Hydropower (stable)', color = colour_hydro_stable)
            plt.bar(np.array(range(len(simulation_years))), E_generated_STOR_bymonth_sum[1], bottom = np.sum(E_generated_STOR_bymonth_sum[0:1], axis = 0), label = 'Hydropower (flexible)', color = colour_hydro_flexible)
            plt.bar(np.array(range(len(simulation_years))), E_generated_STOR_bymonth_sum[2], bottom = np.sum(E_generated_STOR_bymonth_sum[0:2], axis = 0), label = 'Wind power', color = colour_wind)
            plt.bar(np.array(range(len(simulation_years))), E_generated_STOR_bymonth_sum[3], bottom = np.sum(E_generated_STOR_bymonth_sum[0:3], axis = 0), label = 'Solar power', color = colour_solar)
            plt.bar(np.array(range(len(simulation_years))), E_generated_STOR_bymonth_sum[4], bottom = np.sum(E_generated_STOR_bymonth_sum[0:4], axis = 0), label = 'Stored', color = colour_hydro_pumped)
            if plot_ELCC_line == 1: plt.plot(np.array(range(len(simulation_years))), ELCC_STOR_yearly[:,plot_HPP]/10**3, label = 'ELCC', color = 'black', linewidth = 3)
            plt.legend(loc = 'center left', bbox_to_anchor = (1, 0.5))
            plt.xticks(np.array(range(len(simulation_years))), np.array(range(len(simulation_years))) + 1)
            plt.xlabel('year')
            plt.ylabel('Power generation (GWh/year)')
            plt.ylim([0, np.max(np.sum(E_generated_STOR_bymonth_sum, axis = 0))*1.1])
            plt.title('Multiannual generation (STOR)')
            plt.savefig(path_results + '\\' + HPP_name[plot_HPP] + '_Fig5_b.png', dpi = 300, bbox_inches = 'tight')
            print('> Saving Figure 5b')
        
        
        # [figure] (cf. Fig. 2 main paper, Fig. S5)
        if Figure6_on == 1:
            if year_start + plot_year < year_operation_start[plot_HPP] or year_start + plot_year > year_operation_end[plot_HPP]:
                print('> No Figure 6b: selected plot_year falls outside of operation period')
            else:
                # [plot] power mix for selected days of selected month
                fig = plt.figure()
                area_mix_full = [P_STOR_hydro_stable_hourly[hrs_year,plot_year,plot_HPP], P_STOR_hydro_flexible_hourly[hrs_year,plot_year,plot_HPP], P_STOR_wind_hourly[hrs_year,plot_year,plot_HPP], P_STOR_solar_hourly[hrs_year,plot_year,plot_HPP], -1*P_STOR_pump_hourly[hrs_year,plot_year,plot_HPP]]
                labels_generation_STOR = ['Hydropower (stable)', 'Hydropower (flexible)', 'Wind power', 'Solar power', 'Hydropower (RoR)']
                plt.stackplot(np.array(hrs_year), area_mix_full, labels = labels_generation_STOR, colors = [colour_hydro_stable, colour_hydro_flexible, colour_wind, colour_solar, colour_hydro_pumped])
                if plot_ELCC_line == 1: plt.plot(np.array(hrs_year), L_followed_STOR_hourly[hrs_year,plot_year,plot_HPP], label = 'ELCC', color = 'black', linewidth = 3)
                plt.legend(loc = 'center left', bbox_to_anchor = (1, 0.5))
                plt.xticks(np.array(np.arange(hrs_year[0],hrs_year[-1] + hrs_day,hrs_day)), days_bymonth_byyear_axis)
                plt.xlim([hrs_day*plot_day_load, hrs_day*(plot_day_load + plot_num_days)])
                plt.ylim([0, np.max(np.sum(area_mix_full, axis = 0)*1.1)])
                plt.xlabel('Day of the year')
                plt.ylabel('Power generation (MWh/h)')
                plt.title('Daily generation & load profiles (STOR)')
                plt.savefig(path_results + '\\' + HPP_name[plot_HPP] + '_Fig6_' + 'y' + str(plot_year + 1) + 'm' + str(plot_month) + 'd' + str(plot_day_month) + '_' + str(plot_num_days) + 'days_b.png', dpi = 300, bbox_inches = 'tight')
                print('> Saving Figure 6b')
    
    
    # [calculate] outflow rule parameters
    if Figure7_on == 1:
        
        # [preallocate] vectors for outflow rules
        h_BAL_rules_stable_bymonth = np.zeros(shape = (months_yr,len(simulation_years)))
        h_BAL_rules_total_bymonth = np.zeros(shape = (months_yr,len(simulation_years),int(np.max(days_year)),hrs_day))
        Q_out_net_BAL_rules_stable_bymonth = np.full([months_yr,len(simulation_years)], np.nan)
        Q_out_net_BAL_rules_total_bymonth = np.full([months_yr,len(simulation_years),int(np.max(days_year)),hrs_day], np.nan)
        h_STOR_rules_stable_bymonth = np.zeros(shape = (months_yr,len(simulation_years)))
        h_STOR_rules_total_bymonth = np.zeros(shape = (months_yr,len(simulation_years),int(np.max(days_year)),hrs_day))
        Q_out_net_STOR_rules_stable_bymonth = np.full([months_yr,len(simulation_years)], np.nan)
        Q_out_net_STOR_rules_total_bymonth = np.full([months_yr,len(simulation_years),int(np.max(days_year)),hrs_day], np.nan)
        
        
        # [loop] across all simulation years to calculate release for each day, hour, month and year
        for y in range(len(simulation_years)):
            
            # [loop] across all months in each year
            
            for m in range(months_yr):
                
                # [arrange] hourly head and outflow values for each month
                temp_head_BAL_bymonth = h_BAL_hourly[int(positions[m,y]):int(positions[m+1,y]),y,plot_HPP]
                temp_Q_BAL_bymonth = Q_BAL_out_hourly[int(positions[m,y]):int(positions[m+1,y]),y,plot_HPP] - Q_in_RoR_hourly[int(positions[m,y]):int(positions[m+1,y]),y,plot_HPP] - Q_BAL_spill_hourly[int(positions[m,y]):int(positions[m+1,y]),y,plot_HPP]
                temp_Q_BAL_bymonth[temp_Q_BAL_bymonth < 0] = np.nan
                
                # [arrange] according to specific hours of day
                # [loop] across all hours of the day
                for hr in range(hrs_day):
                    
                    # [find] head during specific hours
                    temp_head_bymonth_hr = temp_head_BAL_bymonth[hr::hrs_day]
                    
                    # [find] outflow during specific hours
                    temp_Q_bymonth_hr = temp_Q_BAL_bymonth[hr::hrs_day]
                    
                    # [loop] across all days of the month to find rules for flexible outflow
                    for day in range(int(days_year[m,y])):
                        
                        # [arrange] head and outflow for each hour, day, month, year
                        h_BAL_rules_total_bymonth[m,y,day,hr] = temp_head_bymonth_hr[day]
                        Q_out_net_BAL_rules_total_bymonth[m,y,day,hr] = temp_Q_bymonth_hr[day]
                
                # [repeat] in case STOR scenario activated
                if STOR_break[plot_HPP] == 0:
    
                    # [arrange] hourly head and outflow values for each month
                    temp_head_STOR_bymonth = h_STOR_hourly[int(positions[m,y]):int(positions[m+1,y]),y,plot_HPP]
                    temp_Q_STOR_bymonth = Q_STOR_stable_hourly[int(positions[m,y]):int(positions[m+1,y]),y,plot_HPP] + Q_STOR_flexible_hourly[int(positions[m,y]):int(positions[m+1,y]),y,plot_HPP]
                    #temp_Q_STOR_bymonth = Q_STOR_out_hourly[int(positions[m,y]):int(positions[m+1,y]),y,plot_HPP] - Q_in_RoR_hourly[int(positions[m,y]):int(positions[m+1,y]),y,plot_HPP] - Q_STOR_spill_hourly_upper[int(positions[m,y]):int(positions[m+1,y]),y,plot_HPP]
                    temp_Q_STOR_bymonth[temp_Q_STOR_bymonth < 0] = np.nan
                    
                    # [arrange] according to specific hours of day
                    # [loop] across all hours of the day
                    for hr in range(hrs_day):
                        
                        # [find] head during specific hours
                        temp_head_bymonth_hr = temp_head_STOR_bymonth[hr::hrs_day]
                        
                        # [find] outflow during specific hours
                        temp_Q_bymonth_hr = temp_Q_STOR_bymonth[hr::hrs_day]
                        
                        # [loop] across all days of the month to find rules for flexible outflow
                        for day in range(int(days_year[m,y])):
                            
                            # [arrange] head and outflow for each hour, day, month, year
                            h_STOR_rules_total_bymonth[m,y,day,hr] = temp_head_bymonth_hr[day]
                            Q_out_net_STOR_rules_total_bymonth[m,y,day,hr] = temp_Q_bymonth_hr[day]
                    
            
    # [figure] approximate release rules for selected months and hours of day (Fig. 2b main paper)
    if Figure7_on == 1:
        fig = plt.figure()
        
        # [loop] across selected hours of day
        for hr in plot_rules_hr:
            # [loop] across selected months
            for m in np.array(plot_rules_month) - 1:
                
                # [preallocate] temporary vectors to store head and outflow
                temp_h = np.zeros(shape = (len(simulation_years)))
                temp_Q = np.zeros(shape = (len(simulation_years)))
                temp_Q_std = np.zeros(shape = (len(simulation_years)))
                temp_Q_025 = np.zeros(shape = (len(simulation_years)))
                temp_Q_075 = np.zeros(shape = (len(simulation_years)))
                
                # [loop] across all simulation years
                for y in range(len(simulation_years)):
                    
                    if year_start + y < year_operation_start[plot_HPP] or year_start + y > year_operation_end[plot_HPP]:
                        temp_Q[y] = np.nan
                        temp_h[y] = np.nan
                        temp_Q_std[y] = np.nan
                        temp_Q_025[y] = np.nan
                        temp_Q_075[y] = np.nan
                        continue
                    
                    # [check] mark drought incidences
                    if hydro_BAL_curtailment_factor_monthly[m,y,plot_HPP] == 0:
                        temp_Q[y] = np.nan
                        temp_h[y] = np.nan
                        temp_Q_std[y] = np.nan
                        temp_Q_025[y] = np.nan
                        temp_Q_075[y] = np.nan
                        continue
                    
                    # [calculate] head at given hour of day for all days in a single month in a single year
                    temp = h_BAL_rules_total_bymonth[m,y,0:int(days_year[m,y]),hr]
                    
                    # [calculate] take the mean for that time of day in that month
                    temp_h[y] = np.nanmedian(temp)
                    
                    # [calculate] outflow at given hour of day for all days in a single month in a single year
                    temp = Q_out_net_BAL_rules_total_bymonth[m,y,0:int(days_year[m,y]),hr]
                    
                    temp_Q[y] = np.nanmedian(temp)
                    temp_Q_std[y] = np.nanstd(temp)
                    temp_Q_025[y] = np.nanpercentile(temp,25)
                    temp_Q_075[y] = np.nanpercentile(temp,75)
                    
                
                # [check] remove non-operational years and drought incidences
                temp_Q = temp_Q[np.isfinite(temp_Q)]
                temp_h = temp_h[np.isfinite(temp_h)]
                temp_Q_std = temp_Q_std[np.isfinite(temp_Q_std)]
                temp_Q_025 = temp_Q_025[np.isfinite(temp_Q_025)]
                temp_Q_075 = temp_Q_075[np.isfinite(temp_Q_075)]
                
                # specify errorbar values
                yerr = [temp_Q - temp_Q_025, temp_Q_075 - temp_Q]
                
                plt.errorbar(temp_h, temp_Q, yerr = yerr, fmt='^', label = ('regulated outflow ' + str(hr) + 'h ' + str(months_names_full[m])) )
                temp_fit = np.polyfit(temp_h, temp_Q, 1)
                plt.plot(temp_h, temp_fit[1] + temp_fit[0]*temp_h, color = 'black', linestyle = '--', label = ('regulated outflow ' + str(hr) + 'h ' + str(months_names_full[m]) + ' fit') )
            
        
        plt.plot([np.nanmin(h_BAL_hourly[:,:,plot_HPP]), np.nanmax(h_BAL_hourly[:,:,plot_HPP])], [np.nanmean(Q_BAL_stable_hourly[:,:,plot_HPP]), np.nanmean(Q_BAL_stable_hourly[:,:,plot_HPP])], color = 'black', label = 'average fixed outflow')
        plt.legend(loc = 'center left', bbox_to_anchor = (1, 0.5))
        plt.xlabel('Hydraulic head (m)')
        plt.ylabel('$Q_{out}$ (m$^3$/s)')
        plt.title('release rules (BAL)')
        plt.savefig(path_results + '\\' + HPP_name[plot_HPP] + '_Fig7.png', dpi = 300, bbox_inches = 'tight')
        print('> Saving Figure 7')
        
        # [repeat] in case STOR scenario activated
        if STOR_break[plot_HPP] == 0:
            
            fig = plt.figure()
            
            # [loop] across selected hours of day
            for hr in plot_rules_hr:
                # [loop] across selected months
                for m in np.array(plot_rules_month) - 1:
                    
                    # [preallocate] temporary vectors to store head and outflow
                    temp_h = np.zeros(shape = (len(simulation_years)))
                    temp_Q = np.zeros(shape = (len(simulation_years)))
                    temp_Q_std = np.zeros(shape = (len(simulation_years)))
                    temp_Q_025 = np.zeros(shape = (len(simulation_years)))
                    temp_Q_075 = np.zeros(shape = (len(simulation_years)))
                    
                    # [loop] across all simulation years
                    for y in range(len(simulation_years)):
                        
                        if year_start + y < year_operation_start[plot_HPP] or year_start + y > year_operation_end[plot_HPP]:
                            temp_Q[y] = np.nan
                            temp_h[y] = np.nan
                            temp_Q_std[y] = np.nan
                            temp_Q_025[y] = np.nan
                            temp_Q_075[y] = np.nan
                            continue
                        
                        # [check] mark drought incidences
                        if hydro_STOR_curtailment_factor_monthly[m,y,plot_HPP] == 0:
                            temp_Q[y] = np.nan
                            temp_h[y] = np.nan
                            temp_Q_std[y] = np.nan
                            temp_Q_025[y] = np.nan
                            temp_Q_075[y] = np.nan
                            continue
                        
                        # [calculate] head at given hour of day for all days in a single month in a single year
                        temp = h_STOR_rules_total_bymonth[m,y,0:int(days_year[m,y]),hr]
                        
                        # [calculate] take the mean for that time of day in that month
                        temp_h[y] = np.nanmedian(temp)
                        
                        # [calculate] outflow at given hour of day for all days in a single month in a single year
                        temp = Q_out_net_STOR_rules_total_bymonth[m,y,0:int(days_year[m,y]),hr]
                        
                        temp_Q[y] = np.nanmedian(temp)
                        temp_Q_std[y] = np.nanstd(temp)
                        temp_Q_025[y] = np.nanpercentile(temp,25)
                        temp_Q_075[y] = np.nanpercentile(temp,75)
                            
                        
                    # [check] remove non-operational years and drought incidences
                    temp_Q = temp_Q[np.isfinite(temp_Q)]
                    temp_h = temp_h[np.isfinite(temp_h)]
                    temp_Q_std = temp_Q_std[np.isfinite(temp_Q_std)]
                    temp_Q_025 = temp_Q_025[np.isfinite(temp_Q_025)]
                    temp_Q_075 = temp_Q_075[np.isfinite(temp_Q_075)]
                    
                    # specify errorbar values
                    yerr = [temp_Q - temp_Q_025, temp_Q_075 - temp_Q]
                    
                    plt.errorbar(temp_h, temp_Q, yerr = yerr, fmt='^', label = ('regulated outflow ' + str(hr) + 'h ' + str(months_names_full[m])) )
                    temp_fit = np.polyfit(temp_h, temp_Q, 1)
                    plt.plot(temp_h, temp_fit[1] + temp_fit[0]*temp_h, color = 'black', linestyle = '--', label = ('regulated outflow ' + str(hr) + 'h ' + str(months_names_full[m]) + ' fit') )
                
            
            plt.plot([np.nanmin(h_STOR_hourly[:,:,plot_HPP]), np.nanmax(h_STOR_hourly[:,:,plot_HPP])], [np.nanmean(Q_STOR_stable_hourly[:,:,plot_HPP]), np.nanmean(Q_STOR_stable_hourly[:,:,plot_HPP])], color = 'black', label = 'average fixed outflow')
            plt.legend(loc = 'center left', bbox_to_anchor = (1, 0.5))
            plt.xlabel('Hydraulic head (m)')
            plt.ylabel('$Q_{out}$ (m$^3$/s)')
            plt.title('release rules (STOR - from upper reservoir)')
            plt.savefig(path_results + '\\' + HPP_name[plot_HPP] + '_Fig7b.png', dpi = 300, bbox_inches = 'tight')
            print('> Saving Figure 7b')
    
    
    # [calculate] turbine use statistics
    if Figure8_on == 1:
        
        # [calculate] capacity of each turbine (MW)
        P_unit = P_r_turb/no_turbines
        
        # [calculate] total hydropower generation (MW) per HPP
        P_CONV_hydro_total = P_CONV_hydro_stable_hourly + P_CONV_hydro_RoR_hourly
        P_BAL_hydro_total = P_BAL_hydro_stable_hourly + P_BAL_hydro_flexible_hourly + P_BAL_hydro_RoR_hourly
        P_STOR_hydro_total = P_STOR_hydro_stable_hourly + P_STOR_hydro_flexible_hourly
        
        # [preallocate] number of turbines in use
        no_turbines_used_CONV = np.full([int(np.max(sum(days_year)))*hrs_day*len(simulation_years)], np.nan)
        no_turbines_used_BAL = np.full([int(np.max(sum(days_year)))*hrs_day*len(simulation_years)], np.nan)
        no_turbines_used_STOR = np.full([int(np.max(sum(days_year)))*hrs_day*len(simulation_years)], np.nan)
        
        # [calculate] number of turbines in use for each time step by HPP
        # [loop] across the number of turbines
        for n in range(int(no_turbines[plot_HPP])):
            
            # [calculate] index counting backwards from all, all-but-one, all-but two turbines, &c.
            m = int(no_turbines[plot_HPP]) - n
            
            # [calculate] instances with all, all-but-one, all-but-two turbines active, &c.
            no_turbines_used_CONV[P_CONV_hydro_total[:,:,plot_HPP].ravel() <= m*P_unit[plot_HPP]] = m
            no_turbines_used_BAL[P_BAL_hydro_total[:,:,plot_HPP].ravel() <= m*P_unit[plot_HPP]] = m
            if STOR_break[plot_HPP] == 0:
                no_turbines_used_STOR[P_STOR_hydro_total[:,:,plot_HPP].ravel() <= m*P_unit[plot_HPP]] = m
        
        # [create] histogram of turbine use for selected HPP
        no_turbines_used_pdf_CONV = np.histogram(no_turbines_used_CONV, bins = np.array(range(1,int(no_turbines[plot_HPP]) + 2)))
        no_turbines_used_pdf_CONV = (no_turbines_used_pdf_CONV[0])/np.sum(no_turbines_used_pdf_CONV[0])
        no_turbines_used_pdf_BAL = np.histogram(no_turbines_used_BAL, bins = np.array(range(1,int(no_turbines[plot_HPP]) + 2)))
        no_turbines_used_pdf_BAL = (no_turbines_used_pdf_BAL[0])/np.sum(no_turbines_used_pdf_BAL[0])
        if STOR_break[plot_HPP] == 0:
            no_turbines_used_pdf_STOR = np.histogram(no_turbines_used_STOR, bins = np.array(range(1,int(no_turbines[plot_HPP]) + 2)))
            no_turbines_used_pdf_STOR = (no_turbines_used_pdf_STOR[0])/np.sum(no_turbines_used_pdf_STOR[0])
        
    # [figure] histogram of turbine use for selected HPP
    if Figure8_on == 1:
        fig = plt.figure()
        if HPP_category[plot_HPP] != 'RoR':
            plt.bar(np.array(range(int(no_turbines[plot_HPP]))),no_turbines_used_pdf_CONV, label = 'CONV', width = 0.8, color = colour_CONV)
            plt.bar(np.array(range(int(no_turbines[plot_HPP]))),no_turbines_used_pdf_BAL, label = 'BAL', width = 0.6, color = colour_BAL)
            plt.legend(loc = 'center left', bbox_to_anchor = (1, 0.5))
        if HPP_category[plot_HPP] == 'RoR':
            plt.bar(np.array(range(int(no_turbines[plot_HPP]))),no_turbines_used_pdf_BAL, width = 0.6, color = colour_CONV)
        if STOR_break[plot_HPP] == 0:
            plt.bar(np.array(range(int(no_turbines[plot_HPP]))),no_turbines_used_pdf_STOR, label = 'STOR', width = 0.4, color = colour_STOR)
            plt.legend(loc = 'center left', bbox_to_anchor = (1, 0.5))
        plt.xticks(np.array(range(int(no_turbines[plot_HPP]))), np.array(range(int(no_turbines[plot_HPP]))) + 1)
        plt.xlabel('Number of active turbines')
        plt.ylabel('Fraction of time')
        plt.title('Hydroturbine activity')
        plt.savefig(path_results + '\\' + HPP_name[plot_HPP] + '_Fig8.png', dpi = 300, bbox_inches = 'tight')
        print('> Saving Figure 8')
    
    
    # [figure] histogram of flexibility regime by month
    if Figure9_on == 1:
        fig = plt.figure()
        hist_maxed_out_monthly_BAL = [np.count_nonzero(cat_maxed_out_BAL_monthly[:,:,plot_HPP] == 0), np.count_nonzero(cat_maxed_out_BAL_monthly[:,:,plot_HPP] == 1.5), np.count_nonzero(cat_maxed_out_BAL_monthly[:,:,plot_HPP] == 0.5), np.count_nonzero(cat_maxed_out_BAL_monthly[:,:,plot_HPP] == 2), np.count_nonzero(cat_maxed_out_BAL_monthly[:,:,plot_HPP] == 1), np.count_nonzero(cat_maxed_out_BAL_monthly[:,:,plot_HPP] == -1)]
        hist_maxed_out_monthly_BAL = hist_maxed_out_monthly_BAL/np.sum(hist_maxed_out_monthly_BAL)
        plt.bar(np.array(range(len(hist_maxed_out_monthly_BAL))), hist_maxed_out_monthly_BAL, label = 'BAL', width = 0.8, color = colour_BAL)
        plt.legend(loc = 'center left', bbox_to_anchor = (1, 0.5))
        if STOR_break[plot_HPP] == 0:
            hist_maxed_out_monthly_STOR = [np.count_nonzero(cat_maxed_out_STOR_monthly[:,:,plot_HPP] == 0), np.count_nonzero(cat_maxed_out_STOR_monthly[:,:,plot_HPP] == 1.5), np.count_nonzero(cat_maxed_out_STOR_monthly[:,:,plot_HPP] == 0.5), np.count_nonzero(cat_maxed_out_STOR_monthly[:,:,plot_HPP] == 2), np.count_nonzero(cat_maxed_out_STOR_monthly[:,:,plot_HPP] == 1), np.count_nonzero(cat_maxed_out_STOR_monthly[:,:,plot_HPP] == -1)]
            hist_maxed_out_monthly_STOR = hist_maxed_out_monthly_STOR/np.sum(hist_maxed_out_monthly_STOR)
            plt.bar(np.array(range(len(hist_maxed_out_monthly_STOR))), hist_maxed_out_monthly_STOR, label = 'STOR', width = 0.6, color = colour_STOR)
            plt.legend(loc = 'center left', bbox_to_anchor = (1, 0.5))
        labels_maxed_out = ['Full \nflexibility', 'Full \nflexibility \n+ pumping', 'Flexibility \nbut periodic \nsaturation', 'Flexibility \n+ pumping \nbut periodic \nsaturation ', 'Fully \nsaturated', 'Shutdown']
        plt.xticks(np.array(range(len(hist_maxed_out_monthly_BAL))), labels_maxed_out, fontsize = 8)
        plt.ylabel('Fraction of months')
        plt.title('Operational regime - by-month categorisation')
        plt.savefig(path_results + '\\' + HPP_name[plot_HPP] + '_Fig9.png', dpi = 300, bbox_inches = 'tight')
        print('> Saving Figure 9')
        

# %% Tables
        
# [output] tables with time series for calibration run
if tables_on == 1 and HPP_category[plot_HPP] != 'RoR':
    
    print('> Writing output tables: calibration (CONV)')
    
    # [set] output filename
    output_filename_calibration = path_results + '\\' + "output_" + plot_HPP_name + "_calibration.xlsx"
    
    # [parse] lake volume (m^3)
    with pd.ExcelWriter(output_filename_calibration) as writer:
        pd.DataFrame(f_cascade_downstream[plot_HPP]*(V_CONV_hourly[:,:,plot_HPP] - V_CONV_hourly[0, np.min([year_calibration_start[plot_HPP], year_operation_start[plot_HPP]]) - year_start, plot_HPP]) + starting_volume).to_excel(writer, sheet_name = "volume (m^3) CONV", index = False, header = False)
    
    # [parse] head drop (m)
    with pd.ExcelWriter(output_filename_calibration, engine = "openpyxl", mode = "a") as writer: 
        pd.DataFrame(h_CONV_hourly[:,:,plot_HPP]).to_excel(writer, sheet_name = "head (m) CONV", index = False, header = False)
    
    # [parse] lake volume (m^3) if CONV superseded by cascade requirements
    if force_cascade_outflow[plot_HPP] == 1:
        with pd.ExcelWriter(output_filename_calibration, engine = "openpyxl", mode = "a") as writer: 
            pd.DataFrame(f_cascade_upstream[HPP_downstream]*(V_BAL_hourly[:,:,HPP_downstream] - V_BAL_hourly[0, np.min([year_calibration_start[plot_HPP], year_operation_start[plot_HPP]]) - year_start ,HPP_downstream]) + starting_volume).to_excel(writer, sheet_name = "volume (m^3) BAL calib", index = False, header = False)
            
    
# [output] tables with time series for dispatch run
if tables_on == 1 and calibration_only == 0:
    
    if HPP_category[plot_HPP] != 'RoR':
        print('> Writing output tables: dispatch (BAL/STOR)')
    if HPP_category[plot_HPP] == 'RoR':
        print('> Writing output tables: RoR generation')
    
    # [set] output filename
    if HPP_category[plot_HPP] != 'RoR':
        output_filename_dispatch = path_results + '\\' + "output_" + plot_HPP_name + "_dispatch.xlsx"
    if HPP_category[plot_HPP] == 'RoR':
        output_filename_dispatch = path_results + '\\' + "output_" + plot_HPP_name + "_RoR.xlsx"
    
    # [parse] run-of-river hydropower component (MW)
    with pd.ExcelWriter(output_filename_dispatch) as writer:
        pd.DataFrame(P_BAL_hydro_RoR_hourly[:,:,plot_HPP]).to_excel(writer, sheet_name = "hydro_RoR (MW) BAL", index = False, header = False)
    
    if HPP_category[plot_HPP] != 'RoR':
        # [parse] stable hydropower component (MW)
        with pd.ExcelWriter(output_filename_dispatch, engine = "openpyxl", mode = "a") as writer: 
            pd.DataFrame(P_BAL_hydro_stable_hourly[:,:,plot_HPP]).to_excel(writer, sheet_name = "hydro_stable (MW) BAL", index = False, header = False)
        if STOR_break[plot_HPP] == 0:
           with pd.ExcelWriter(output_filename_dispatch, engine = "openpyxl", mode = "a") as writer: 
               pd.DataFrame(P_STOR_hydro_stable_hourly[:,:,plot_HPP]).to_excel(writer, sheet_name = "hydro_stable (MW) STOR", index = False, header = False)
        
    if HPP_category[plot_HPP] != 'RoR':
        # [parse] flexible hydropower component (MW)
        with pd.ExcelWriter(output_filename_dispatch, engine = "openpyxl", mode = "a") as writer: 
            pd.DataFrame(P_BAL_hydro_flexible_hourly[:,:,plot_HPP]).to_excel(writer, sheet_name = " hydro_flexible (MW) BAL", index = False, header = False)
        if STOR_break[plot_HPP] == 0:
           with pd.ExcelWriter(output_filename_dispatch, engine = "openpyxl", mode = "a") as writer: 
               pd.DataFrame(P_STOR_hydro_flexible_hourly[:,:,plot_HPP]).to_excel(writer, sheet_name = "hydro_flexible (MW) STOR", index = False, header = False)
        
    if HPP_category[plot_HPP] != 'RoR':    
        # [parse] solar component (MW)
        with pd.ExcelWriter(output_filename_dispatch, engine = "openpyxl", mode = "a") as writer: 
            pd.DataFrame(P_BAL_solar_hourly[:,:,plot_HPP]).to_excel(writer, sheet_name = "solar (MW) BAL", index = False, header = False)
        if STOR_break[plot_HPP] == 0:
           with pd.ExcelWriter(output_filename_dispatch, engine = "openpyxl", mode = "a") as writer: 
               pd.DataFrame(P_STOR_solar_hourly[:,:,plot_HPP]).to_excel(writer, sheet_name = "solar (MW) STOR", index = False, header = False) 
        
    if HPP_category[plot_HPP] != 'RoR':
        # [parse] wind component (MW)
        with pd.ExcelWriter(output_filename_dispatch, engine = "openpyxl", mode = "a") as writer: 
            pd.DataFrame(P_BAL_wind_hourly[:,:,plot_HPP]).to_excel(writer, sheet_name = "wind (MW) BAL", index = False, header = False)
        if STOR_break[plot_HPP] == 0:
           with pd.ExcelWriter(output_filename_dispatch, engine = "openpyxl", mode = "a") as writer: 
               pd.DataFrame(P_STOR_wind_hourly[:,:,plot_HPP]).to_excel(writer, sheet_name = "wind (MW) STOR", index = False, header = False) 
    
    if STOR_break[plot_HPP] == 0:
        # [parse] pumping power (MW)
       with pd.ExcelWriter(output_filename_dispatch, engine = "openpyxl", mode = "a") as writer: 
           pd.DataFrame(P_STOR_pump_hourly[:,:,plot_HPP]).to_excel(writer, sheet_name = "hydro pumped (MW) STOR", index = False, header = False)
        
    if HPP_category[plot_HPP] != 'RoR':
        # [parse] ELCC component (MW)
        with pd.ExcelWriter(output_filename_dispatch, engine = "openpyxl", mode = "a") as writer: 
            pd.DataFrame(L_followed_BAL_hourly[:,:,plot_HPP]).to_excel(writer, sheet_name = "ELCC (MW) BAL", index = False, header = False)
        if STOR_break[plot_HPP] == 0:
           with pd.ExcelWriter(output_filename_dispatch, engine = "openpyxl", mode = "a") as writer: 
               pd.DataFrame(L_followed_STOR_hourly[:,:,plot_HPP]).to_excel(writer, sheet_name = "ELCC (MW) STOR", index = False, header = False) 
        
    if HPP_category[plot_HPP] != 'RoR':
        # [parse] lake volume (m^3)
        with pd.ExcelWriter(output_filename_dispatch, engine = "openpyxl", mode = "a") as writer: 
            pd.DataFrame(f_cascade_downstream[plot_HPP]*(V_BAL_hourly[:,:,plot_HPP] - V_BAL_hourly[0, np.min([year_calibration_start[plot_HPP], year_operation_start[plot_HPP]]) - year_start ,plot_HPP]) + starting_volume).to_excel(writer, sheet_name = "volume (m^3) BAL", index = False, header = False)
        if STOR_break[plot_HPP] == 0:
           with pd.ExcelWriter(output_filename_dispatch, engine = "openpyxl", mode = "a") as writer: 
               pd.DataFrame(f_cascade_downstream[plot_HPP]*(V_STOR_hourly_upper[:,:,plot_HPP] - V_STOR_hourly_upper[0, np.min([year_calibration_start[plot_HPP], year_operation_start[plot_HPP]]) - year_start ,plot_HPP]) + starting_volume).to_excel(writer, sheet_name = "volume (m^3) STOR", index = False, header = False) 
        if STOR_break[plot_HPP] == 0:
           with pd.ExcelWriter(output_filename_dispatch, engine = "openpyxl", mode = "a") as writer: 
               pd.DataFrame(V_STOR_hourly_lower[:,:,plot_HPP]).to_excel(writer, sheet_name = "volume lower (m^3) STOR", index = False, header = False)
               
    if HPP_category[plot_HPP] != 'RoR':
        # [parse] head drop (m)
        with pd.ExcelWriter(output_filename_dispatch, engine = "openpyxl", mode = "a") as writer: 
            pd.DataFrame(h_BAL_hourly[:,:,plot_HPP]).to_excel(writer, sheet_name = "head (m) BAL", index = False, header = False)
        if STOR_break[plot_HPP] == 0:
           with pd.ExcelWriter(output_filename_dispatch, engine = "openpyxl", mode = "a") as writer: 
               pd.DataFrame(h_STOR_hourly[:,:,plot_HPP]).to_excel(writer, sheet_name = "head (m) STOR", index = False, header = False) 
        
    if HPP_category[plot_HPP] != 'RoR':
        # [parse] outflow (m^3/s)
        with pd.ExcelWriter(output_filename_dispatch, engine = "openpyxl", mode = "a") as writer: 
            pd.DataFrame(Q_BAL_out_hourly[:,:,plot_HPP]).to_excel(writer, sheet_name = "outflow (m^3 s^-1) BAL", index = False, header = False)
        if STOR_break[plot_HPP] == 0:
           with pd.ExcelWriter(output_filename_dispatch, engine = "openpyxl", mode = "a") as writer: 
               pd.DataFrame(Q_STOR_out_hourly[:,:,plot_HPP]).to_excel(writer, sheet_name = "outflow (m^3 s^-1) STOR", index = False, header = False) 
    
    if STOR_break[plot_HPP] == 0:
        # [parse] pumped flow into upper reservoir (m^3/s)
       with pd.ExcelWriter(output_filename_dispatch, engine = "openpyxl", mode = "a") as writer: 
           pd.DataFrame(Q_STOR_pump_hourly[:,:,plot_HPP]).to_excel(writer, sheet_name = "pumped flow (m^3 s^-1) STOR", index = False, header = False)
        