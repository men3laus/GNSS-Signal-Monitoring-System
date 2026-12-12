# AI USE: This file was generated with OpenAI Codex at the author's request.
# Field definitions:
# https://rnl-data.ae.utexas.edu/datastore/satNavCourse/logFileDocumentation/channeldef.txt
# https://rnl-data.ae.utexas.edu/datastore/satNavCourse/logFileDocumentation/navsoldef.txt
# Timing and Earth rotation:
# https://gssc.esa.int/navipedia/index.php/Emission_Time_Computation
# https://gssc.esa.int/navipedia/index.php/Satellite_Coordinates_Computation

import numpy as np
from gnss_lib_py import NavData, find_sv_states, calculate_pseudorange_corr


# use channel's measured pseudorange and navsol's receiver position/clock to:
# 1. select a valid CDDIS ephemeris and calculate satellite position/clock at transmission
# 2. account for Earth's rotation during signal travel and calculate geometric distance
# 3. add receiver/satellite clock corrections and modeled atmospheric delays
# 4. return measured - predicted pseudorange in meters, before normalization
def calculate_pseudorange_residual(entry, solution, ephemerides):
    # entry: one row of transposed channel.mat, for a GPS L1 C/A satellite
    # solution: the matching row of transposed navsol.mat
    # ephemerides: the RinexNav object already loaded from CDDIS
    # returns observed - predicted pseudorange, in meters; normalize afterwards
    # NOTE: this uses navsol's estimated position/clock, not independent ground truth

    c = 299792458
    earth_rotation_rate = 7.2921151467e-5 # radians per second

    satellite_number = int(entry[13])
    if not 1 <= satellite_number <= 32 or entry[12] != 0:
        raise ValueError('This function expects a GPS L1 C/A entry.')
    if entry[2] == 9999 or entry[9] == 0 or solution[11] == 0:
        raise ValueError('The channel entry or navigation solution is invalid.')
    if entry[2] != solution[0] or abs(entry[3] + entry[4] - solution[1] - solution[2]) > 1e-6:
        raise ValueError('The channel entry and navigation solution must have the same ORT.')

    pseudorange = entry[7] # meters, before normalization
    receiver_position = np.array(solution[3:6]) # ECEF X, Y, Z in meters
    receiver_clock_bias = solution[6] # already in meters

    # convert ORT to seconds since the GPS epoch, retaining the week number
    # ORT uses the receiver clock; subtracting deltR/c gives GPS reception time
    ORT = entry[2] * 604800 + entry[3] + entry[4]
    reception_time = ORT - receiver_clock_bias / c
    satellite_time = ORT - pseudorange / c

    # select this satellite's healthy broadcast records
    satellite_ephemerides = ephemerides.where('gnss_id', 'gps')
    satellite_ephemerides = satellite_ephemerides.where('sv_id', satellite_number)
    satellite_ephemerides = satellite_ephemerides.where('health', 0)

    # choose the closest orbit reference time within its fit interval
    # only use records that were already broadcast at the observation time
    closest_index = -1
    closest_difference = float('inf')
    for i in range(len(satellite_ephemerides)):
        week = satellite_ephemerides['gps_week', i]
        reference_time = week * 604800 + satellite_ephemerides['t_oe', i]
        broadcast_time = week * 604800 + satellite_ephemerides['TransTime', i]
        fit_hours = satellite_ephemerides['FitIntvl', i]
        if not np.isfinite(fit_hours) or fit_hours <= 0:
            fit_hours = 4 # standard GPS fit interval when not specified
        difference = abs(satellite_time - reference_time)
        if broadcast_time <= reception_time and difference <= fit_hours * 3600 / 2:
            if difference < closest_difference:
                closest_index = i
                closest_difference = difference
    if closest_index == -1:
        raise ValueError(f'No suitable broadcast ephemeris for GPS satellite {satellite_number}.')
    ephemeris = satellite_ephemerides.copy(cols = [closest_index])

    # first estimate the satellite clock bias, then recompute at corrected time
    # find_sv_states expects milliseconds and returns b_sv_m already in meters
    # b_sv_m includes the clock polynomial, relativity, and L1 group delay (TGD)
    satellite_clock_bias = 0
    for i in range(2):
        transmission_time = satellite_time - satellite_clock_bias / c
        satellite_state = find_sv_states(transmission_time * 1000, ephemeris)
        satellite_clock_bias = satellite_state['b_sv_m'].item()
    satellite_position = satellite_state[['x_sv_m', 'y_sv_m', 'z_sv_m']]

    # rotate the satellite coordinates into the ECEF frame at reception
    # use geometric travel time here: pseudorange/c also contains clock errors
    travel_time = np.linalg.norm(satellite_position - receiver_position) / c
    angle = earth_rotation_rate * travel_time
    x, y, z = satellite_position
    satellite_position = np.array([
        np.cos(angle) * x + np.sin(angle) * y,
        -np.sin(angle) * x + np.cos(angle) * y,
        z
    ])
    geometric_range = np.linalg.norm(satellite_position - receiver_position)

    # the atmosphere helper expects a NavData receiver state
    # copy navsol's velocity/clock rate too, to satisfy that helper's input format
    receiver_state = NavData()
    for i in range(3):
        axis = ['x', 'y', 'z'][i]
        receiver_state[axis + '_rx_m'] = solution[3 + i]
        receiver_state['v' + axis + '_rx_mps'] = solution[7 + i]
        satellite_state[axis + '_sv_m'] = satellite_position[i]
    receiver_state['b_rx_m'] = receiver_clock_bias
    receiver_state['b_dot_rx_mps'] = solution[10]

    # get the most recent day's ionospheric coefficients from the RINEX header
    iono_params = None
    for day in sorted(ephemerides.iono_params):
        if day <= reception_time * 1000:
            iono_params = ephemerides.iono_params[day]
    if iono_params is None or 'gps' not in iono_params:
        raise ValueError('The RINEX header does not supply GPS ionospheric coefficients for this epoch.')

    # model the atmospheric delays: a simple troposphere model and Klobuchar ionosphere
    tropo_delay, iono_delay = calculate_pseudorange_corr(
        reception_time * 1000, state = receiver_state,
        sv_posvel = satellite_state, iono_params = iono_params
    )

    # all terms are now in meters; receiver and satellite clock signs are opposite
    predicted_pseudorange = geometric_range + receiver_clock_bias - satellite_clock_bias
    predicted_pseudorange += tropo_delay.item() + iono_delay.item()
    return float(pseudorange - predicted_pseudorange)
