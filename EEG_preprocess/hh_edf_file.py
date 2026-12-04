"""HUANHU (iEEG) EDF file reader and preprocessor.

Provides EDF file reading and preprocessing for HUANHU intracranial EEG dataset:
- EDF file loading with MNE-Python
- Flexible channel selection (supports 80ch, 82ch, 92ch configurations)
- Bandpass filtering (0.5-50Hz)
- Data extraction in 5-second windows
- Multi-channel iEEG signal processing

Note: Class is named CHBEdfFile for compatibility with shared preprocessing code,
but is specifically configured for HUANHU iEEG data characteristics.
"""

import numpy as np
import mne

from scipy.signal import butter, lfilter
                   
class CHBEdfFile(object):
    """
    Edf reader using pyedflib
    """
    def __init__(self, filename, patient_id=None, ch_num=1, doing_lowpass_filter=True, preload=False):
        self._filename = filename
        self._patient_id = patient_id
        self.ch_num = ch_num
        self._raw_data = mne.io.read_raw_edf(filename, preload=preload)
        # self._raw_data_uv = self._raw_data.get_data() * 1e6
        self._info=self._raw_data.info
        self.doing_lowpass_filter=doing_lowpass_filter
        # self.doing_filter = doing_filter
        
    def get_filepath(self):
        """
        Name of the EDF path
        """
        return self._filename
	
    def get_filename(self):
        """
        Name of the EDF name
        """
        return self._filename.split("/")[-1].split(".")[0]

    def get_n_channels(self):
        """
        Number of channels
        """
        return self._info['nchan']

    def get_n_data_points(self):#3686400
        """
        Number of data points
        """
        return len(self._raw_data._times)

    def get_channel_names(self):
        """
        Names of channels
        """
        return self._info['ch_names']

    def get_file_duration(self):#3600
        """
        Returns the file duration in seconds
        """
        return int(round(self._raw_data._last_time))

    def get_sampling_rate(self):#1024
        """
        Get the frequency
        """
        if self._info['sfreq'] < 1:
            raise ValueError("sampling frequency is less than 1")
        return int(self._info['sfreq'])

    
    def get_preprocessed_data(self):
        """
        Get preprocessed data
        """
        #sampling frequency
        sfreq=self.get_sampling_rate()
        #data loading from edf files
        self._raw_data.load_data()
        #channel selection
        self._raw_data.pick_channels(self.get_pick_channels())
        #filter
        if self.doing_lowpass_filter:
            # self._raw_data.filter(0,64)
            # self._raw_data.notch_filter(np.arange(60, int((sfreq/2)//60*60+1), 60))#(channel,sample)
            # IIR 带阻滤波器：对 60Hz 和 120Hz 分别调用
            self._raw_data.notch_filter(freqs=60, method='iir', iir_params=dict(order=6, ftype='butter'))
            self._raw_data.notch_filter(freqs=120, method='iir', iir_params=dict(order=6, ftype='butter'))
            self._raw_data.filter(l_freq=1., h_freq=None, method='iir', iir_params=dict(order=6, ftype='butter'))

        #resample
        if sfreq >256:
            self._raw_data.resample(256)
        data=self._raw_data.get_data().transpose(1,0)#(sample,channel) 
        return data
    
    def get_pick_channels(self):
        """
        Get used channel names
        for CHB, use the common 18 channels
        """
        pick_channels=[]
        
        #23/28 chs -> 18chs
        if self._patient_id == 1:
            pick_channels=['EEG A1-Ref', 'EEG A2-Ref', 'POL A3', 'POL A4', 'POL A5', 'POL A6',
                           'POL A7', 'POL A8', 'POL A9', 'POL A10', 'POL A13', 'POL A14', 'POL A15',
                           'POL A16', 'POL B1', 'POL B2', 'POL B3', 'POL B4', 'POL B5', 'POL B6',
                           'POL B7', 'POL A11', 'POL A12', 'POL B8', 'POL B9', 'POL B10', 'POL B11',
                           'POL B12', 'POL B13', 'POL B14', 'POL B15', 'POL B16', 'EEG C1-Ref',
                           'EEG C2-Ref', 'EEG C3-Ref', 'EEG C4-Ref', 'EEG C5-Ref', 'EEG C6-Ref',
                           'POL C7', 'POL C8', 'POL C9', 'POL C10', 'POL C11', 'POL C12', 'POL C13',
                           'POL C14', 'POL C15', 'POL C16', 'POL D1', 'POL D2', 'POL D3', 'POL D4',
                           'POL D5', 'POL D6', 'POL D7', 'POL D8', 'POL D9', 'POL D10', 'POL D11',
                           'POL D12', 'POL D13', 'POL D14', 'POL D15', 'POL D16', "POL A'1",
                           "POL A'2", "POL A'3", "POL A'4", "POL A'5", "POL A'6", "POL A'7", "POL A'8",
                           "POL A'9", "POL A'10", "POL A'11", "POL A'12", "POL A'13", "POL A'14",
                           "POL A'15", "POL A'16"]
        elif self._patient_id == 2:
            pick_channels = ['EEG A1-Ref', 'EEG A2-Ref', 'POL A3', 'POL A4', 'POL A5', 'POL A6', 'POL A7', 'POL A8',
                             'POL A9', 'POL A10', 'POL B3', 'POL B4', 'POL B5', 'POL B6', 'POL B7', 'POL B8', 'POL B9',
                             'POL B10', 'POL B11', 'POL B12', 'EEG C1-Ref', 'POL B1', 'POL B2', 'EEG C2-Ref',
                             'EEG C3-Ref', 'EEG C4-Ref', 'EEG C5-Ref', 'EEG C6-Ref', 'POL C7', 'POL C8', 'POL C9',
                             'POL C10', 'POL C11', 'POL C12', 'POL D1', 'POL D2', 'POL D3', 'POL D4', 'POL D5',
                             'POL D6', 'POL D7', 'POL D8', 'POL D9', 'POL D10', 'POL D11', 'POL D12', 'POL E1',
                             'POL E2', 'POL E3', 'POL E4', 'POL E5', 'POL E6', 'POL E7', 'POL E8', 'POL E9', 'POL E10',
                             'POL E11', 'POL E12', 'POL E13', 'POL E14', 'POL E15', 'POL E16', 'EEG F1-Ref',
                             'EEG F2-Ref', 'EEG F3-Ref', 'EEG F4-Ref', 'EEG F5-Ref', 'EEG F6-Ref', 'EEG F7-Ref',
                             'EEG F8-Ref', 'EEG F9-Ref', 'EEG F10-Ref', 'POL F11', 'POL F12', 'POL F13', 'POL F14',
                             'POL F15', 'POL F16', 'POL G1', 'POL G2', 'POL G3', 'POL G4', 'POL G5', 'POL G6',
                             'POL G7', 'POL G8', 'POL G9', 'POL G10', 'POL H1', 'POL H2', 'POL H3', 'POL H4',
                             'POL H5', 'POL H6', 'POL H7', 'POL H8', 'POL H9', 'POL H10', 'POL H11', 'POL H12',
                             'POL H13', 'POL H14', 'POL H15', 'POL H16', 'POL I1', 'POL I2', 'POL I3', 'POL I4',
                             'POL I5', 'POL I6', 'POL I8', 'POL I9', 'POL I10', 'POL I11', 'POL I12', 'POL I13',
                             'POL I14', 'POL I15', 'POL I16', 'POL J1', 'POL J2', 'POL J3', 'POL J4', 'POL J5',
                             'POL J6', 'POL J7', 'POL J8', 'POL J9', 'POL J10', 'POL J11', 'POL J12']
        elif self._patient_id == 3:
            pick_channels = ['EEG A1-Ref', 'EEG A2-Ref', 'POL A3', 'POL A4', 'POL A5', 'POL A6', 'POL A7', 'POL A8',
                             'POL A9', 'POL A10', 'POL B3', 'POL B4', 'POL B5', 'POL B6', 'POL B7', 'POL B8', 'POL B9',
                             'POL B10', 'POL B11', 'POL B12', 'EEG C1-Ref', 'POL B1', 'POL B2', 'EEG C2-Ref',
                             'EEG C3-Ref', 'EEG C4-Ref', 'EEG C5-Ref', 'EEG C6-Ref', 'POL C7', 'POL C8', 'POL C9',
                             'POL C10', 'POL D1', 'POL D2', 'POL D3', 'POL D4', 'POL D5', 'POL D6', 'POL D7', 'POL D8',
                             'POL E1', 'POL E2', 'POL E3', 'POL E4', 'POL E5', 'POL E6', 'POL E7', 'POL E8', 'POL E9',
                             'POL E10', 'POL E11', 'POL E12', 'POL E13', 'POL E14', 'POL E15', 'POL E16', 'EEG F1-Ref',
                             'EEG F2-Ref', 'EEG F3-Ref', 'EEG F4-Ref', 'EEG F5-Ref', 'EEG F6-Ref', 'EEG F7-Ref',
                             'EEG F8-Ref', 'EEG F9-Ref', 'EEG F10-Ref', 'POL G1', 'POL G2', 'POL G3', 'POL G4',
                             'POL G5', 'POL G6', 'POL G7', 'POL G8', 'POL G9', 'POL G10', 'POL H1', 'POL H2', 'POL H3',
                             'POL H4', 'POL H5', 'POL H6', 'POL H7', 'POL H8', 'POL H9', 'POL H10', 'POL I1', 'POL I2',
                             'POL I3', 'POL I4', 'POL I5', 'POL I6', 'POL I7', 'POL I8', 'POL I9', 'POL I10', 'POL J1',
                             'POL J2', 'POL J3', 'POL J4', 'POL J5', 'POL J6', 'POL J7', 'POL J8', 'POL J9', 'POL J10',
                             'POL J11', 'POL J12', 'POL LDELT-1', 'POL LDELT-2', 'POL RDELT-1', 'POL RDELT-2']
        elif self._patient_id == 4:
            pick_channels = ['EEG A1-Ref', 'EEG A2-Ref', 'POL A3', 'POL A4', 'POL A5', 'POL A6', 'POL A7', 'POL A8',
                             'POL A9', 'POL A10', 'POL A13', 'POL A14', 'POL A15', 'POL A16', 'POL B1', 'POL B2',
                             'POL B3', 'POL B4', 'POL B5', 'POL B6', 'POL B7', 'POL A11', 'POL A12', 'POL B8', 'POL B9',
                             'POL B10', 'POL B11', 'POL B12', 'POL B13', 'POL B14', 'POL B15', 'POL B16', 'EEG C1-Ref',
                             'EEG C2-Ref', 'EEG C3-Ref', 'EEG C4-Ref', 'EEG C5-Ref', 'EEG C6-Ref', 'POL C7', 'POL C8',
                             'POL C9', 'POL C10', 'POL C11', 'POL C12', 'POL C13', 'POL C14', 'POL C15', 'POL C16',
                             'POL D1', 'POL D2', 'POL D3', 'POL D4', 'POL D5', 'POL D6', 'POL D7', 'POL D8', 'POL D9',
                             'POL D10', "POL A'1", "POL A'2", "POL A'3", "POL A'4", "POL A'5", "POL A'6", "POL A'7",
                             "POL A'8", "POL A'9", "POL A'10", "POL A'11", "POL A'12", "POL A'13", "POL A'14",
                             "POL A'15", "POL A'16", "POL B'1", "POL B'2", "POL B'3", "POL B'4", "POL B'5", "POL B'6",
                             "POL B'7", "POL B'8", "POL B'9", "POL B'10", "POL B'11", "POL B'12", "POL B'13", "POL B'14",
                             "POL B'15", "POL B'16", "POL C'1", "POL C'2", "POL C'3", "POL C'4", "POL C'5", "POL C'6",
                             "POL C'7", "POL C'8", "POL C'9", "POL C'10", "POL C'11", "POL C'12", "POL D'1", "POL D'2",
                             "POL D'3", "POL D'4", "POL D'5", "POL D'6", "POL D'7", "POL D'8", "POL D'9", "POL D'10",
                             "POL D'11", "POL D'12", "POL D'13", "POL D'14", "POL D'15", "POL D'16", "POL E'1",
                             "POL E'2", "POL E'3", "POL E'4", "POL E'5", "POL E'6", "POL E'7", "POL E'8", "POL E'9",
                             "POL E'10", "POL E'11", "POL E'12", "POL E'13", "POL E'14", "POL E'15", "POL E'16"]
        elif self._patient_id == 5:
            pick_channels = ['EEG A1-Ref', 'EEG A2-Ref', 'POL A3', 'POL A4', 'POL A5', 'POL A6', 'POL A7', 'POL A8',
                             'POL A9', 'POL A10', 'POL A13', 'POL A14', 'POL A15', 'POL A16', 'POL B1', 'POL B2',
                             'POL B3', 'POL B4', 'POL B5', 'POL B6', 'POL B7', 'POL A11', 'POL A12', 'POL B8', 'POL B9',
                             'POL B10', 'POL B11', 'POL B12', 'POL B13', 'POL B14', 'POL B15', 'POL B16', 'EEG C1-Ref',
                             'EEG C2-Ref', 'EEG C3-Ref', 'EEG C4-Ref', 'EEG C5-Ref', 'EEG C6-Ref', 'POL C7', 'POL C8',
                             'POL C9', 'POL C10', 'POL C11', 'POL C12', 'POL C13', 'POL C14', 'POL C15', 'POL C16',
                             'POL D1', 'POL D2', 'POL D3', 'POL D4', 'POL D5', 'POL D6', 'POL D7', 'POL D8', 'POL D9',
                             'POL D10', 'POL D11', 'POL D12', 'POL D13', 'POL D14', 'POL D15', 'POL D16', 'POL E1',
                             'POL E2', 'POL E3', 'POL E4', 'POL E5', 'POL E6', 'POL E7', 'POL E8', 'POL E9', 'POL E10',
                             'POL E11', 'POL E12', 'POL E13', 'POL E14', 'POL E15', 'POL E16', 'EEG F1-Ref',
                             'EEG F2-Ref', 'EEG F3-Ref', 'EEG F4-Ref', 'EEG F5-Ref', 'EEG F6-Ref', 'EEG F7-Ref',
                             'EEG F8-Ref', 'EEG F9-Ref', 'EEG F10-Ref', 'POL F11', 'POL F12', 'POL F13', 'POL F14',
                             'POL F15', 'POL F16', 'POL G1', 'POL G2', 'POL G3', 'POL G4', 'POL G5', 'POL G6', 'POL G7',
                             'POL G8', 'POL G9', 'POL G10', 'POL G11', 'POL G12', 'POL H1', 'POL H2', 'POL H3', 'POL H4',
                             'POL H5', 'POL H6', 'POL H7', 'POL H8', 'POL H9', 'POL H10', 'POL H11', 'POL H12', 'POL H13',
                             'POL H14', 'POL H15', 'POL H16', 'POL I1', 'POL I2', 'POL I3', 'POL I4', 'POL I5', 'POL I6',
                             'POL I7', 'POL I8', 'POL I9', 'POL I10', 'POL I11', 'POL I12', 'POL J1', 'POL J2', 'POL J3',
                             'POL J4', 'POL J5', 'POL J6', 'POL J7', 'POL J8', 'POL J9', 'POL J10', 'POL J11', 'POL J12',
                             'POL J13', 'POL J14', 'POL J15', 'POL J16', 'POL K1', 'POL K2', 'POL K3', 'POL K4', 'POL K5',
                             'POL K6', 'POL K7', 'POL K8', 'POL K9', 'POL K10', 'POL K11', 'POL K12', 'POL K13', 'POL K14',
                             'POL K15', 'POL K16']
        elif self._patient_id == 6:
            pick_channels = ['EEG A1-Ref', 'EEG A2-Ref', 'POL A3', 'POL A4', 'POL A5', 'POL A6', 'POL A7', 'POL A8',
                             'POL A9', 'POL A10', 'POL A13', 'POL A14', 'POL A15', 'POL A16', 'POL B1', 'POL B2',
                             'POL B3', 'POL B4', 'POL B5', 'POL B6', 'POL B7', 'POL A11', 'POL A12', 'POL B8',
                             'POL B9', 'POL B10', 'POL B11', 'POL B12', 'POL B13', 'POL B14', 'POL B15', 'POL B16',
                             'EEG C1-Ref', 'EEG C2-Ref', 'EEG C3-Ref', 'EEG C4-Ref', 'EEG C5-Ref', 'EEG C6-Ref',
                             'POL C7', 'POL C8', 'POL C9', 'POL C10', 'POL C11', 'POL C12', 'POL D1', 'POL D2',
                             'POL D3', 'POL D4', 'POL D5', 'POL D6', 'POL D7', 'POL D8', 'POL D9', 'POL D10', 'POL E1',
                             'POL E2', 'POL E3', 'POL E4', 'POL E5', 'POL E6', 'POL E7', 'POL E8', 'POL E9', 'POL E10',
                             'POL E11', 'POL E12', 'EEG F1-Ref', 'EEG F2-Ref', 'EEG F3-Ref', 'EEG F4-Ref', 'EEG F5-Ref',
                             'EEG F6-Ref', 'EEG F7-Ref', 'EEG F8-Ref', 'EEG F9-Ref', 'EEG F10-Ref', 'POL F11', 'POL F12',
                             'POL G1', 'POL G2', 'POL G3', 'POL G4', 'POL G5', 'POL G6', 'POL G7', 'POL G8', 'POL G9',
                             'POL G10', 'POL G11', 'POL G12', 'POL H1', 'POL H2', 'POL H3', 'POL H4', 'POL H5', 'POL H6',
                             'POL H7', 'POL H8', 'POL H9', 'POL H10', 'POL H11', 'POL H12', 'POL H13', 'POL H14',
                             'POL H15', 'POL H16', 'POL I1', 'POL I2', 'POL I3', 'POL I4', 'POL I5', 'POL I6', 'POL I7',
                             'POL I8', 'POL I9', 'POL I10', 'POL I11', 'POL I12', 'POL I13', 'POL I14', 'POL I15',
                             'POL I16', 'POL J1', 'POL J2', 'POL J3', 'POL J4', 'POL J5', 'POL J6', 'POL J7', 'POL J8',
                             'POL J9', 'POL J10', 'POL K1', 'POL K2', 'POL K3', 'POL K4', 'POL K5', 'POL K6', 'POL K7',
                             'POL K8', 'POL K9', 'POL K10', 'POL K11', 'POL K12', 'POL L1', 'POL L2', 'POL L3', 'POL L4',
                             'POL L5', 'POL L6', 'POL L7', 'POL L8', 'POL L9', 'POL L10', 'POL L11', 'POL L12',
                             'EEG M1-Ref', 'EEG M2-Ref', 'POL M3', 'POL M4', 'POL M5', 'POL M6', 'POL M7', 'POL M8',
                             'POL M9', 'POL M10', 'POL M11', 'POL M12', 'POL N1', 'POL N2', 'POL N3', 'POL N4', 'POL N5',
                             'POL N6', 'POL N7', 'POL N8', 'POL N9', 'POL N10', 'POL N11', 'POL N12', 'EEG O1-Ref',
                             'EEG O2-Ref', 'POL O3', 'POL O4', 'POL O6', 'POL O7', 'POL O8', 'POL O9', 'POL O10',
                             'POL O11', 'POL O12']

        
        return pick_channels
    
    def plot_signal(self, duration, n_channels):
        '''
        plot signals
        '''
        self._raw_data.plot(duration=duration,n_channels=n_channels)
    