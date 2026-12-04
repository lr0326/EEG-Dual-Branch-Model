"""EEG utility functions for data management and configuration.

Provides helper functions for:
- Patient list management (CHB-MIT and HUANHU datasets)
- Data path configuration
- Channel selection and mapping
- Directory creation utilities
"""


def GetPatientList(dataset):
    """
    Get Patient Name List
    """
    patient_list=[]
    if dataset=="HH":
        patient_list = {str(i): f"hh{i:02d}" for i in range(1, 7)}
    elif dataset=="CHB":
        patient_list={'1' : 'chb01', 
                      '2' : 'chb02',
                      '3' : 'chb03',
                      '5' : 'chb05',
                      '6' : 'chb06',
                      '7' : 'chb07',
                      '8' : 'chb08',
                      '9' : 'chb09',
                      '10': 'chb10',
                      '11': 'chb11',
                      '13': 'chb13',
                      '14': 'chb14',
                      '16': 'chb16',
                      '17': 'chb17',
                      '18': 'chb18',
                      '20': 'chb20',
                      '21': 'chb21',
                      '22': 'chb22',
                      '23': 'chb23'}
    else:
        print("\nplease input correct dataset name\n")
        exit()
    return patient_list

def GetSeizureList(dataset):
    """
    Get Seizure List
    """
    seizure_list=[]
    if dataset=="HH":
        seizure_list={'1': [0,1,2,3,4,5],
                      '2': [0,1,2,3,4,5,6],
                      '3': [0,1,2,3],
                      '4': [0,1,2],
                      '5': [0,1,2],
                      '6': [0,1,2],
                      }
    elif dataset=="CHB":
        seizure_list={'1' : [0,1,2,3,4,5,6], 
    		          '2' : [0,1,2],
    		          '3' : [0,1,2,3,4,5],
    		          '5' : [0,1,2,3,4],
    		          '6' : [0,1,2,3,4,5,6],
    		          '7' : [0,1,2],
    		          '8' : [0,1,2,3,4],
    		          '9' : [0,1,2,3],
                      '10': [0,1,2,3,4,5],
    		          '11': [0,1,2],
    		          '13': [0,1,2,3,4],
    				  '14': [0,1,2,3,4,5],
                      '16': [0,1,2,3,4,5,6,7,8],
    				  '17': [0,1,2],
    				  '18': [0,1,2,3,4,5],
    				  '20': [0,1,2,3,4,5,6,7],
    		          '21': [0,1,2,3],
    		          '22': [0,1,2],
    				  '23': [0,1,2,3,4,5,6],}
    else:
        print("\nplease input correct dataset name\n")
        exit()
    return seizure_list

def GetDataPath(dataset):
    from pathlib import Path
    name = {"CHB": "CHB-MIT", "HH": "HUANHU"}[dataset]
    return str(Path(__file__).resolve().parents[1] / "data" / name)


def GetDataType(dataset):
    """
    Get Data Type
    """
    data_type=""
    if dataset=="HH":
        data_type="SEEG"
    elif dataset=="CHB":
        data_type="EEG"
    else:
        print("\nplease input correct dataset name\n")
        exit()
    return data_type

def GetInputChannel(dataset, patient_id, ch_num):
    '''
    Get Model Input Channel Number for each patient
    '''
    if dataset=="HH":#ANT
        if ch_num==0:
            ch_num_list={'1' : 82,
                         '2' : 102,
                         '3' : 112,
                         '4' : 134,
                         '5' : 168,
                         '6' : 191}
            return ch_num_list[str(patient_id)]
    elif dataset=="CHB":
        if ch_num!=18:
            print("\nplease input correct channel number for CHB name\n")
            return
        ch_num=18
    else:
        print("\nplease input correct dataset name\n")
        return
    return ch_num

def GetBatchsize(dataset, patient_id):
    '''
    Get Batchsize for each patient
    '''
    batchsize=256
    if dataset=="HH":#ANT
        batchsize = 8
    elif dataset=="CHB":
        batchsize = 200 if patient_id == 20 or patient_id ==21 else 256
    else:
        print("\nplease input correct dataset name\n")
        exit()
    return batchsize

from model.TA_STS_ConvNet.TA_STS_ConvNet import TA_STS_ConvNet
from model.Dual_Branch_Net import Dual_Branch_Net
from model.Three_tower_transformer import ThreeTowerTransformerWrapper
from model.LMA_EEGNet import LMA_EEGNet
from model.STS_HGCN_AL.STS_HGCN import STS_HGCN
from EEG_eval.prediction_protocol import canonical_model_name


def transformer_stft_dimensions(dataset):
    stft = getattr(dataset, "x_stft", None)
    if stft is None or not (stft.ndim == 4 or (stft.ndim == 5 and stft.shape[1] == 1)):
        raise ValueError("Three_tower_transformer requires offline STFT shaped [N,C,F,T] or [N,1,C,F,T]")
    return {"stft_num_freqs": stft.shape[-2], "stft_num_steps": stft.shape[-1]}


def GetModel(input_channel, device_number, model_name, dataset_name, position_embedding,
             dual_branch_base_channels=None, *, stft_num_freqs=59, stft_num_steps=114):
    model_name = canonical_model_name(model_name)
    if model_name == "Dual_Branch_Net_V8":
        width = 16 if dual_branch_base_channels is None else dual_branch_base_channels
        return Dual_Branch_Net(input_channel, base_channels=width)
    if model_name == "Three_tower_transformer":
        return ThreeTowerTransformerWrapper(num_channels=input_channel, num_freqs=stft_num_freqs,
                                            num_steps=stft_num_steps, num_classes=2)
    if model_name == "STS_HGCN":
        return STS_HGCN(dim=64, chan_num=input_channel, reduction_ratio=128, si=256)
    if model_name == "TA_STS_ConvNet":
        return TA_STS_ConvNet(96, input_channel, 6, device_number, position_embedding)
    if model_name == "LMA_EEGNet":
        return LMA_EEGNet(input_channel)
    raise ValueError(f"Unknown model: {model_name}")


from model.TA_STS_ConvNet.seizureNetLoss import CE_Loss, FocalLoss, BCE_Loss
def GetLoss(loss):
    if loss == "CE":
        Loss = CE_Loss()
    elif loss == "FL":
        Loss = FocalLoss()
    elif loss == "BCE":
        Loss = BCE_Loss()
    else:
        print("Loss {} does not exist".format(loss))
        exit()
    return Loss

def mkdir(path):
    import os
    path=path.strip()
    path=path.rstrip("\\")
    isExists=os.path.exists(path)
    if not isExists:
        os.makedirs(path) 
        print(path+' create successfully')
        return True
    else:
        print(path+' path already exist')
        return False
 
