import warnings, os
warnings.filterwarnings('ignore')
from ultralytics import YOLO

if __name__ == '__main__':

    model = YOLO('./ultralytics/cfg/models/11s/yolo11s-HWD+SPPF_AFGCAttention+C2PSA_DYT.yaml')

    model.train(
        data='./data/SSDD/SSDD.yaml',
        # data='/home/wwj/file/ultralytics-yolo11-main/data/RSOD/RSOD.yaml',
        cache=False,
        imgsz=640,
        epochs=300,
        batch=16,
        amp=False,
        project='runs/train',
        # name='11s_RSOD_epoch300_1_HWD+SPPF_AFGCAttention+C2PSA_groupnorm'
        name = '11s_SSDD_epoch300_1_HWD+C2PSA_DyT_SPPF'
        # name = '11s_SSDD_epoch300_1_A+B+C_init_alpha=1.2'


    )
