import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO

# BILIBILI UP 魔傀面具
# 推理参数官方详解链接：https://docs.ultralytics.com/modes/predict/#inference-sources:~:text=of%20Results%20objects-,Inference%20Arguments,-model.predict()
# 预测框粗细和颜色修改问题可看<新手推荐学习视频.md>下方的<YOLOV8源码常见疑问解答小课堂>第六点

if __name__ == '__main__':
    model = YOLO('/home/wwj/file/ultralytics-yolo11-main/runs/train/11s_SSDD_epoch300_1/weights/best.pt') # select your model.pt path
    # model = YOLO('/home/wwj/file/ultralytics-yolo11-main/runs/train/11s_SSDD_epoch300_1_HWD+SPPF_AFGCAttention+C2PSA_DYT/weights/best.pt')
    model.predict(source='/home/wwj/file/ultralytics-yolo11-main/data/SSDD/images/val',
                  imgsz=640,
                  project='runs/detect',
                  # name='SSDD_baseline',
                  name='SSDD_A+B+C',
                  save=True,
                  # conf=0.2,
                  # iou=0.7,
                  # agnostic_nms=True,
                  # visualize=True, # visualize model features maps
                  # line_width=2, # line width of the bounding boxes
                  # show_conf=False, # do not show prediction confidence
                  # show_labels=False, # do not show prediction labels
                  save_txt=True, # save results as .txt file
                  save_crop=True, # save cropped images with results
                )