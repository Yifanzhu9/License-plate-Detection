import os
from pathlib import Path

import cv2
import numpy as np
import torch

import ocr_config

ROOT = Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ.get('CCPD_ROOT', ROOT / 'data' / 'CCPD2020' / 'ccpd_green'))


def Get_Train_DataSet():
    """读取 CCPD 绿色车牌训练集裁剪图，返回 OCR 训练样本列表。"""
    path = DATA_ROOT / 'lpr_train'
    if not path.is_dir():
        raise FileNotFoundError(
            f'未找到车牌裁剪数据集: {path}\n'
            '请先运行 pre.py 生成，或设置环境变量 CCPD_ROOT 指向数据集目录。'
        )

    dataset = []
    for filename in os.listdir(path):
        file_path = path / filename
        plate = cv2.imdecode(np.fromfile(str(file_path), dtype=np.uint8), -1)
        if plate is None:
            continue

        plate = cv2.cvtColor(plate, cv2.COLOR_RGB2BGR)
        plate = cv2.resize(plate, (144, 48))
        image = torch.from_numpy(plate).permute(2, 0, 1) / 255

        label = filename.split('.')[0]
        target = [ocr_config.class_name.index(i) for i in label]

        target_length = torch.tensor(len(target)).long()
        target = torch.tensor(target).reshape(-1).long()

        padded_target = torch.full(size=(15,), fill_value=0, dtype=torch.long)
        padded_target[:len(target)] = target

        dataset.append((image, padded_target, target_length))
    return dataset
