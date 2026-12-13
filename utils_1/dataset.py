from torch.utils.data import Dataset

from fake_chs_lp.random_plate import Draw
import cv2
import numpy
from utils_1 import enhance
import torch
import ocr_config


class OcrDataSet(Dataset):
    """在线生成仿真车牌，用于 OCR 模型训练。"""

    def __init__(self):
        super(OcrDataSet, self).__init__()
        self.dataset = [1] * 100000
        self.draw = Draw()
        self.smudge = enhance.Smudge()

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, item):
        plate, label = self.draw()
        target = [ocr_config.class_name.index(i) for i in label]
        plate = cv2.cvtColor(plate, cv2.COLOR_RGB2BGR)

        plate = self.data_to_enhance(plate)

        image = torch.from_numpy(plate).permute(2, 0, 1) / 255
        target_length = torch.tensor(len(target)).long()
        target = torch.tensor(target).reshape(-1).long()
        padded_target = torch.full(size=(15,), fill_value=0, dtype=torch.long)
        padded_target[:len(target)] = target
        return image, padded_target, target_length

    def data_to_enhance(self, plate):
        """随机污损、模糊、噪声与透视增广。"""
        plate = self.smudge(plate)
        plate = enhance.gauss_blur(plate)
        plate = enhance.gauss_noise(plate)
        plate, pts = enhance.augment_sample(plate)
        plate = enhance.reconstruct_plates(plate, [numpy.array(pts).reshape((2, 4))])[0]
        return plate


if __name__ == '__main__':
    data_set = OcrDataSet()
    for i in range(1000):
        data_set[1]
