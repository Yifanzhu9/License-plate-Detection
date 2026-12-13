import cv2

from ocr_explorer import Explorer


class ReadPlate:
    """
    读取车牌号。

    传入检测到的车牌子图，返回：
        [[车牌号, 检测框], ……]
    """

    def __init__(self):
        self.ocr_exp = Explorer()

    def __call__(self, image, points):
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        image = cv2.resize(image, (144, 48))
        lp = self.ocr_exp(image)
        return [[lp, points]]
