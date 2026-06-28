'''
基于轮廓提取的方法获取到 大图中 缺口位置的对应坐标px
需要：原图（大图），返回的缺口起始坐标y

该方法利用了大图中滑块缺口部分为一圈白色的特点，对大图进行了二值化，过滤了其中所有不为白色的区域轮廓，极大程度上减少了轮廓的数量，
可以较为快且准确的获取滑块缺口位置。

请求滑块的json例子信息如下：其中initx，inity表示用户滑动缺口时的初始位置
cdnPic1: "/hycdn?index=1&image=936943957294983168"
cdnPic2: "/hycdn?index=2&image=936943957294983168"
initx: "68"
inity: "67"
ret: "0"
sess: ""
'''

import cv2

from utils import get_roi, preprocess_roi, find_contours as _find_contours, get_px


def find_contours(proi_img, roi_img_rbg):
    '''
    对检测到的轮廓进行筛选，筛选出面积大小和滑块缺口吻合的轮廓进行绘制标记，并返回其起始坐标px
    :param proi_img:
    :param roi_img_rbg:
    :return:
    '''
    return _find_contours(
        proi_img, roi_img_rbg,
        area_range=(5000, 9000), rect_area_range=(7000, 10000)
    )

def run(img_path):
    img = cv2.imread(img_path)
    roi_img_gray, roi_img_rbg = get_roi(img, init_y_list[i])
    # show_img(roi_img_gray)
    canny_img = preprocess_roi(roi_img_gray)
    px_list = find_contours(canny_img, roi_img_rbg)
    px = get_px(px_list, captcha_width)
    return px

if __name__ == '__main__':
    # 验证码图片的宽度
    captcha_width = 680
    # 缺口（小图）起始的坐标 y，请求验证码时返回的json文件中可以获取到
    # 以下为测试文件中的7个缺口起始 y 坐标
    init_y_list = [30, 86, 82, 158, 32, 30, 50, 56, 106, 30]
    for i in range(10):
        run('{}.jpg'.format(i + 1))

'''
answer:
513
475
499
518
490
510
498
'''
