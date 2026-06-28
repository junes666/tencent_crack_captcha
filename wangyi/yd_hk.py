'''
基于模板匹配的方法获取到 大图中 缺口位置的对应坐标px
需要：原图（大图），缺口（小图）

该方法主要是利用请求返回的缺口图片和原图中进行相似度的模板匹配，对原图和缺口图都进行canny边缘检测，然后对检测后的边缘图进行模板匹配。
为了降低模板匹配的错误率，利用小图中的滑块颜色变化，计算出了滑块对应的起始y坐标，然后在大图中提取出了相应的roi区域，缩小决策空间。

易盾相对腾讯滑块麻烦一点，滑块图片背景的干扰项也更多，有多个缺口位置，因此过滤y坐标还是比较重要的。其次易盾背景图的线条、颜色也比较复杂，
计算轮廓面积，提取轮廓的方法都不是很好直接套用。

当然以上麻烦对于深度学习模型都可以很简单解决。
'''

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np

from utils import show_img, alpha2white, match_template_and_draw


def find_part_about_hk(img, safe_space=5):
    '''
    找到缺口在原图上对应的 y坐标 的取值范围
    :param img: 处理过透明度后的缺口图
    :return:
    '''
    # h158 * w60
    gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    part_of_index = np.where(gray_img.sum(axis=1) > 0)
    # print(part_of_index)
    min_part = list(part_of_index)[0][0]
    max_part = list(part_of_index)[0][-1]
    # print(min_part, max_part)

    hk_img = img[min_part-safe_space:max_part+safe_space, :]
    # show_img(hk_img)

    return min_part, max_part, hk_img

def get_roi(img, init_min_y, init_max_y, safe_space=5):
    '''
    从原始的大图中截取出 可能存在小图的区域
    :param img: 原始大图
    :param init_min_y: 缺口区域最小y坐标
    :param init_max_y: 缺口区域最大y坐标
    :param safe_space: 安全边距
    '''
    roi_img_rbg = img[init_min_y-safe_space+2:init_max_y+safe_space+2, :]
    # show_img(roi_img_rbg)
    roi_img_gray = cv2.cvtColor(roi_img_rbg, cv2.COLOR_BGR2GRAY)
    return roi_img_gray, roi_img_rbg


def run(img_path):
    small_img = cv2.imread('./{}.png'.format(img_path), -1)
    small_img = alpha2white(small_img)
    # show_img(small_img)
    min_part, max_part, hk_img = find_part_about_hk(small_img)
    h, w, c = hk_img.shape

    big_img = cv2.imread('./{}.jpg'.format(img_path))
    roi_img_gray, roi_img_rbg = get_roi(big_img, min_part, max_part)

    roi_img_canny = cv2.Canny(roi_img_gray, 300, 300)
    hk_img_canny = cv2.Canny(cv2.cvtColor(hk_img, cv2.COLOR_BGR2GRAY), 400, 400)

    cv2.imshow('1', roi_img_canny)
    cv2.imshow('2', hk_img_canny)

    match_template_and_draw(roi_img_canny, hk_img_canny, roi_img_rbg, w, h)


if __name__ == '__main__':
    for i in range(11):
        run(i+1)
