'''
基于模板匹配的方法获取到 大图中 缺口位置的对应坐标px
需要：原图（大图），缺口（小图），返回的缺口起始坐标y

该方法主要是利用请求返回的缺口图片和原图中进行相似度的模板匹配，提供两种方法来完成①run：对原图和缺口图都进行canny边缘检测，然后对检测后的边缘图
进行模板匹配；②run2：对原图和缺口图直接进行阈值过滤二值化，因为原图中缺口位置的颜色都比较连续，所以可以较好的过滤出缺口位置，进行匹配。

自己测试的效果是run2好一些。因为验证码数量有限，可能结论不准确，大家可以再自行测试下。

请求滑块的json例子信息如下：其中initx，inity表示用户滑动缺口时的初始位置
cdnPic1: "/hycdn?index=1&image=936943957294983168"
cdnPic2: "/hycdn?index=2&image=936943957294983168"
initx: "68"
inity: "67"
ret: "0"
sess: ""
'''

import cv2

from utils import alpha2white, show_img, get_roi, match_template_and_draw


def run(bing_img_path, small_img_path):
    '''
    模板匹配canny边缘检测后的两个图片---匹配线条
    :param bing_img_path:
    :param small_img_path:
    :return:
    '''
    big_img = cv2.imread(bing_img_path)
    roi_img_gray, roi_img_rbg = get_roi(big_img, init_y)
    big_canny = cv2.Canny(roi_img_gray, 25, 75)
    show_img(big_canny)

    small_img = cv2.imread(small_img_path, -1)
    small_img = cv2.cvtColor(alpha2white(small_img), cv2.COLOR_BGR2GRAY)
    height, width = small_img.shape
    small_canny = cv2.Canny(small_img, 25, 75)
    show_img(small_canny)

    match_template_and_draw(big_canny, small_canny, roi_img_rbg, width, height)


def run2(bing_img_path, small_img_path):
    '''
    模板匹配二值化后的两个图片---匹配图案
    :param bing_img_path:
    :param small_img_path:
    :return:
    '''
    big_img = cv2.imread(bing_img_path)
    roi_img_gray, roi_img_rbg = get_roi(big_img, init_y)
    threshold1 = cv2.adaptiveThreshold(src=roi_img_gray, maxValue=255, adaptiveMethod=cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                      thresholdType=cv2.THRESH_BINARY_INV, blockSize=115, C=1)

    small_img = cv2.imread(small_img_path, -1)
    small_img = cv2.cvtColor(alpha2white(small_img), cv2.COLOR_BGR2GRAY)
    height, width = small_img.shape
    ret, threshold = cv2.threshold(src=small_img, thresh=1, maxval=255, type=cv2.THRESH_BINARY)

    match_template_and_draw(threshold1, threshold, roi_img_rbg, width, height)

if __name__ == '__main__':
    # 验证码图片的宽度
    captcha_width = 680
    # 缺口（小图）起始的坐标 y，请求验证码时返回的json文件中可以获取到
    # 以下为测试文件中的10个缺口起始 y 坐标
    init_y = 30
    run2('./10.jpg', '10_1.png')
