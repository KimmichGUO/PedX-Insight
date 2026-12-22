import cv2
import numpy as np


def apply_mask(image, seg_img, mode = 'day', color = (244, 35, 232), alpha=0.5):
    img = image.copy()
    
    mask = np.where(seg_img==1, seg_img, 0).astype('uint8') #sidewalk
    canvas = np.zeros((mask.shape[0], mask.shape[1], 3), np.uint8)

    # preprocessing
    kernel = np.ones((3,3), np.uint8)
    mask = cv2.dilate(mask, kernel, iterations=2)
    mask = cv2.erode(mask, kernel, iterations=3)

    contours, _ = cv2.findContours(mask.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    cnts = sorted(contours, key = cv2.contourArea, reverse=True)

    if len(cnts) > 2:
        if mode == 'day':
            for i in range(2):
                cv2.drawContours(canvas, cnts, i, (0, 255, 0), -1, cv2.LINE_AA)
        else:
            cv2.drawContours(canvas, cnts, 0, (0,255,0), -1, cv2.LINE_AA)
    else:
        cv2.drawContours(canvas, cnts, -1, (0,255,0), -1, cv2.LINE_AA)

    new_mask = (canvas == np.array([0, 255, 0]))[...,1].astype('uint8')
    new_mask = cv2.resize(new_mask, (img.shape[1], img.shape[0]))
    mask = (new_mask > 0).astype('uint8') 

    masked_img = np.where(mask[..., None], color, img).astype(np.uint8)
    return masked_img
