"""Remove only sustained near-white canvas borders around the provided initial RGB."""
import numpy as np

def initial_camera_view(image):
    image=image.convert('RGB');a=np.asarray(image);nonwhite=a.min(2)<245
    yy=np.flatnonzero(nonwhite.mean(1)>.01);xx=np.flatnonzero(nonwhite.mean(0)>.01)
    if len(xx)==0 or len(yy)==0:return image,(0,0,image.width,image.height)
    left,top,right,bottom=int(xx[0]),int(yy[0]),int(xx[-1])+1,int(yy[-1])+1
    # A few bright edge pixels are ordinary JPEG content, not a canvas border.
    if left<4:left=0
    if top<4:top=0
    if image.width-right<4:right=image.width
    if image.height-bottom<4:bottom=image.height
    if right-left<image.width*.5 or bottom-top<image.height*.5:return image,(0,0,image.width,image.height)
    box=(left,top,right,bottom)
    return image.crop(box),box
