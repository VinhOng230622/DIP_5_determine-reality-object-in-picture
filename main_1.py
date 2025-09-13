import numpy as np
import cv2

img_1 = cv2.imread('meow.jpg')
meow_cascade = cv2.CascadeClassifier('haarcascade_frontalcatface.xml')

meow_image = cv2.cvtColor(img_1, cv2.COLOR_BGR2GRAY)
meow = meow_cascade.detectMultiScale(meow_image)

for (x,y,w,h) in meow:
    img = cv2.rectangle(img_1, (x,y), (x+w,y+h), (255,0,0), 2)
    cv2.putText(img, 'meow meow',(x,y), cv2.FONT_HERSHEY_SIMPLEX, 2, (255,255,255))

cv2.imshow('meow', img_1)
cv2.waitKey(0)
cv2.destroyAllWindows()