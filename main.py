import cv2 as cv


cascade = 'Src/cars.xml'
Video = input('Enter video path: ')

car_vid = cv.VideoCapture(Video)
car_cascade = cv.CascadeClassifier(cascade)

while True:
    ret, frame = car_vid.read()
    gray_frame = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    cars = car_cascade.detectMultiScale(gray_frame, 1.1, 1)
    for (x, y, w, h) in cars:
        cv.rectangle(frame, (x,y), (x+w, y+h), (0, 0, 255), 4)
    cv.imshow('Cars', frame)
    if cv.waitKey(1) == 27:
        break

car_vid.release()
cv.destroyAllWindows()
