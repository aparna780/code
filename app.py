from __future__ import division, print_function
import os
import datetime
import numpy as np
import argparse
import time
import cv2
from PIL import Image
import pytesseract
from yolo_license_detection import *
pytesseract.pytesseract.tesseract_cmd = r"C:\Users\nlvvg\AppData\Local\Programs\Tesseract-OCR\tesseract.exe"

import tensorflow as tf

from tensorflow.keras.preprocessing import image
from keras.preprocessing.image import ImageDataGenerator
from keras.models import Sequential, Model

# Flask utils
from flask import Flask, request, render_template
from werkzeug.utils import secure_filename

# Define a flask app
app = Flask(__name__)

##model_path = "./model.h5"
##loaded_model = tf.keras.models.load_model(model_path)
#model._make_predict_function()

print('Model loaded. Check http://127.0.0.1:5000/')

@app.route('/', methods=['GET'])
def index():
    # Main page
    return render_template('index.html')


@app.route('/predict', methods=['GET', 'POST'])
def upload():
    if request.method == 'POST':
        # Get the file from post request
        f = request.files['file']

        # Save the file to ./uploads
        basepath = os.path.dirname(__file__)
        file_path = os.path.join(
            basepath, 'uploads', secure_filename(f.filename))
        f.save(file_path)

        ap = argparse.ArgumentParser()

        ap.add_argument("-i", "--image",default='images/car2.jpg', #required=True to make it mandatory
            help="path to input image")
        ap.add_argument("-y", "--yolo", default='yolo-coco',
            help="base path to YOLO directory")
        ap.add_argument("-c", "--confidence", type=float, default=0.5,
            help="minimum probability to filter weak detections")
        ap.add_argument("-t", "--threshold", type=float, default=0.3,
            help="threshold when applyong non-maxima suppression")
        args = vars(ap.parse_args())

        yolo_license(args)
        print(yolo_license(args))
        message = yolo_license(args)
        return message

    return None


if __name__ == '__main__':
    app.run(debug=True)

