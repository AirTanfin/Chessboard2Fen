# -*- coding: utf-8 -*-

import os

from flask import abort
from flask import Flask
from flask import render_template
from flask import request
import numpy as np
import PIL
import tensorflow as tf

from util import crop_image
from util import make_fen

from params import PROJECT_DIR
from params import TEMPLATE_DIR
from params import STATIC_DIR
from params import STATIC_URL_PATH
from params import MODEL_FILENAME
from params import INDEX_TEMPLATE_1
from params import INDEX_TEMPLATE_2
from params import TO_MOVE_POST_NAME
from params import IMAGE_POST_NAME
from params import RAW_IMG_SIZE
from params import CLASS_NAMES


###################################################################################################
# Création de l'app
###################################################################################################
app = Flask(
    __name__,
    template_folder=os.path.join(PROJECT_DIR, TEMPLATE_DIR),
    static_folder=os.path.join(PROJECT_DIR, STATIC_DIR),
    static_url_path=STATIC_URL_PATH
)


###################################################################################################
# Chargement du modèle
###################################################################################################
MODEL = tf.keras.models.load_model(filepath=os.path.join(PROJECT_DIR, MODEL_FILENAME))


###################################################################################################
# Fonctions Flask
###################################################################################################
@app.route("/")
def index():
    """
    :return:
    """
    return render_template(template_name_or_list=INDEX_TEMPLATE_1)


@app.route("/", methods=["POST"])
def post():
    """
    :return:
    """
    if request.method == "POST":
        to_move = request.form[TO_MOVE_POST_NAME]
        file = request.files[IMAGE_POST_NAME]

        img = PIL.Image.open(file)
        img = img.resize(size=(RAW_IMG_SIZE, RAW_IMG_SIZE))
        img = img.convert(mode="L")

        imgs = crop_image(img=img)

        preds = []

        for row in imgs:
            row_preds = []

            for new_img in row:
                x = np.array(object=new_img)
                x = np.array(object=[x])

                y_hat = MODEL.predict(
                    x=x,
                    batch_size=None,
                    verbose=0
                )

                y = np.argmax(y_hat).item()

                row_preds.append(CLASS_NAMES[y])

            preds.append(row_preds)

        try:
            fen = make_fen(
                board=preds,
                to_move=to_move
            )

            return render_template(
                template_name_or_list=INDEX_TEMPLATE_2,
                fen=fen
            )
        except ValueError:
            abort(code=404)
    else:
        abort(code=404) 


if __name__ == "__main__":
     app.run(debug=True)