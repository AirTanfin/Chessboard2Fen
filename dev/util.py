# -*- coding: utf-8 -*-

import glob
import os
from typing import List

import tensorflow as tf

from params import N_ROWS
from params import FNL_IMG_SIZE
from params import SQUARES


###################################################################################################
# Lister les fichiers selon le format
###################################################################################################
def listdir(
        directory:str,
        regex:str) -> List[str]:
    """
    :param directory:
    :param regex:
    :return:
    """
    filenames = [os.path.basename(f) for f in glob.glob(f"{directory}/{regex}")]

    return [os.path.splitext(f)[0] for f in filenames]


###################################################################################################
# Formater les fichiers FEN
###################################################################################################
def parse_fen(fen:str) -> str:
    """
    :param fen:
    :return:
    """
    new_fen = fen.replace("-", "")
    
    for char in new_fen:
        if char.isnumeric():
            new_fen = new_fen.replace(char, int(char) * "_")

    return new_fen


###################################################################################################
# Découper et sauvegarder les images
###################################################################################################
def crop_and_save(
        data:tf.data.Dataset,
        class_names:List[str],
        raw_directory:str,
        temp_directory:str,
        file_format:str):
    """
    :param data:
    :param class_names:
    :param raw_directory:
    :param temp_directory:
    :param file_format:
    """
    filenames = listdir(
        directory=raw_directory,
        regex=f"*.{file_format}"
    )

    fens = [parse_fen(fen=fen_dir) for fen_dir in sorted(filenames)]

    for row in range(N_ROWS):
        for col in range(N_ROWS):
            square = SQUARES[row][col]
            
            dat = data.map(
                map_func=lambda image: tf.image.crop_to_bounding_box(
                    image=image,
                    offset_height=FNL_IMG_SIZE * row,
                    offset_width=FNL_IMG_SIZE * col,
                    target_height=FNL_IMG_SIZE,
                    target_width=FNL_IMG_SIZE
                )
            )

            dat_numpy = dat.as_numpy_iterator()
    
            for arr, filename, fen in zip(dat_numpy, filenames, fens):
                class_name = fen[row * N_ROWS + col]
                
                if class_name in class_names:
                    new_dir = f"{temp_directory}/{class_name}"

                    if not os.path.exists(new_dir):
                        os.makedirs(new_dir)
                
                    new_filename = f"{new_dir}/{filename}_{square}.{file_format}"

                    tf.keras.utils.save_img(
                        path=new_filename,
                        x=arr,
                        scale=True
                    )