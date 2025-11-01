# -*- coding: utf-8 -*-

from typing import List

import PIL

from params import FNL_IMG_SIZE
from params import N_ROWS
from params import CLASS_NONE
from params import FEN_SEP
from params import TO_MOVE


###################################################################################################
# Découpage des images
###################################################################################################
def crop_image(img:PIL.Image) -> List[List[PIL.Image]]:
    """
    :param img:
    :return:
    """
    imgs = []

    for row in range(N_ROWS):
        row_imgs = []

        for col in range(N_ROWS):
            left = col * FNL_IMG_SIZE
            upper = row * FNL_IMG_SIZE
            right = (col + 1) * FNL_IMG_SIZE
            lower = (row + 1) * FNL_IMG_SIZE

            new_img = img.crop(box=(left, upper, right, lower))

            row_imgs.append(new_img)

        imgs.append(row_imgs)

    return imgs


###################################################################################################
# Échiquier en FEN
###################################################################################################
def make_fen(
        board:List[List[str]],
        to_move:str) -> str:
    """
    :param board:
    :param to_move:
    :return:
    """
    if to_move not in TO_MOVE:
        raise ValueError(f"{to_move} not supported")

    row_fens = []

    for row in board:
        row_fen = ""
        
        n_none = 0

        for i, col in enumerate(row):
            if col == CLASS_NONE:
                n_none += 1

                if i == len(row) - 1:
                    row_fen += str(n_none)
            else:
                if n_none > 0:
                    row_fen += str(n_none)
                    n_none = 0

                row_fen += col

        row_fens.append(row_fen)

    fen = FEN_SEP.join(row_fens)

    fen = f"{fen} {to_move}"

    return fen