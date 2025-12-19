import pickle
import os
import sys
import pandas as pd
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed, ProcessPoolExecutor
from typing import Generator

PROJECT_LOC = os.path.abspath(os.path.dirname(os.path.dirname(__file__)))
PROJECT_NAME = os.path.basename(PROJECT_LOC)
PARENT_FOLDER = os.path.basename(os.path.dirname(PROJECT_LOC))

# print(PARENT_FOLDER)
SERVER_URL = "http://162.236.68.89/"


def divide_chunks(l, n):
    for i in range(0, len(l), n):
        yield l[i : i + n]


def to_bool(value):
    """
    Converts 'something' to boolean. Raises exception for invalid formats
        Possible True  values: 1, True, "1", "TRue", "yes", "y", "t"
        Possible False values: 0, False, None, [], {}, "", "0", "faLse", "no", "n", "f", 0.0, ...
    """
    if str(value).lower() in ("yes", "y", "true", "t", "1"):
        return True
    if str(value).lower() in (
        "no",
        "n",
        "false",
        "f",
        "0",
        "0.0",
        "",
        "none",
        "[]",
        "{}",
    ):
        return False
    raise Exception("Invalid value for boolean conversion: " + str(value))
