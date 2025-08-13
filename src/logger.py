import logging
import os
from datetime import datetime

#creating a folder name 'log' if it doesnt exist

LOG_DIR = "logs"
os.makedirs(LOG_DIR,exist_ok=True)

#generate a log file with today's date
LOG_FILE = os.path.join(LOG_DIR,f"{datetime.now().strftime('%Y-%m-%d')}.log")

#setting up basic configuration for logging
logging.basicConfig(
    filename=LOG_FILE,
    level=logging.INFO,
    format='[%(asctime)s]: %(levelname)s: %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)