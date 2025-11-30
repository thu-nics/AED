import hydra
import numpy as np 
import json
import logging 
import matplotlib.pyplot as plt
import os
from openai import OpenAI
import time 

from utils.misc import * 
from utils.file_utils import find_files_with_substring, load_tensorboard_logs
from utils.create_task import create_task
from utils.extract_task_code import *


CurrentDir = os.path.dirname(os.path.realpath(__file__))
user_message = file_to_string(f"{CurrentDir}/utils/prompts/pattern_user.txt")
system_message = file_to_string(f"{CurrentDir}/utils/prompts/pattern_initial_system.txt")

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"), base_url="api.openai.com/v1")
print(os.getenv("OPENAI_API_KEY"))
response = None
for attempt in range(3):
	try:
		response = client.chat.completions.create(
			model="gpt-4o",
			messages=[
				{"role": "system", "content": system_message},
				{"role": "user", "content": user_message},
			],
		)
		break
	except Exception as e:
		logging.error(f"Failed to generate response: {e}")
		time.sleep(1)
print("Response: ", response)
with open("onpolicy/scripts/train/utils/sample_patterns.txt", "w") as f:
	f.write(response.choices[0].message.content)